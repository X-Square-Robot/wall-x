# WALL-OSS-1.0 on LIBERO Panda

This workflow trains Task B from **measured single-arm states and OSC commands**.
The resulting package runs in simulation through the Python SDK. Keep the
original dual-arm package for robot serving. The older
`scripts/run_libero.sh` uses the Wall-OSS-0.5 protocol.

## Data and conventions

Use a local LeRobot dataset with contiguous episodes, task descriptions,
`observation.state` (8 values), `action` (7 values), and two synchronized RGB
videos. The [example](../workspace/example/oss10_libero_panda_lerobot.yml)
maps `observation.images.image` to the front and `observation.images.image2`
to the wrist. Check the camera ordering before using another conversion.

* State contains world position in metres, a rotation vector in radians and
  two finger positions in metres. Width is q1 minus q2. At t, S0 is the
  observation. S1 comes from the next observation. R1 comes from action t.
* For normalized OSC commands, the target position is p + 0.05 u and the
  target orientation is Exp(0.5 u) R. The first two **rows** encode rotation.
  Command -1 opens the gripper (target 1) and +1 closes it (target 0).
  R is a commanded target, so it can differ from the next measured state.
* The model uses the right arm at indices 10 through 19 in both fields.
  The left arm and body are masked. The gripper geometry uses the Panda
  fingertip midpoint relative to the robosuite 1.4.1 grip site.
* LIBERO requires 20 Hz in the dataset metadata, timestamps and videos.
  Each row represents one simulator tick (50 ms). If an older conversion
  stored consecutive ticks at 10 Hz, regenerate the video timing and
  timestamps from the source trajectories. Changing only the YAML frame rate
  cannot fix a mismatched recording. Rebuild the cache in a fresh run directory.
* Preparation splits by episode and fits an isolated `libero_panda/gripper`
  scope on training data. It builds `libero_base/` and `data_cache/` under the
  output directory. Keep both for resume and export. Select a new directory
  if you change the data, base or split. Use a shared filesystem on a cluster.

## Train and resume

Install the [WALL-OSS-1.0 environment](WALL_OSS_1_0.md) and edit the three paths
in the example. Run the following commands from the repository root.

```bash
CFG=workspace/example/oss10_libero_panda_lerobot.yml
OUT=/path/to/runs/libero-panda  # same as output_dir
NPROC_PER_NODE=8 bash scripts/run_training_oss10.sh --config "$CFG"
```

The eight-GPU example uses four samples per rank and one accumulation
step (global batch 32). With 1,608 training and 85 validation trajectories,
206,135 eligible training anchors at H=32 give 6,441 full updates per epoch.
20,000 steps cover approximately 3.1 epochs. Checkpoints are written every
2,000 steps. To resume an interrupted job, use the same config and world size.

```bash
NPROC_PER_NODE=8 bash scripts/run_training_oss10.sh --config "$CFG" \
  --resume-from "$OUT/step_002000"
```

For a two-update smoke test, use a separate output directory and set
`save_interval: 1`, `num_training_steps: 2`, `warmup_steps: 1`,
`eval_interval: 1` and `eval_samples_per_rank: 1`. Stop with `--max-steps 1`
and restart with `--resume-from "$OUT/step_000001"`. A single A800 with
CPU offload and two video workers took about 30 seconds for the first
update, excluding startup and checkpoint I/O. This is a memory-constrained
smoke test. Measure steady-state step time on your eight-GPU allocation
using `metrics.jsonl` before estimating the job duration.

## Export and compare

For the last completed training run, set `PKG="$OUT/final"` and use it
directly for evaluation after `FINAL_EXPORT_OK`. Keep the matching
`step_XXXXXX` for resuming. For an earlier completed step, run
`python -m wall_x.trainer.oss10.export --step "$STEP"` and use
`PKG="$OUT/inference/$(basename "$STEP")"`. Skip that export if
`export_every_save: true` already published the step.
The exporter reads the fitted base from the step. After relocating a run,
pass `--base "$OUT/libero_base"` with the same fitted statistics.
See [save and retention settings](WALL_OSS_1_0.md#export-and-verification).

The following check assumes the final step is 20000. For the two-update
smoke test, change STEP to `$OUT/step_000002`. Use a new fixture directory.

```bash
STEP="$OUT/step_020000"
PKG="$OUT/final"
FIX="$STEP-fixtures"
python -m wall_x.trainer.oss10.panda --step "$STEP" --fixture "$FIX" &&
python scripts/check_oss10_export.py --base "$OUT/libero_base" --step "$STEP" \
  --package "$PKG" --fixture "$FIX" --report "$STEP-parity.json"
```

The check freezes four validation frames and noise seeds, restores DCP
independently and compares all exported tensors, inputs, denoising steps
and world-frame targets. Exact parity tests serialization, not task success.

## Evaluate in a second environment

Use a separate Python environment with [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
its benchmark assets and configured paths, PyTorch, SciPy and the simulator
dependencies in [requirements-libero.txt](../requirements-libero.txt).
The tested interpreters both used NumPy 1.26.4. The simulator used robosuite
1.4.1 and MuJoCo 2.3.7. Configure EGL on a headless GPU host. Launch from
the model environment. The simulator is a child process and exchanges RGB
frames and targets over a private local socket on Linux. No TCP service or
real robot client is involved.

```bash
SIM=/path/to/libero-env/bin/python
MUJOCO_GL=egl python scripts/eval_libero_oss10.py --checkpoint-path "$PKG" \
  --sim-python "$SIM" --suite libero_spatial --task 0 --episodes 2 \
  --replan 10 --report "$OUT/eval-smoke.json"
```

Each episode starts from a benchmark initial state and settles for ten
ticks. The SDK returns 31 absolute right-arm targets. The simulator
recomputes bounded OSC deltas from **live** pose at every tick, including
between model calls. Reports include every command, latency per request,
success and timeout. For a full comparison, hold seed, initial states,
replanning interval and step limits fixed across checkpoints.

```bash
for suite in libero_spatial libero_object libero_goal libero_10; do
  MUJOCO_GL=egl python scripts/eval_libero_oss10.py --checkpoint-path "$PKG" \
    --sim-python "$SIM" --suite "$suite" --all-tasks --episodes 50 \
    --replan 5 --seed 42 --report "$OUT/$suite.json" || exit 1
done
```
