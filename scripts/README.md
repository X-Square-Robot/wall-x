# Scripts

This directory contains the public Wall-X command-line helpers. Run the examples
below from the repository root, using `python scripts/...` and `bash scripts/...`.
Pass file and directory paths explicitly.

[Install the matching environment](../README.md#environment-setup) first.
Both models use `run_serving.sh --checkpoint-path DIR`. The service
binds to `127.0.0.1:32195` by default. See [network settings](../README.md#network-settings)
and the [WALL-OSS-1.0 guide](../docs/MOT2612.md) for model-specific options.

## Inference smoke test (Wall-OSS-0.5)

Use `fake_inference.py` to verify that a checkpoint can be loaded and can
produce one action chunk from a synthetic LIBERO-style observation.

```bash
python scripts/fake_inference.py --checkpoint-path /path/to/checkpoint
```

If the training config is not stored next to the checkpoint as `config.yml` or
`config.yaml`, pass it explicitly:

```bash
python scripts/fake_inference.py \
  --checkpoint-path /path/to/checkpoint \
  --train-config-path /path/to/config.yml
```

## LIBERO evaluation (Wall-OSS-0.5)

`run_libero.sh` is a small shell wrapper around `infer_libero.py`. It requires
the optional LIBERO simulator stack:

```bash
pip install -r requirements-libero.txt
mkdir -p third_party
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
```

The launcher checks for LIBERO, robosuite, MuJoCo, PyOpenGL, BDDL, Gym, and
h5py before loading the model. If LIBERO is cloned elsewhere, pass
`LIBERO_PATH=/path/to/LIBERO`.

```bash
bash scripts/run_libero.sh /path/to/checkpoint
```

Useful environment variables:

```bash
CHECKPOINT_PATH=/path/to/checkpoint
TRAIN_CONFIG_PATH=/path/to/config.yml
TASK_SUITE_NAME=libero_spatial
TASK_INDICES=0,1,2
NUM_TRIALS_PER_TASK=50
CUDA_ID=0
SMOKE=1
MAX_INFER_TIMES=52
```

`MAX_INFER_TIMES` is optional. When omitted, the launcher uses suite-specific
defaults aligned with the LIBERO evaluator: spatial 22, object 28, goal 30,
libero_10 52, and libero_90 40 action chunks.

For full control, call the Python entry directly:

```bash
python scripts/infer_libero.py \
  --checkpoint-path /path/to/checkpoint \
  --task-suite-name libero_spatial \
  --num-trials-per-task 50 \
  --driver-mode in_process
```

You can also pass a complete eval config:

```bash
python scripts/infer_libero.py --config /path/to/eval_config.yml
```

## WebSocket serving (Wall-OSS-0.5)

`run_serving.sh` launches the Wall-X WebSocket server through the public
vendored serving runtime. Pass paths explicitly; the script has no built-in
checkpoint path.

```bash
bash scripts/run_serving.sh \
  --checkpoint-path /path/to/checkpoint \
  --train-config-path /path/to/config.yml \
  --host 127.0.0.1 --port 43821
```

By default the script returns raw model action chunks, which is the expected
mode for open-loop plotting. Pass `--serialize-actions` when your client expects
robot-serialized actions.

Useful options:

```bash
CUDA_ID=0
ACTION_HORIZON=32
IMAGE_PASSING_MODE=base64
MAX_BATCH_SIZE=1
```

Additional `launch_serving.py` arguments can be forwarded after `--`:

```bash
bash scripts/run_serving.sh --checkpoint-path /path/to/checkpoint -- \
  --model-config.norm-key libero_all
```

## Open-loop WebSocket evaluation

`draw_openloop_plot.py` compares predicted action chunks from a running
WebSocket server against LeRobot dataset ground truth. WALL-OSS-1.0 uses [`--mot2612-cache`](../docs/MOT2612.md#open-loop-evaluation).
For Wall-OSS-0.5, start the raw action server above and supply both
`--dataset-root` and `--train-config`.

```bash
python scripts/draw_openloop_plot.py \
  --uri ws://127.0.0.1:43821 \
  --dataset-root /path/to/lerobot_dataset \
  --train-config /path/to/train_config.yml \
  --episode-indices 0,1,2 \
  --save-dir ./openloop_plots
```

## Dataset and checkpoint utilities (Wall-OSS-0.5)

See [GPU cluster setup](../docs/CLUSTER.md) for job configuration.
To build a serving directory from a completed LeRobot run, use the
[inference export](../README.md#wall-oss-05-inference-export).

~~~bash
python -m wall_x.trainer.export_oss05 --checkpoint-path /path/to/output/0 --out /path/to/oss05-serving
~~~

- `compute_norm_stats.py`: compute action normalization statistics for a
  local LeRobot v3 dataset. The script reads state/action parquet columns
  directly when available, so image and video columns are not decoded.
- `merge_sharded_weights.py`: merge FSDP sharded checkpoint files into a single
  checkpoint directory.
- `merge_tokenizer.py`: merge FAST action tokens into a Qwen2.5-VL processor
  tokenizer.

```bash
python scripts/merge_tokenizer.py \
  --processor-path /path/to/Qwen2.5-VL-3B-Instruct \
  --action-tokenizer-path /path/to/fast_tokenizer \
  --output-dir /path/to/merged_processor
```

Most scripts support `--help` for their command-line options.

## WALL-OSS-1.0 teletwin_desktop and quanta_x1_pro tools

Install with `oss10` (alias `mot2612`). Set `MODEL` to the Hub download root.
Start the server in the first terminal and run the client in a second one.

~~~bash
bash scripts/run_serving.sh --checkpoint-path "$MODEL" --robot-type teletwin_desktop --port 43821
~~~

~~~bash
python scripts/wall_oss10_client_example.py --embodiment teletwin_desktop/gripper-g --history 4
python scripts/make_synthetic_lerobot_example.py --checkpoint-path "$MODEL" --output-dir ./demo
~~~

The client sends synthetic input without a training cache. For quanta_x1_pro pass
`--robot-type quanta_x1_pro` on both sides and use `quanta_x1_pro/gripper-g`.
See the [two-step example](../docs/MOT2612.md#synthetic-walkthrough) for the
generated config, resume and export commands.

- `run_serving.sh --checkpoint-path DIR` selects the runtime from metadata.
- `check_mot2612_numerics.py` compares the base model to an RGB v2 fixture.
- `run_training_mot2612.sh` prepares the LeRobot cache and launches Task B.
- `check_mot2612_export.py` compares an exported package with a DCP restore.
- `draw_openloop_plot.py` also evaluates R arm commands and quanta_x1_pro S body predictions.

See the [WALL-OSS-1.0 guide](../docs/MOT2612.md) for examples and limitations.
