---
language:
- en
tags:
- robotics
- vision-language-action
- safetensors
- dual-arm
- wall-x
---

# WALL-OSS-1.0

WALL-OSS-1.0 is a synchronous vision-language-action policy built on a Qwen3.5-2B
backbone. It uses ten flow-matching updates. The state head (S) predicts
follower motion and the command head (R) predicts master commands. They
exchange information during denoising. Use both heads and the matching
processor, prompt and normalization files. The backbone size does not count
all policy parameters.

The step 100000 package has `model_id=wall-oss-1.0`. Use the
[Wall-X](https://github.com/X-Square-Robot/wall-x) v1.3.0 framework with the
`oss10` installer target. The earlier single-head Qwen3.5 checkpoint is incompatible.

## Inputs and outputs

Send a UTF-8 instruction, synchronized RGB images from the front and two wrist
cameras (base64 JPEG or JPEG bytes), and physical observations in a
`public_v2` Form 2 MessagePack request over WebSocket. Supply zero to four
past follower states, oldest first. Matching command history is optional.
Synchronous prediction is the default. Real-time chunking (RTC) is optional.

The v1.3.0 package supports **eight inference profiles with six sets of normalization statistics**.
TeleTwin and Quanta X1 Pro share statistics for the same gripper type.
Quanta X1 has separate G and H statistics. AgileX and YAM each have their own.

| Form 2 profile | Observations | Gripper |
| --- | --- | --- |
| `teletwin_desktop/gripper-g`, `teletwin_desktop/gripper-h` | Both arms | G or H (rad) |
| `quanta_x1_pro/gripper-g`, `quanta_x1_pro/gripper-h` | Both arms, optional full body | G or H (rad) |
| `quanta_x1/gripper-g`, `quanta_x1/gripper-h` | Both arms | G or H (rad) |
| `desktop_agilex/gripper` | Both arms | Normalized 0–1 |
| `desktop_yam/gripper` | Both arms, grasp frame | Normalized 0–1 |

G accepts 0–1.526 rad. H has a nominal range of 0–4.6 rad and a validation
ceiling of 5.5 rad. Enforce calibrated mechanical limits on the controller.

Use `--robot-type teletwin_desktop` for the shared dual-arm server and pass a
profile from the handshake in `embodiment`. The default is `teletwin_desktop/gripper-g`.
Use `--robot-type quanta_x1_pro` for Pro arms with optional body state.
It accepts only Pro profiles. For YAM use the grasp frame for observations,
history and committed commands. Check `embodiments` and `grippers` in the handshake
before sending requests, especially when using an older G-only export.

Each arm supplies XYZ position in metres, roll/pitch/yaw in radians and a
gripper opening in the units above. The R head returns both arm commands.
In `auto` mode, supply all three body measurements for S body predictions
or omit all three for arms alone. `car_pose` is velocity [vx, vy, yaw rate]
in m/s, m/s and rad/s. The returned `velocity_decomposed_odom` masks vy to
zero. Lift is in metres. Head yaw and pitch are in radians, positive pitch
down. Use `arms_only` to suppress body commands while retaining complete
measurements, or `full_body` to require them.

The default `x2robot_sync` profile sends 31 valid rows at 33.7 ms intervals.
With `--response-profile standard` use **only the first 31** of 32 rows (`valid_rows`).
The first command is at +33.7 ms and the last valid one at +1.0447 s. The
additional standard row repeats the previous row. There is no observation anchor to discard.

## Framework v1.3.0 options

Software parity tests do not establish physical task success. A physical
Franka requires separate registration, calibrated data and fine-tuning.
Single-arm LIBERO simulation uses a separate `libero_panda/gripper` fine-tune
and export. Benchmark results are pending completion of training and evaluation.

~~~python
import time
import numpy as np
from wall_x import WallOSSPolicy
policy = WallOSSPolicy.from_pretrained("x-square-robot/wall-oss-1.0-nano")
images = {k: np.zeros((480, 640, 3), np.uint8) for k in ("front", "left_wrist", "right_wrist")}
arm = dict(position=[0.30, 0.12, 0.22], rotation_rpy=[0.1, 0.2, 0.0], gripper=0.45)
state = dict(left_ee=arm, right_ee=dict(arm, position=[0.30, -0.12, 0.22]))
start = time.perf_counter()
out = policy.predict("Pick up the ball.", images, state)
print(out.valid_rows, {k: np.shape(v["position"]) for k, v in out.actions.items()}, time.perf_counter() - start)
~~~

In a separate A800 test, warm in-process P50 latency for arms / full body
was 895.0 / 912.4 ms (`none`), 276.4 / 279.8 ms (`cached`) and
170.2 / 163.5 ms (`cuda_graph`). Warm up each layout. To enable native RTC
on a compatible model, pass `--enable-rtc --max-inference-delay 4` to the
server. Reuse a unique `session_id` and send `use_rtc=true`, `inference_delay`
and the committed suffix of the previous plan as `executed_trajectory`.
Four rows did not cover P95 in this benchmark. Six covered local graph
time only. Budget for network and controller latency separately.
See the [inference guide](https://github.com/X-Square-Robot/wall-x/blob/main/docs/WALL_OSS_1_0.md)
and [LIBERO simulation guide](https://github.com/X-Square-Robot/wall-x/blob/main/docs/LIBERO_OSS10.md)
in the matching framework revision. LIBERO requires a separate Panda export.

## Download and verify

Use a fresh Linux Python 3.10 environment with CUDA 12.8, a matching compiler
and a compatible GPU. Run commands from a Wall-X v1.3.0 checkout.

~~~bash
bash scripts/install_gpu.sh oss10
export MODEL="$HOME/wall-oss-1.0"
hf download x-square-robot/wall-oss-1.0-nano --local-dir "$MODEL"
(cd "$MODEL" && sha256sum -c SHA256SUMS)
python -m wall_x.inference.oss10.bundle "$MODEL"
~~~

For a separate machine with the legacy Hugging Face Hub 0.x CLI, the equivalent
download is `huggingface-cli download x-square-robot/wall-oss-1.0-nano --local-dir "$MODEL"`.
Use a local directory with real files. Hub snapshot symlinks fail validation.

~~~text
README.md
LICENSE
SHA256SUMS
model/
  mot.json
  model.safetensors
  config.json
  config.yml
  data_config.yml
  normalizer_action.pth
  normalizer_propri.pth
  processor/
  stats/
fixtures/
  teletwin_desktop/
  quanta_x1_pro/
~~~

The two fixture directories each contain `manifest.json`, `requests.json` and
`reference.npz`. Keep Hub metadata, caches and reports outside `model/`.
A Hub root and its `model/` subdirectory are interchangeable as checkpoint
arguments. The loader validates the manifest, exact inventory, file digests
and safetensors container. The model loader checks tensor compatibility.
Verify the expected manifest digest independently. The client supports
`--strict --expected-manifest-sha256 DIGEST --expected-step STEP` with
values from a trusted source. Keep `--num-inference-timesteps 10` for the
reference results.

## Numerical check and local replay

Set `ROBOT=quanta_x1_pro` for full-body inference. Run the client in another terminal
with the same robot setting.

~~~bash
export ROBOT=teletwin_desktop
python scripts/check_oss10_numerics.py --checkpoint-path "$MODEL" \
  --robot-type "$ROBOT" --fixture "$MODEL/fixtures/$ROBOT" --report "$ROBOT.json"
bash scripts/run_serving.sh --checkpoint-path "$MODEL" --robot-type "$ROBOT" \
  --host 127.0.0.1 --port 32195 --cuda-id 0
~~~

~~~bash
export ROBOT=teletwin_desktop
python scripts/wall_oss10_client_example.py --robot-type "$ROBOT" --history 2
~~~

The example prints predictions and never issues robot commands. Reference
tests cover four teletwin_desktop and six quanta_x1_pro cases. They check numerical consistency.
Evaluate task success separately.

## Inference measurements

We measured the original G profiles on a shared NVIDIA A800-SXM4-80GB with PyTorch
2.10.0+cu128, ten denoising steps and the PyTorch reference path, with native
PD acceleration disabled (`PD_NATIVE=0`). Each run used one loopback WebSocket
client, batch size one, three 640 × 480 base64 JPEG images and no history.

| Robot | Loaded (GiB) | Peak (GiB) | First request (ms) | Warm P50 (ms) | Warm P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| teletwin_desktop | 5.105 | 5.486 | 4026.8 | 915.2 | 962.0 |
| quanta_x1_pro | 5.105 | 5.484 | 3395.1 | 886.5 | 1030.7 |

Loaded and peak values are PyTorch tensor memory after loading and during
inference. They exclude allocator reserves, CUDA context and other processes.
Allow extra memory for startup and different input shapes. Server `infer_ms`
excludes network transit and model loading. Each mode started in a fresh
process with reusable kernel caches. We timed the first request separately,
then ran three warm-ups and measured 20 consecutive synchronous requests.
Shared GPU load and cache state can affect latency.

## Fine-tuning

Use a separate training job and the original base. A smoke test can use
synthetic video-backed LeRobot v2.1 episodes. Stop the server first if
training on the same GPU.

~~~bash
python scripts/make_synthetic_lerobot_example.py --robot-type teletwin_desktop \
  --checkpoint-path "$MODEL" --output-dir ./demo
NPROC_PER_NODE=2 bash scripts/run_training_oss10.sh --config ./demo/train.yml --max-steps 1
~~~

For real recordings map synchronized cameras, measured states and absolute
master commands as shown in `docs/WALL_OSS_1_0.md` in the
[Wall-X v1.3.0 checkout](https://github.com/X-Square-Robot/wall-x).
Check rotation conventions, units, follower gripper calibration and timestamp
alignment. Keep the frozen model statistics. Resume from a complete DCP step
and use an exported inference directory for serving. The v1.3.0 training
launcher exports `<output_dir>/final/` on normal completion by default.
To export an earlier step, run
`python -m wall_x.trainer.oss10.export --step /path/to/run/step_002000`.
Synthetic examples exercise the pipeline only.

A format-2 export can serve as the parent of a new fine-tune. Use that
same parent with `--base` if the recorded path changed. Training uses the
package statistics and defaults to seed 42. The optional `sampling` section
controls horizon and history distributions and RTC prefix sampling for training.
See the [sampling guide](https://github.com/X-Square-Robot/wall-x/blob/main/docs/WALL_OSS_1_0.md#sampling-options).

For larger datasets start with `micro_batch_size: 4`, one accumulation step,
four DataLoader workers per rank and gradient checkpointing enabled.
One shared A800 80 GB with FSDP2 CPU offload measured 0.154 samples/s
for batch one with four accumulation steps and 0.365 samples/s for batch
four with prefetch and foreach. These short runs exclude validation and
checkpoint I/O. Measure on your own hardware before sizing a training job.

For two hosts, use shared paths and run this on both after replacing the
master hostname. Change `NODE_RANK` to 1 on the second host. See
`docs/CLUSTER.md` in the Wall-X checkout for network and storage requirements.

~~~bash
NNODES=2 NODE_RANK=0 NPROC_PER_NODE=4 MASTER_ADDR=train-0.example.org MASTER_PORT=29501 \
  bash scripts/run_training_oss10.sh --config /shared/train.yml
~~~

## Limitations and safety

Use for offline evaluation and supervised research. The service has no
authentication or transport encryption by default. Bind to loopback or use
an authenticated private tunnel. Never expose it directly to the internet.
A successful replay does not certify deployment. Validate camera ordering,
calibration, workspace and controller limits independently. Keep collision
checks, operator supervision and an emergency stop outside the model.
Do not send synthetic predictions to hardware.

## License, sources and citation

Consult the `LICENSE` distributed with this model for the terms covering
weights and fixtures. The Apache-2.0 license of the Wall-X code does not
grant separate rights to these assets or training data. The architecture
uses Qwen3.5 and Hugging Face Transformers. See the project's
[third-party notices](https://github.com/X-Square-Robot/wall-x/blob/main/THIRD_PARTY_NOTICES.md)
for source attribution and dependencies.

~~~bibtex
@misc{xsquarerobot_walloss10,
  author = {{X-Square Robot}},
  title = {{WALL-OSS-1.0}: A Dual-Head Vision-Language-Action Policy},
  url = {https://huggingface.co/x-square-robot/wall-oss-1.0-nano}
}
~~~
