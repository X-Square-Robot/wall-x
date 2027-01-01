# WALL-OSS-1.0 inference and fine-tuning

WALL-OSS-1.0 supports synchronous teletwin_desktop dual-arm and quanta_x1_pro full-body inference and fine-tuning with
`wall-oss-1.0` at step 100000. Use the [GPU setup](../README.md#environment-setup)
for the `oss10` target. Keep the Wall-OSS-0.5 environment separate.

See [GPU cluster setup](CLUSTER.md) for scratch storage, CUDA builds and [multi-node training](CLUSTER.md#multi-node-wall-oss-10).

## Embodiment selection

The v1.3.0 package supports **eight inference profiles with six sets of normalization statistics**.
TeleTwin and Quanta X1 Pro share statistics for the same gripper type.
Quanta X1 has separate G and H statistics. AgileX and YAM each have their own.
Older G-only exports remain usable with the profiles they contain.
Read `embodiments` and `grippers` from the handshake. Missing scopes return
`unsupported_embodiment`. Never rename a tool or reuse another tool's statistics.

| Form 2 embodiment | Observations | Gripper input and output envelope |
| --- | --- | --- |
| `teletwin_desktop/gripper-g`, `quanta_x1_pro/gripper-g` | Arms, optional body on Pro | 0–1.526 rad |
| `teletwin_desktop/gripper-h`, `quanta_x1_pro/gripper-h` | Arms, optional body on Pro | 0–5.5 rad, nominal travel 0–4.6 rad |
| `quanta_x1/gripper-g`, `quanta_x1/gripper-h` | Arms only | Same G and H limits as above |
| `desktop_agilex/gripper`, `desktop_yam/gripper` | Arms only | Normalized 0–1 |

The legacy handshake field `gripper_unit` describes the default G profile.
For a selected profile use `grippers[embodiment].unit` and its `validation`
range. The default G command guard matches the profile maximum of 1.526 rad.

Use `--robot-type teletwin_desktop` for the shared dual-arm server and
pass the exact profile name in each request. Select `--robot-type quanta_x1_pro`
for the Pro server with optional full-body conditioning. It accepts only Pro
profiles. Choose H explicitly. The H envelope is used for input validation
and clipping outgoing commands. It does not authorize motion past the
mechanical limit. Enforce the calibrated device limits at the controller.

For YAM send measured grasp-frame poses, including explicit histories.
The server converts position to the dataset frame in metres using
`p + [0, 0, -0.0095] - 0.135 * R[:, 2]`, where R is the tool rotation.
It converts predictions back before serialization. Keep committed RTC rows
in the returned frame. Applying the transform twice displaces the tool.

~~~python
from wall_x import WallOSSPolicy

policy = WallOSSPolicy.from_pretrained(
    "./wall-oss-1.0", robot_type="teletwin_desktop",
    embodiment="desktop_yam/gripper", accelerate="cached", local_files_only=True,
)
assert "desktop_yam/gripper" in policy.metadata["embodiments"]
plan = policy.predict("Pick up the ball.", images, state)
~~~

These are inference profiles. Reference parity on recorded or synthetic inputs
does not establish hardware success or support for every training layout.
Use the [LIBERO guide](LIBERO_OSS10.md) for the separate two-view
`libero_panda/gripper` simulation policy. A physical Franka requires a new
profile, calibrated data mapping, statistics, fine-tuning and validation.
No zero-shot Franka hardware result is claimed.

## Assets

Download the [Hub release](https://huggingface.co/x-square-robot/wall-oss-1.0-nano)
into a new local directory. See the [model card](MODEL_CARD_WALL_OSS_1_0.md)
for licensing and the full layout. Run all commands from the checkout root.

~~~bash
export MODEL="$HOME/wall-oss-1.0"
hf download x-square-robot/wall-oss-1.0-nano --local-dir "$MODEL"
(cd "$MODEL" && sha256sum -c SHA256SUMS)
python -m wall_x.inference.oss10.bundle "$MODEL"
~~~

Keep `README.md`, `LICENSE`, `SHA256SUMS`, `.gitattributes`, `.cache/` and
`fixtures/{teletwin_desktop,quanta_x1_pro}/` at the Hub root. Use real files inside `model/`.
Serving, self-checks, training and export accept either the root or its
`model/` directory. The training launcher accepts `--checkpoint-path` to
override the YAML value. Export accepts it as an alias for `--base`.

The strict format-2 directory is `model/`, containing `mot.json`, `config.yml`,
`config.json`, `data_config.yml`, `model.safetensors`, the two normalizer
files, `processor/` and `stats/`. TeleTwin and Quanta X1 Pro share Gripper-G
scales. The loader checks the manifest and reads the entire weight file
before constructing the model. This can take time on network storage.

The loader rejects extra files, links, noncanonical paths, checksum mismatches
and unreadable safetensors. Loading also checks tensor names and shapes against
the model. File checksums establish consistency with the local manifest.
Verify the source and the expected digest independently before loading a
download. The manifest digest covers the exact bytes of `mot.json`.

### Continuing from an export

Use a complete format-2 package as the base for a new run, including a
previously exported fine-tune. Give the new run its own output and use the
same parent package for `--base` when exporting. The trainer records the
parent manifest digest. Export checks this digest, the saved snapshot and
the actual normalization scales, including for older DCP runs. A repackaged
parent with a different manifest will fail this check. Resume the same run
with `--resume-from` and its original configuration.

## Python SDK

Install the corresponding model environment. The SDK runs in process and
returns predictions only. This example uses synthetic pixels and physical
measurements to check shapes. Never send these example commands to hardware.

~~~python
import numpy as np
from wall_x import WallOSSPolicy, PolicyOutput

images = {k: np.zeros((480, 640, 3), dtype=np.uint8)
          for k in ("front", "left_wrist", "right_wrist")}
state = {
    arm: dict(position=[0.30, y, 0.22], rotation_rpy=[0.1, 0.2, 0.0], gripper=0.45)
    for arm, y in (("left_ee", 0.12), ("right_ee", -0.12))
}
policy = WallOSSPolicy.from_pretrained(
    "x-square-robot/wall-oss-1.0-nano", robot_type="teletwin_desktop", device="cuda:0"
)
out: PolicyOutput = policy.predict("Pick up the ball.", images, state, seed=42)
print(out.valid_rows, out.row_dt_s, out.actions["left_ee"]["position"][0])
~~~

Pass a local directory to load offline. Hub IDs accept `revision` and
`local_files_only=True` for cached downloads. For a standard symlink-based
Hub cache the SDK creates a temporary hard-link view on the same filesystem.
Use a regular local download directory on a read-only cache mount.

Images may be HWC uint8 **RGB**, PIL images, JPEG bytes, Base64 JPEG strings
or JPEG data URIs. Convert OpenCV BGR arrays to RGB first. NumPy and PIL
pixels go straight to the processor without JPEG compression. Use XYZ in
meters, RPY and gripper angle in radians. For Quanta set
`robot_type="quanta_x1_pro"` and supply all three body fields for full-body
conditioning. The SDK passes `history` and `return_body` through to Form 2.
Omit the replay seed for normal sampling. `actions` contains only the 31
valid future rows. `raw` retains the selected response profile.

Use the same factory in the Wall-OSS-0.5 environment with its own checkpoint,
optional `train_config_path` and `norm_key`. This adapter targets dual-arm
EE checkpoints. It accepts native state keys or the arm layout above and
keeps `follow1_pos` and `follow2_pos` in the output. The desktop anchor
remains in `raw` only. Timing is `None` when absent from the legacy response.
History, body switches and per-call seeds require WALL-OSS-1.0.

Use `list_embodiments()` and `get_embodiment(name)` from `wall_x.embodiments`
to inspect profiles. `register_embodiment(profile)` adds a process-local
declaration. A matching adapter, model layout and exact statistics are
required before a new profile can run.

## Numerical check

Use the matching RGB v2 fixture from the download. Its directory must contain
`manifest.json`, `requests.json` and `reference.npz`. The fixture binds the
reference outputs to this release manifest. Run from the checkout root.

~~~bash
export GOLDEN="$MODEL/fixtures/teletwin_desktop"
python scripts/check_oss10_numerics.py \
    --checkpoint-path "$MODEL" --fixture "$GOLDEN" \
    --cuda-id 0 --report selfcheck.json
~~~

The check uses fixed images, physical history and noise. It compares input
tensors, both prediction heads across ten denoising steps, decoded actions and
serialized arm commands to a PyTorch reference. A mismatch exits with an error.
The teletwin_desktop reference set covers 0, 2 and 4 paired history rows and a wide RGB chart.
These checks do not measure task success or validate native PD acceleration.

## Local replay

~~~bash
bash scripts/run_serving.sh --checkpoint-path "$MODEL" \
    --host 127.0.0.1 --port 32195 --cuda-id 0 --selfcheck "$GOLDEN"
~~~

The optional self-check runs before the server accepts connections. For
synchronous teletwin_desktop Task B, read the initial MessagePack metadata frame, then
send one MessagePack request and wait for its reply. Check the model ID, step
and manifest hash as well as the protocol (`wall-oss-1.0-v2`). These identify
the bundle. They do not certify a signed release or a hardware deployment.

The server reads the horizon, normalization key and end effector from the
checkpoint. Select a visible device with `--model-device cuda:0`. The default
`--num-inference-timesteps 10` matches the published Golden runs. Other
positive step counts change denoising and require separate evaluation.
If sent, `action_horizon` and `num_flow_steps` must match the handshake.
For independent verification, run the example with `--strict` and supply
`--expected-manifest-sha256` and `--expected-step` from a trusted source.

Use the `public_v2` Form 2 schema. A request has these fields:

- `embodiment` selects an [advertised profile](#embodiment-selection).
- `instruction` is a nonempty string.
- `observation.images` maps `front`, `left_wrist` and `right_wrist` to
  base64 JPEG strings or JPEG bytes.
- `observation.state` contains `left_ee` and `right_ee`. Each has
  `position` (XYZ in meters), `rotation_rpy` (XYZ Euler
  angles in radians) and `gripper` (one scalar in the advertised unit).
- Set `use_history` to false for independent requests. For explicit history,
  set it to true and send one to four past states in `history.follow`, oldest
  first, excluding the current observation. Use the same state layout for
  matching `history.command` rows. Never apply `follow_gripper_zero` again to
  already calibrated states. Omit the optional `_sampling` replay seed during
  normal operation.

The two heads interact during denoising. Only master commands appear in
`actions.left_ee` and `actions.right_ee`, with the same physical units as the
input. Consume the first `valid_rows` (31), starting 33.7 ms after the observation.
The distributed checkpoint has a 32-row horizon. The default `--response-profile x2robot_sync`
sends 31 rows so the official sync client can prepend the measured state.
Use `--response-profile standard` for 32 rows with one repeated terminal row.
Read `serialized_horizon` (N) and `terminal_repeat_rows` from the handshake.

For the official client select `--infer-type sync --api-schema public_v2 --no-history`
and the matching embodiment. Without the last flag some clients request automatic
history. This service accepts explicit history only. Bare TeleTwin and Quanta names select G.
JPEG data URIs are accepted. Client `extra_state` and execution telemetry do not
supply model inputs. Use `state.car_pose` for velocity only. RTC requires explicit server opt-in. If sent,
`num_flow_steps` must match the server's configured step count. Check for a
MessagePack `error` before reading actions. Validation failures keep the connection
open. Only send bounded requests (12 MiB total, 6 MiB per decoded JPEG file,
at most 4096 × 2160 pixels per view).
The internal `state` / `views` fixture format still includes an extra leading
anchor in its 33-row response. Form 2 already removes that anchor.

### Independent client

Use another terminal. This example only needs Python and four public packages.
It generates three images and physical states in memory, checks the handshake,
then prints the first prediction and valid shape of each channel. It never
connects to a robot. Keep the server on a private interface.

~~~bash
python -m pip install websockets==15.0.1 msgpack Pillow numpy
python scripts/wall_oss10_client_example.py --robot-type teletwin_desktop
python scripts/wall_oss10_client_example.py --robot-type teletwin_desktop \
    --embodiment quanta_x1_pro/gripper-g --history 4
~~~

Use `--strict` to check the release identity and full handshake. Use `--history 0` (default) or 1–4 explicit paired rows. Use
`--robot-type quanta_x1_pro` with the quanta_x1_pro server below. Both the client and cached
open-loop replay accept `--embodiment`. The default for `teletwin_desktop` is `teletwin_desktop/gripper-g`.
For compatibility, dual-arm clients may explicitly select `quanta_x1_pro/gripper-g`.
Full-body input requires a Pro profile. The cached replay examples use the original G profiles.

## quanta_x1_pro full-body replay

Choose the robot at startup. The default is teletwin_desktop. The Quanta
embodiment name can be used in both modes, so check `robot_type` in the handshake.
The quanta_x1_pro endpoint accepts `public_v2` Form 2 only.
Select `--control-mode` at server startup and check `control_mode` in the handshake.

| Mode | Arm observations only | Arms plus complete Quanta body |
| --- | --- | --- |
| `auto` (default) | Arm commands | Arm commands and selected body predictions |
| `arms_only` | Arm commands | Use body observations for inference, return only arm commands |
| `full_body` | Reject | Arm commands and selected body predictions |

The teletwin_desktop endpoint accepts only arms and rejects `full_body`.
Quanta accepts either all three body fields or none. A partial body state is
an error. Only measured state selects the input path. Neither `extra_state`
nor `return_body` can turn on body observations. For a synthetic arm-only
request to the Quanta endpoint, pass `--robot-type quanta_x1_pro --arms-only`
to the example client. Full-body open-loop evaluation requires body outputs.

~~~bash
export GOLDEN_QUANTA="$MODEL/fixtures/quanta_x1_pro"
python scripts/check_oss10_numerics.py --checkpoint-path "$MODEL" \
    --robot-type quanta_x1_pro --fixture "$GOLDEN_QUANTA" --report quanta_x1_pro.json
bash scripts/run_serving.sh --checkpoint-path "$MODEL" --robot-type quanta_x1_pro \
    --host 127.0.0.1 --port 32195 --cuda-id 0 --selfcheck "$GOLDEN_QUANTA"
~~~

Use the matching quanta_x1_pro fixture for this checkpoint. The check covers the
wheeled-body reference request, a request without history and one with full
body history. Each runs with reference self-check settings and again with
normal service guards. The local fixture can contain `_selfcheck`. The server
rejects that field in public requests. For offline replay, send a guarded
request from the second half of the fixture using MessagePack over WebSocket.

Use `quanta_x1_pro/gripper-g`, the same cameras, instruction and arm fields
as teletwin_desktop. For full-body observations include **all three** body fields in `observation.state`:

| State field | Physical reading | Returned key under `actions` | Shape |
| --- | --- | --- | --- |
| `car_pose` | Odom velocity [vx, vy, yaw rate] in m/s, m/s, rad/s | `velocity_decomposed_odom` | N × 3 |
| `lift` | Height in meters | `lift` | N |
| `head_pose` | [yaw, pitch] in radians | `head_pose` | N × 2 |

The chassis input is velocity. The model masks the lateral command and the
service returns zero for vy. Missing body fields in explicit history rows
inherit the current observation. Supply measured history when available.
Optional `return_body` switches (`car_pose`, `lift`, `head_pose`) default to
true and only filter the reply. The 31 valid rows carry R arm commands and
S body predictions at the same timestamps, with one extra padding row only in standard mode.
No observation row is included. Synchronous requests remain the default.

## Real-time chunking

Use `bash scripts/run_serving.sh --checkpoint-path "$MODEL" --accelerate cuda_graph --enable-rtc --max-inference-delay 4`.
RTC is disabled by default. When enabled the default cap is four future
rows, configurable from one to six within the checkpoint's training limit.
Only WALL-OSS-1.0 dual-arm and full-body Form 2 support this contract.
The client schedules asynchronous execution. The server still handles
one observation and returns one plan per request.

1. Send an ordinary observation with a unique, nonempty `session_id`.
   Reuse it for one control stream with the same embodiment, conditioning
   and instruction. Use a private endpoint. IDs do not authenticate clients.
2. At the next observation send `use_rtc: true`, integer `inference_delay: k`
   and `executed_trajectory`. Supply a contiguous slice of the **last returned**
   valid actions starting at the first still-committed future row. Include
   at least k rows, preferably the whole remaining suffix for a unique match.
   Exclude the observation anchor. Use the arm action dictionary (and any
   corresponding body fields), or an N × 14 matrix of left then right
   xyz, RPY, gripper. `prev_action_chunk` is an alternative field name.
   Use exactly one field. A past-only execution log is insufficient.
3. The server matches the slice at absolute tolerance 0.00005 in wire
   units, anchors the cached physical S/R trajectory at the current state,
   and pins k future rows with the asymmetric training mask. Check
   `rtc.effective_delay` and `rtc.prefix_conditioning` (`full_row_pin`).
   The committed actions remain at the front. Do not execute them twice.
4. The cache keeps one plan per session for ten seconds, up to 64 sessions.
   Missing, expired, ambiguous or mismatched plans return `rtc_prefix_mismatch`
   on the same connection. Resynchronize from a fresh observation with
   `use_rtc: false`. Explicit history remains separate from the committed prefix.

SDK example using two observations and assuming exactly three rows elapsed
before the second observation. No hardware commands are sent.

~~~python
from wall_x import WallOSSPolicy

policy = WallOSSPolicy.from_pretrained(
    model_path, enable_rtc=True, max_inference_delay=4, accelerate="cuda_graph"
)
first = policy.predict(instruction, images, state, session_id="demo")
remaining = {
    arm: {k: v[3:] for k, v in first.actions[arm].items()}
    for arm in ("left_ee", "right_ee")
}
next_plan = policy.predict(
    instruction, next_images, next_state, session_id="demo",
    use_rtc=True, inference_delay=4, executed_trajectory=remaining,
)
~~~

Measured on a shared A800 with ten flow steps. Each cell is P95 in ms
over ten warm in-process requests after two warm-ups, including request
processing, excluding network and controller time. Each row is 33.7 ms.

| Delay | Window (ms) | Arms cached / graph | Full body cached / graph |
| ---: | ---: | ---: | ---: |
| 1 | 33.7 | 305.5 / 181.7 | 291.2 / 206.5 |
| 2 | 67.4 | 279.9 / 171.6 | 291.0 / 179.4 |
| 4 | 134.8 | 320.7 / 173.9 | 292.7 / 177.6 |
| 6 | 202.2 | 279.4 / 169.8 | 275.9 / 176.2 |

Only six rows with a warm graph covered both local P95s in this test.
Warm each layout before timing. Measure end-to-end deadlines on your
controller and handle late responses before attempting hardware execution.

## Inference measurements

Pass `--accelerate none|cached|cuda_graph` to `scripts/run_serving.sh` or set
`accelerate=` in `WallOSSPolicy.from_pretrained`. The default `none` runs the
full model on each flow step. We recommend `cached` on supported B0 SDPA
checkpoints. The first step computes the joint prefix and action tokens.
Linear attention only runs on the language stream. Remaining steps reuse
the prefix keys, values, rotary positions and visibility mask. For stable
shapes, `cuda_graph` captures the action decoder and replays it per remaining
step. Graphs are bounded to four layouts per model. A miss adds warm-up and
capture time. Prefix tensors are refreshed on every request.

Shared A800-SXM4-80GB, PyTorch 2.10.0+cu128, ten steps, one loaded Quanta
engine routing arms-only and full-body requests, batch one, no history.
Each row measures 12 warm in-process Form 2 requests. Server `infer_ms`
excludes image transport and network. Capture includes two warm-up passes.

| Input | Mode | P50 / P95 (ms) | Capture (ms) | Peak allocated / reserved (GiB) |
| --- | --- | ---: | ---: | ---: |
| Arms | none | 895.0 / 988.0 | — | 5.48 / 5.56 |
| Arms | cached | 276.4 / 292.9 | — | 5.49 / 5.55 |
| Arms | cuda_graph | 170.2 / 191.5 | 55.0 | 5.52 / 5.66 |
| Full body | none | 912.4 / 927.6 | — | 5.48 / 5.58 |
| Full body | cached | 279.8 / 305.9 | — | 5.49 / 5.55 |
| Full body | cuda_graph | 163.5 / 170.1 | 55.4 | 5.50 / 5.58 |

All three modes matched the 284 arm and 468 full-body reference arrays
exactly on this host. Recheck numerics and latency after changing hardware,
libraries or weights. The separate WebSocket baseline below includes startup.

We measured the base model on a shared NVIDIA A800-SXM4-80GB with PyTorch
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

## Open-loop evaluation

Start the matching teletwin_desktop or quanta_x1_pro server. In a second terminal, set
`CACHE` to the exact directory printed after `CACHE_READY` with accessible
source videos. The client checks the cache embodiment against the server.
Prepare a cache with `bash scripts/run_training_oss10.sh --config train.yml --prepare-only`
using the [teletwin_desktop](#teletwin_desktop-fine-tuning) or [quanta_x1_pro](#quanta_x1_pro-fine-tuning) mapping.
Keep the cache and source videos accessible from the evaluation machine.
Choose global IDs from the cache manifest or omit the option to use the first
validation episode.

~~~bash
export ROBOT=teletwin_desktop  # Set quanta_x1_pro for full-body replay.
python scripts/draw_openloop_plot.py --uri ws://127.0.0.1:32195 \
    --robot-type "$ROBOT" --oss10-cache "$CACHE" \
    --seed 42 --save-dir ./openloop --plot-rotation-6d
~~~

Replay uses recorded follow states and images with no history. It compares
arm predictions against future master labels, with a separate deterministic noise
draw for each observation. The 31 valid commands span 1.0447 s from the
observation. At 20 Hz, the default stride covers 20 future frames from +50 ms
to +1 s. The script interpolates position and gripper linearly and uses SLERP
for rotation. It discards padding, never extrapolates and shortens the last
window at the episode boundary.

Each episode produces an aligned NPZ (including native commands), JSON
summary and the existing trajectory plot. The mean L1 averages all 14
coordinates across finite paired frames, mixing meters and radians. The JSON
reports `evaluated_finite_rows` and `excluded_nonfinite_rows`; when no paired
frame is finite, `mean_l1` is `null`. The optional 6D plot represents rotations
by the first two rows of each rotation matrix and uses the same finite-row
mask for its mean L1. The
[client implementation](../wall_x/inference/oss10/openloop.py) shows
request construction and response checks.

For quanta_x1_pro, omit `--episode-indices` to replay the first validation episode.
The original `mean_l1`, arm plots and NPZ arrays remain arm-only. The extra
`epN_body.jpg` uses the same plotting function. The NPZ adds `body_states`,
`native_body`, `body_pred`, `body_gt` and `body_valid`. Body predictions are
linearly interpolated onto the same future timestamps and compared against
measured follower state. The JSON reports `body_l1` by channel with units.
`body_mean_l1` averages the five active channels across frames and mixes
physical units. Use per-channel values for interpretation. Lateral velocity
is retained in the arrays and excluded from scoring.

Open-loop replay uses independent observations without RTC or server-managed history.

## Synthetic walkthrough

Use the `oss10` environment and the downloaded base from [Assets](#assets).
Choose a fresh directory and two free GPUs. Set `ROBOT=quanta_x1_pro` in both terminals
for the full-body variant. Stop other servers on the selected devices first.
The generator creates two 48-frame episodes at 20 Hz, three synchronized
videos per episode, Parquet vectors, LeRobot v2.1 metadata and `train.yml`.
The YAML holds one episode out and saves every step for this two-step demo.
These examples test integration only. Never send their outputs to hardware.

~~~bash
export ROBOT=teletwin_desktop
export DEMO="$PWD/demo-$ROBOT"
export NPROC_PER_NODE=2 MASTER_PORT=43897
python scripts/make_synthetic_lerobot_example.py --robot-type "$ROBOT" \
    --output-dir "$DEMO" --checkpoint-path "$MODEL"
bash scripts/run_training_oss10.sh --config "$DEMO/train.yml" --prepare-only
bash scripts/run_training_oss10.sh --config "$DEMO/train.yml" --max-steps 1
bash scripts/run_training_oss10.sh --config "$DEMO/train.yml" \
    --resume-from "$DEMO/run/step_000001"
export STEP="$DEMO/run/step_000002" PACKAGE="$DEMO/run/final"
python scripts/check_oss10_export.py --base "$MODEL" --step "$STEP" \
    --package "$PACKAGE" --fixture "$MODEL/fixtures/$ROBOT" --report "$DEMO/export-check.json"
bash scripts/run_serving.sh --checkpoint-path "$PACKAGE" --robot-type "$ROBOT" \
    --host 127.0.0.1 --port 32195 --cuda-id 0
~~~

In a second terminal with the same checkout and environment, pin the exported
manifest and replay the validation episode. This fresh demo has one cache.
If you changed the mapping, use the exact `CACHE_READY` path instead.

~~~bash
export ROBOT=teletwin_desktop
export DEMO="$PWD/demo-$ROBOT"
export PACKAGE="$DEMO/run/final"
CACHE=$(dirname "$(find "$DEMO/cache" -name _SUCCESS -print -quit)")
python scripts/wall_oss10_client_example.py --robot-type "$ROBOT" --history 4 \
    --manifest-sha256 "$(sha256sum "$PACKAGE/mot.json" | cut -d' ' -f1)"
python scripts/draw_openloop_plot.py --uri ws://127.0.0.1:32195 \
    --robot-type "$ROBOT" --oss10-cache "$CACHE" --oss10-package "$PACKAGE" \
    --save-dir "$DEMO/plots" --plot-rotation-6d
~~~

Inspect the JSON metrics and trajectory plots as described in
[open-loop evaluation](#open-loop-evaluation). For a base-only replay, skip
training and export, use `MODEL` in place of `PACKAGE` and start the base
server with the matching fixture.

Set `dataset.embodiment` to `teletwin_desktop` (the default) or `quanta_x1_pro`.
The cache, server and replay client must select the same mode.

## Automatic dataset preparation

For aligned absolute EE observations and master commands, save this minimal
teletwin_desktop configuration as `train.yml` and launch on one GPU.

~~~yaml
checkpoint_path: /path/to/wall-oss-1.0
output_dir: /path/to/new-run
dataset:
  root: /path/to/lerobot
num_training_steps: 1000
~~~

~~~bash
python -m wall_x.trainer.oss10.train --config train.yml
~~~

Both the direct module and the launcher prepare data automatically. The
launcher also supports `--prepare-only`. With torchrun, global rank zero
prepares the data once and all workers wait for the same verified generation.
The default directory is `<output_dir>/data_cache/<fingerprint>`. Override the
parent with `dataset.cache.directory`. Keep the source videos and cache on
storage visible at the same paths on every host.

Use `dataset.repo_id: org/dataset` in place of `root` for a video-backed
LeRobot v2.1 or v3.0 Hub snapshot. Pin `dataset.revision` for reproducibility
and use `dataset.local_files_only: true` to require an existing snapshot.
Set a shared `HF_HUB_CACHE` for multi-host runs. Explicit `root` or `roots`
take precedence. A dataset ID does not convert action semantics.

The two released profiles require `observation.images.front`,
`observation.images.left_wrist`, `observation.images.right_wrist`,
`observation.state` and `action`. Override individual fields, for example
`cameras: {front: observation.images.top}` under `dataset`. Default vector
order is left then right, each with XYZ, orientation and gripper. The
selected arm width selects RPY (14) or row-major 6D (20), with six extra
measurements for Quanta state. Explicit `columns`, `key` and `rotation`
override these defaults. The default offset is zero. Verify the capture
clock and command alignment before training. Sources faster than 20 Hz need
`alignment: {action_offset: 0, resample_to_20hz: true}` for aligned frames.
Lower rates and delta commands require a separate adapter.

## quanta_x1_pro fine-tuning

Copy the [quanta_x1_pro example](../workspace/example/oss10_quanta_x1_pro_lerobot.yml)
to `train.yml`. Use a separate run per embodiment. Map three synchronized
videos and two absolute vectors in a video-backed LeRobot v2.1 or v3.0
dataset. Provide at least two episodes per source for the train/validation split.

| Field | Row-major 6D | RPY | Contents |
| --- | ---: | ---: | --- |
| `observation.state` | 26 | 20 | Measured left arm, right arm, then six body readings |
| `action` | 20 | 14 | Recorded left and right master commands |

Each arm is XYZ in meters, orientation (first two matrix rows or roll, pitch,
yaw in radians), and Gripper-G opening in radians. Append measured
`[vx, vy, wz, lift, head_yaw, head_pitch]` to the state only, in the units
listed above. Pitch is positive down. Convert other sign conventions first.
The loader rejects missing or nonfinite readings, invalid odometry and head
sentinels. For wider features use `state.columns` or `action.columns` to
select the required fields by name or zero-based index in the specified order.
For example, map indices 0 through 19 for a 26-column row6d command with
six unused trailing fields. Set `rotation: rpy` independently for each RPY vector.

Set `alignment.action_offset` in source frames. A value of 1 pairs state
and image i+1 with command i. Body targets always follow the observation
clock. S supervises absolute body readings, with vy masked. R supervises
only the master arms. The current observation contains all six body readings.
Use the checkpoint's frozen statistics. Omit `prompt_robot_id` to select
quanta_x1_pro automatically.

Set the model, output, dataset and camera paths as in the teletwin_desktop recipe
and run the same launcher. To validate preparation first, run

~~~bash
bash scripts/run_training_oss10.sh --config train.yml --prepare-only
NPROC_PER_NODE=2 bash scripts/run_training_oss10.sh --config train.yml
~~~

## teletwin_desktop fine-tuning

Use the same `oss10` environment. Copy the
[example YAML](../workspace/example/oss10_teletwin_desktop_lerobot.yml) to `train.yml`.
Set `checkpoint_path` to the original model, choose a fresh `output_dir`,
and set `dataset.root` or a list in `dataset.roots` for compatible recordings.
The example expects 20 Hz teletwin_desktop episodes with three synchronized videos,
follow poses in `observation.state` and recorded master commands in `action`.
Verify the camera keys, rotation convention, units and command offset before
starting. Apply gripper zero calibration only to uncorrected follow states.
The launcher prepares a shared fingerprinted cache automatically. Keep the source videos
available. To prepare without launching workers, add `--prepare-only`.

~~~bash
export NPROC_PER_NODE=2 MASTER_PORT=43897
bash scripts/run_training_oss10.sh --config train.yml
~~~

This recipe runs FSDP2 with BF16 compute, FP32 gradient reduction and AdamW.
It updates the vision and language layers, action expert and both output heads.
For two hosts, run the command below on each host with the actual master
hostname and shared paths. Set `NODE_RANK=1` on the second host.
See the [cluster launch instructions](CLUSTER.md#multi-node-wall-oss-10).

~~~bash
NNODES=2 NODE_RANK=0 NPROC_PER_NODE=4 MASTER_ADDR=train-0.example.org MASTER_PORT=29501 \
  bash scripts/run_training_oss10.sh --config /shared/train.yml
~~~

Each image anchors one synchronous Task B block. The sampler interpolates
position and grip linearly and rotations with SLERP at 33.7 ms intervals.
It defaults to 8, 16 or 32 future steps and up to four paired history steps.
For horizon H, S predicts follow offsets 1 through H and R predicts master
offsets 0 through H−1 in the current follow frame. The current follow pose
is known. Only present fields get tokens. For teletwin_desktop, all six body channels are masked. The model uses the serving prompt, frozen normalization statistics
and the Gripper-G fingertip loss. The default recipe uses recorded commands with no RTC delay.

### Sampling options

New runs and open-loop replay use seed 42 unless explicitly overridden.
Preserve the original seed, sampling options and data cache for resume.
The optional top-level YAML block below reproduces the defaults.

~~~yaml
seed: 42
sampling:
  horizons: [8, 16, 32]
  horizon_probs: [0.3333333333333333, 0.3333333333333333, 0.3333333333333333]
  hist_lens: [0, 2, 4]
  hist_probs: [0.35, 0.25, 0.40]
  rtc_prob: 0.0
  rtc_max_delay: 5
  row_pin_prob: 0.7
~~~

Use strictly increasing integer horizons from 2 through the model limit
(up to 32) and history lengths from 0 through 4. Each probability vector
must have the same length as its candidates and sum to one. Zero weights
exclude candidates. Custom lists default to uniform weights. Near episode
boundaries the loader restricts future windows to available frames and
clips history. The largest active lengths define the sample tensors.
Changing sampling leaves the serving horizon unchanged. A positive
`rtc_prob` samples known command prefixes in training. The sampler shares
the prefix layout within a microbatch and draws flow time separately for
each sample. `rtc_max_delay` (1–7) includes the anchor and is capped at
the sampled horizon minus one. `row_pin_prob` (0–1) selects complete S/R
row pins instead of command-only pins. For example, use `rtc_prob: 0.75`,
`rtc_max_delay: 7` and `row_pin_prob: 1.0` to train up to six future rows.
Checkpoints track the largest full-row future delay actually consumed across
ranks, including before resume. Export writes it as `trained_max_inference_delay`.
Legacy fine-tunes without a recorded limit and synchronous-only fine-tunes
advertise zero. This is a training coverage measure, not a quality guarantee.

For a smoke test, append `--max-steps 1` to the training command. This writes
a checkpoint even between save intervals. Resume with the same configuration,
GPU count and cache. Set `RUN` to the configured output directory.

~~~bash
export RUN=/path/to/runs/wall-oss-1.0_01
bash scripts/run_training_oss10.sh --config train.yml \
    --resume-from "$RUN/step_000001"
~~~

Inspect `metrics.jsonl` for per-source counts and both head updates.
`validation.jsonl` measures fixed-noise loss on sampled held-out frames.
Use open-loop replay to inspect physical commands.

### Batching and throughput

Global batch size is `WORLD_SIZE × micro_batch_size × gradient_accumulation_steps`.
Start a new run on a large dataset with the following settings.

~~~yaml
micro_batch_size: 4
gradient_accumulation_steps: 1
gradient_checkpointing: true
foreach: true
dataloader:
  num_workers: 4
  persistent_workers: true
  prefetch_factor: 2
  pin_memory: true
~~~

Omitting these settings uses one sample per microstep and zero workers.
AdamW uses foreach by default on CUDA and a scalar loop with CPU offload.
Gradient synchronization runs on the last accumulation microstep. For
tight memory budgets set `sync_each_micro_step: true` to avoid retaining
unsharded gradients. Keep checkpointing enabled until you measure headroom.
Worker count is per rank. Budget CPU cores, shared memory and file handles
for all ranks, and reduce workers first if decoding saturates storage.

Batch sizes 2, 4 and 8 group the actual history and prediction lengths
within one embodiment and synchronous S/R layout. The sampler shuffles
complete global batches and discards incomplete tails per layout and
accumulation window. This changes sample order. For very short episodes or
tiny datasets use `micro_batch_size: 1` and adjust accumulation to preserve
the global batch. The fingertip training objective averages valid examples
after normalizing each example. Logged channel MSEs pool supervised elements.
Batched BF16 kernels can round differently from four single forwards, even
with fixed images, tokens, timesteps and noise. Expect small differences in
predictions and gradients, and potentially larger differences in AdamW
updates for weights whose gradients are near zero.

The checkpoint cursor counts completed samples per rank in the current epoch.
Changing DataLoader prefetch or worker settings is safe. Preserve dataset,
seed, world size, sampling mode, batch size, optimizer and accumulation when
resuming. Older checkpoints use batch size one. To change these settings,
start a new run. Export reads the saved weights independently of the sampler.

`metrics.jsonl` reports seconds per optimizer update. `t_data` measures exposed
input wait, preprocessing and transfer submission. `t_fwd` and `t_bwd` use GPU
events. `t_step` includes gradient checks, clipping and AdamW. Each uses the
slowest rank. `samples_per_sec` covers the global batch and excludes validation
and checkpoint I/O. `peak_vram_allocated_gib` and `peak_vram_reserved_gib` are
process allocator high-water marks, maximized across ranks.

On one shared A800 80 GB with FSDP2 CPU offload we measured the following
seconds per optimizer update on real three-camera dual-arm episodes.
Each run used 11 updates with four samples each. We excluded the first update,
validation and checkpoint I/O. All times are means, memory values are peaks.

| Batch × accumulation | Workers | Foreach | Data | Forward | Backward | Step | Samples/s/GPU | Allocated / reserved GiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 4 | 0 | off | 1.066 | 2.708 | 11.472 | 10.687 | 0.154 | 4.11 / 8.32 |
| 4 × 1 | 4 | on | 0.070 | 0.626 | 1.012 | 9.237 | 0.365 | 4.14 / 7.01 |

Both runs enabled gradient checkpointing. The baseline synchronized on every
microstep. The 2.37× throughput ratio combines batching, different sampled
windows, prefetch and optimizer changes. CPU offload makes optimizer time
especially prominent. Turning off checkpointing for batch four exhausted
the 11.10 GiB process allocation limit. These results do not predict
multi-node scaling or a dedicated GPU's throughput.

### Optional Weights & Biases logging

Default fine-tuning logs to local JSONL files and does not require W&B.
To enable online tracking, install the optional dependency in the training
environment from the repository root.

~~~bash
python -m pip install -r requirements-oss10-wandb.txt
~~~

Then add this section to your training YAML before starting a new run.

~~~yaml
wandb:
  enabled: true
  entity: your-team
  project: your-project
  name: your-run-name
~~~

For a self-hosted instance, set `WANDB_BASE_URL` before login and training.
Use an existing W&B login or provide `WANDB_API_KEY` through the job's secret
manager. Keep credentials out of the YAML. Use online mode for run recovery.
Omit the section or set `enabled: false` to train without W&B.

Only rank zero logs metrics. Look for `WANDB_READY` in the training log and
`wandb_run.json` in the output directory. Each completed checkpoint stores
its own run ID in `trainer.json`. With tracking enabled, `--resume-from`
requires the same server, entity, project and existing run. Keep the training
configuration, including the tracking settings, unchanged on resume. If the server has
already recorded steps beyond the checkpoint, training replays those steps
locally and resumes reporting at the next unlogged step.

Both `train/` and `validation/` report `loss_S` (follower state) and `loss_R`
(master command). Each head also reports arm position, 6D rotation and gripper
MSE, for example `train/loss_R_position`, `train/loss_R_rotation` and
`train/loss_R_gripper`. The corresponding pooled metrics are `loss_position`,
`loss_rotation` and `loss_gripper`. Head metrics include any supervised body
channels on `quanta_x1_pro`. Arm metrics use only the two arms.

These diagnostics divide unweighted squared error in normalized model space
by the number of supervised elements across microsteps and ranks. Validation
uses its own counts. When supervised, fingertips have a separate `loss_tip`
and a physical error `tip_err_mm` in millimeters. Missing supervision omits
the metric. The weighted training objective cannot be
reconstructed by adding these values. Local training and validation JSONL
records include the same diagnostics under `loss_breakdown` even with W&B off.

## Export and verification

On normal completion (including a planned `--max-steps` stop), rank zero
publishes **`$RUN/final/`** after distributed cleanup. Wait for
`FINAL_EXPORT_OK` before loading that directory in the SDK or serving.
Use `$RUN/step_XXXXXX` with `--resume-from`. These FSDP checkpoints contain
optimizer, RNG and other training state. Keep the run metadata and exact
training base as well. An interruption does not publish a new final package.

The following optional top-level YAML settings can change on resume.
Their defaults are:

~~~yaml
auto_export_final: true
export_every_save: false
keep_last_checkpoints: null
~~~

- Set `export_every_save: true` to publish `inference/step_XXXXXX/` after
  every successful save, including the stop step. All ranks wait until
  export and pruning finish. Each package is a separate copy. Allow extra
  CPU memory, disk space and time for weight checksums and serialization.
- Set `keep_last_checkpoints: 2` to keep the two newest training steps.
  The default retains all. Pruning runs after any per-save export and
  never removes `inference/`, `final/`, fitted bases or cache directories.
  An inference package alone cannot resume optimization.
- To export a completed checkpoint manually, use the following command.
  It reads the direct parent model from `trainer.json` and verifies the
  recorded manifest digest. For LIBERO this is the fitted `libero_base`.

~~~bash
export STEP="$RUN/step_000001"
python -m wall_x.trainer.oss10.export --step "$STEP"
export PACKAGE="$RUN/inference/$(basename "$STEP")"
~~~

If the run moved, supply the identical original base with `--base` or
`--checkpoint-path`. Specify `--out` for a custom destination. CLI exports
refuse to replace an existing directory by default. Use `--overwrite` only
for a dedicated package directory. The exporter verifies a sibling staging
directory first, then swaps directories where supported. Filesystems without
directory exchange use a backup and rename with rollback on failure.
Automatic exports refresh existing packages. If an export fails, keep the
completed checkpoint and retry the command above.

The export check first checks the original base against
its Golden fixture. It then compares the exported FP32 tensors and model
outputs with an independent restore of the trained checkpoint. For a
quanta_x1_pro run set `GOLDEN="$GOLDEN_QUANTA"` and `ROBOT_TYPE=quanta_x1_pro`. For
teletwin_desktop use the teletwin_desktop fixture and `ROBOT_TYPE=teletwin_desktop`.

~~~bash
export STEP="$RUN/step_000001"
export PACKAGE="$RUN/inference/$(basename "$STEP")"
python scripts/check_oss10_export.py --base "$MODEL" --step "$STEP" \
    --package "$PACKAGE" --fixture "$GOLDEN" --report export-check.json
bash scripts/run_serving.sh --checkpoint-path "$PACKAGE" --robot-type "$ROBOT_TYPE" \
    --host 127.0.0.1 --port 32195 --cuda-id 0
~~~

The original Golden outputs apply only to the base weights. For fine-tuned
[open-loop evaluation](#open-loop-evaluation), add
`--oss10-package "$PACKAGE"` to the evaluation command. The client verifies
the serving manifest and `finetune_step`. The original `checkpoint_step`
continues to identify the base release.

For the single-arm simulator, see the [LIBERO Panda fine-tuning and evaluation guide](LIBERO_OSS10.md).
