# Wall-X

<div align="left">

<a href="https://huggingface.co/x-square-robot">
  <img src="https://img.shields.io/badge/Hugging%20Face-x--square--robot-FFB000?style=for-the-badge&logo=huggingface&logoColor=000" alt="Hugging Face">
</a>
<a href="https://x2robot.com/en/research/68bc2cde8497d7f238dde690">
  <img src="https://img.shields.io/badge/Project-1E90FF?style=for-the-badge&logo=google-chrome&logoColor=fff" alt="Project Page">
</a>

<br/>
<img src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat&logo=python&logoColor=fff" alt="Python 3.10">
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=fff" alt="PyTorch">
<img src="https://img.shields.io/badge/FlashAttention-0F9D58?style=flat&logo=nvidia&logoColor=fff" alt="FlashAttention">
<img src="https://img.shields.io/badge/LeRobot-222?style=flat&logo=huggingface&logoColor=ffd21e" alt="LeRobot">
<img src="https://img.shields.io/badge/CUDA-12.8-76B900?style=flat&logo=nvidia&logoColor=fff" alt="CUDA">
<img src="https://img.shields.io/badge/OS-Ubuntu%2022.04-E95420?style=flat&logo=ubuntu&logoColor=fff" alt="Ubuntu 22.04">

</div>

## Choose your environment

Start with a clean Python 3.10 environment and CUDA 12.8. Run the installer from the checkout root.

| Goal | Install | Dependencies |
| --- | --- | --- |
| New users · WALL-OSS-1.0 | `bash scripts/install_gpu.sh oss10` | [requirements-oss10.txt](requirements-oss10.txt) |
| Reproduce Wall-OSS-0.5 | [Separate 0.5 installation](#install-wall-oss-05) | [requirements.txt](requirements.txt) |

## Quickstart without a robot

Run these ten lines in the WALL-OSS-1.0 GPU environment. The first run downloads the weights.
For a local copy, replace the Hub ID with the downloaded directory. This uses synthetic RGB images
and states, starts no service and sends no commands. Expect 31 future rows, two arm keys with XYZ
shapes `(31, 3)` and elapsed seconds for the first prediction, excluding loading.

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

## Building General-Purpose Robots Based on Embodied Foundation Model

We are building embodied foundation models to capture and compress the world's
most valuable data: continuous, high-fidelity physical interaction.

By creating a direct feedback loop between model decisions and the body's lived
experience, we enable generalizable intelligence that understands not just how
the world works, but how to act effectively within it.

## Repository

This repository provides the training and inference code for the WALL series
open-source embodied foundation models. It includes LeRobot data preparation,
model configuration, flow-matching and FAST action branches, public serving and
evaluation utilities, and exported CUDA operator sources that compile during
package installation.

## News

- [1.3.0] WALL-OSS-1.0 adds dual-head inference, LeRobot fine-tuning and
  open-loop evaluation for teletwin_desktop dual arms and quanta_x1_pro. It replaces the
  interim single-head Qwen3.5 model. Only Wall-OSS-0.5 and WALL-OSS-1.0
  are maintained. For single-head Qwen3.5 weights, check out the previous
  main commit `2c74289`. We recommend tagging that commit as
  `legacy-qwen35-single-head` for reproducibility (proposed tag).

- [June 2026] Wall-X 1.1.0 updates the open-source training and inference
  stack for Wall-OSS-0.5, including the public serving/evaluation runtime,
  DMuon training support, and install-time CUDA operator builds.
- [May 2026] We introduce [**WALL-WM: Carving World Action Modeling at the Event Joints**](https://arxiv.org/pdf/2606.01955), a World Action Model that couples future-video imagination with action prediction at semantic event boundaries.
- [May 2026] We introduce [**Wall-OSS-0.5: A Deployment-Ready VLA with Gradient-Bridged Pretraining**](https://arxiv.org/pdf/2605.30877v2), an open-source model for directly deployable real-robot manipulation and downstream adaptation.
- [Sept 2025] We introduce [**WALL-OSS: Igniting VLMs toward the Embodied Space**](https://arxiv.org/pdf/2509.11766), an end-to-end embodied foundation model that leverages large-scale multimodal pretraining to achieve embodiment-aware vision-language understanding, language-action association, and robust manipulation capability.

## Models

| Checkpoint | Installer target | Where to start |
| --- | --- | --- |
| [Wall-OSS-0.5](https://huggingface.co/x-square-robot/wall-oss-0.5) (Qwen2.5-VL) | `oss05` | [LeRobot training](#training), [serving and evaluation](#inference) |
| [WALL-OSS-1.0](https://huggingface.co/x-square-robot/wall-oss-1.0-nano) (Qwen3.5-2B, dual head) | `oss10` | [Model card](docs/MODEL_CARD_WALL_OSS_1_0.md) · [Smoke test](docs/WALL_OSS_1_0.md#synthetic-walkthrough) · [teletwin_desktop replay](docs/WALL_OSS_1_0.md) · [quanta_x1_pro full-body replay](docs/WALL_OSS_1_0.md#quanta_x1_pro-full-body-replay) · [Open-loop evaluation](docs/WALL_OSS_1_0.md#open-loop-evaluation) · [teletwin_desktop fine-tuning](docs/WALL_OSS_1_0.md#teletwin_desktop-fine-tuning) · [quanta_x1_pro fine-tuning](docs/WALL_OSS_1_0.md#quanta_x1_pro-fine-tuning) |

Both models use `bash scripts/run_serving.sh --checkpoint-path DIR`.
Wall-OSS-0.5 returns raw actions by default. WALL-OSS-1.0 uses S and R together
during denoising and returns R arm commands plus S body predictions on quanta_x1_pro. The new package identifies itself as
`model_id=wall-oss-1.0`. Pass the downloaded Hub root or its `model/`
directory. Both use the same strict verification. [Download and check the
base](docs/WALL_OSS_1_0.md#assets) before trying the standalone client.

Use `--robot-type teletwin_desktop` (default) for dual arms or `--robot-type quanta_x1_pro` for full-body inference. Use the same name for `dataset.embodiment` and the corresponding Golden fixture directory.

### WALL-OSS-1.0 inference measurements

On a shared NVIDIA A800-SXM4-80GB, the PyTorch reference path with native PD
acceleration disabled produced the following results for batch-one requests
without history. Memory is per-process PyTorch tensor allocation. Timings use
server `infer_ms`, with 20 requests after warm-up. See the
[measurement method](docs/WALL_OSS_1_0.md#inference-measurements) for input sizes,
cache conditions and exclusions.

| Robot | Loaded (GiB) | Peak (GiB) | First request (ms) | Warm P50 (ms) | Warm P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| teletwin_desktop | 5.105 | 5.486 | 4026.8 | 915.2 | 962.0 |
| quanta_x1_pro | 5.105 | 5.484 | 3395.1 | 886.5 | 1030.7 |

For faster inference, pass `--accelerate cached` to the server or
`accelerate="cached"` to `WallOSSPolicy.from_pretrained`. In a separate A800
benchmark, warm P50 fell from 895/912 ms to 276/280 ms (arms/body), and
to 170/164 ms with `cuda_graph`. See [conditions](docs/WALL_OSS_1_0.md#inference-measurements).
The default is `none`.

Native [real-time chunking](docs/WALL_OSS_1_0.md#real-time-chunking) is opt-in.
Use `--enable-rtc --max-inference-delay 4` with a compatible checkpoint and
a client that returns the committed trajectory. The default remains synchronous.
On the test A800, even CUDA Graph replay missed the four-row deadline.

### Network settings

The service listens on `127.0.0.1:32195` by default.
For a remote client, pass `--host` with the server's private interface address.
Use a trusted network or an authenticated tunnel. The WebSocket server does
not authenticate clients. Health checks use `/healthz`. WALL-OSS-1.0 accepts up to 12 MiB per
message. Form 2 validation errors are MessagePack maps with an error code and
request ID. Correct the input before retrying on the same connection.
The default `x2robot_sync` profile sends 31 commands. Select
`--response-profile standard` for 32 rows including one terminal repeat.
For synchronous clients without explicit history use `--no-history`.
Wall-OSS-0.5 retains the 32 MiB limit and closes on text errors. The default preprocessing path uses the reference
image pipeline. Enable fast preprocessing only after validating Wall-OSS-0.5 outputs.

Wall-OSS-0.5 disables custom FAST action tokenizer code by default. If a tokenizer
requires custom Python code, review it first and set `WALLX_TRUST_REMOTE_CODE=1`
only for the trusted process. Checkpoint YAML cannot grant this permission.

## Environment Setup

For scheduled jobs, see [GPU cluster setup](docs/CLUSTER.md) for local storage, network access, CUDA builds and worker launch commands.

Use a separate Python 3.10 environment for each model. Wall-OSS-0.5 uses
Transformers 4.57.6 and LeRobot 0.4.4. WALL-OSS-1.0 uses Transformers 5.2.0 and its
own LeRobot reader. Installing both dependency sets together breaks the Hub
and NumPy version constraints.

On Linux, start from a clean checkout with Git, GCC/G++, Linux input headers
(for evdev), an NVIDIA driver compatible with cu128 and a CUDA 12.8 toolkit.
Set *CUDA_HOME* to the toolkit root if nvcc is outside PATH. Run the commands
for the model you need from the repository root.

### Install Wall-OSS-0.5

~~~bash
conda create -y -n wallx-oss05 python=3.10 pip=24.3.1
conda activate wallx-oss05
bash scripts/install_gpu.sh oss05
~~~

### Install WALL-OSS-1.0

~~~bash
conda create -y -n wallx-oss10 python=3.10 pip=24.3.1
conda activate wallx-oss10
bash scripts/install_gpu.sh oss10
~~~

The [installer](scripts/install_gpu.sh) installs PyTorch 2.10.0+cu128 first,
then the model dependencies, including Wall-OSS-0.5 fine-tuning dependencies, and runs pip check and
native import checks. It builds Wall-OSS-0.5 in editable mode so source
launchers find its CUDA operators. Keep that checkout in place. WALL-OSS-1.0 uses
a wheel without the Wall-OSS-0.5 extension. Use a clean checkout for WALL-OSS-1.0 source
commands so they cannot import a leftover Wall-OSS-0.5 binary.

- The tested GPU is an A800 (SM80). On a build host without a visible GPU,
  set TORCH_CUDA_ARCH_LIST to the target architecture, e.g. 8.0 for A800.
  Make sure third-party CUDA wheels match Python, Torch, CUDA and the C++ ABI.
- If a compiler runs out of memory, retry with MAX_JOBS=1. Use a node-local
  TMPDIR and TRITON_CACHE_DIR on network filesystems.
- Keep the optional LIBERO simulator in a separate environment. Its NumPy
  requirement conflicts with the Wall-OSS-0.5 LeRobot training environment.

### Building from public sources

The installer needs PyPI and the PyTorch cu128 index. Wall-OSS-0.5 also
fetches a pinned DMuon revision from GitHub. FlashAttention 2.8.3 on
Torch 2.10 may need a lengthy CUDA build. For a source build on A800,
set `FLASH_ATTENTION_FORCE_BUILD=TRUE`, `FLASH_ATTN_CUDA_ARCHS=80` and
`TORCH_CUDA_ARCH_LIST=8.0` before installing. Use `NVCC_THREADS=1` to
limit compiler memory. A GPU-specific build must be rebuilt for other SMs.

On Linux x86-64 with the matching ABI, WALL-OSS-1.0 downloads the causal-conv1d
wheel from its GitHub release, verifies SHA-256 and aligns the local filename
with the version in its metadata. If GitHub assets are unavailable, use
`WALLX_CAUSAL_SOURCE=1 CAUSAL_CONV1D_FORCE_BUILD=TRUE` for a source build.
For a public PyPI mirror, set `PIP_INDEX_URL` and verify downloaded packages
against PyPI hashes. The Torch step uses its own index.

The tested stack is the default. See [installation overrides](docs/CLUSTER.md#installation-overrides)
for other toolchains. WALL-OSS-1.0 reads its identity and statistics from
the model directory. Verify the download independently before use. You can
start a new run from an exported package. Keep that same parent for export.
See [sampling options](docs/WALL_OSS_1_0.md#sampling-options) for window choices
and seed 42. Serving defaults to `--num-inference-timesteps 10`.

For the dual-head model follow the [WALL-OSS-1.0 guide](docs/WALL_OSS_1_0.md)
for the package layout, numerical check and local replay.

## Python SDK

Install the environment for your checkpoint. With synchronized RGB frames
(`images` keyed by `front`, `left_wrist`, `right_wrist`) and a Form 2 `state`,
call the model in process. A local checkpoint directory also works offline.

~~~python
from wall_x import WallOSSPolicy

policy = WallOSSPolicy.from_pretrained(
    "x-square-robot/wall-oss-1.0-nano", robot_type="teletwin_desktop"
)
out = policy.predict("Pick up the ball.", images, state)
print(out.valid_rows, out.actions["left_ee"]["position"][0])
~~~

See [the runnable SDK example](docs/WALL_OSS_1_0.md#python-sdk) for input shapes,
physical units and the Wall-OSS-0.5 output convention.

### WALL-OSS-1.0 inference profiles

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

Select `embodiment=` and check the handshake. See [routing and tool frames](docs/WALL_OSS_1_0.md#embodiment-selection).
[LIBERO single-arm fine-tuning and closed-loop evaluation](docs/LIBERO_OSS10.md)
use a separate `libero_panda/gripper` export. Benchmark results are pending completion of training and evaluation.

## Training

WALL-OSS-1.0 writes a standalone inference package to `<output_dir>/final/`
by default. Use a completed `step_XXXXXX` to resume training. To export an
earlier checkpoint run `python -m wall_x.trainer.oss10.export --step /path/to/run/step_002000`.
See [save, export and retention options](docs/WALL_OSS_1_0.md#export-and-verification).

For **WALL-OSS-1.0**, follow [teletwin_desktop](docs/WALL_OSS_1_0.md#teletwin_desktop-fine-tuning) or [quanta_x1_pro fine-tuning](docs/WALL_OSS_1_0.md#quanta_x1_pro-fine-tuning) to prepare LeRobot recordings, resume a run and export a serving directory.

For aligned 20 Hz dual-arm LeRobot recordings with the
[default columns](docs/WALL_OSS_1_0.md#automatic-dataset-preparation), save this
as `train.yml` and start a single GPU run. Rank zero builds or reuses
`<output_dir>/data_cache` automatically.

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

For large WALL-OSS-1.0 datasets start with `micro_batch_size: 4`, one accumulation
step, four workers per rank and gradient checkpointing. The [training benchmark](docs/WALL_OSS_1_0.md#batching-and-throughput)
measured 0.154 to 0.365 samples/s on one shared A800 with CPU offload.
For small datasets keep the default batch size of one.
Run the same command on each host for [distributed training](docs/CLUSTER.md#multi-node-wall-oss-10),
using a distinct `NODE_RANK` and a shared master address and port.

~~~bash
NNODES=2 NODE_RANK=0 NPROC_PER_NODE=4 MASTER_ADDR=train-0.example.org MASTER_PORT=29501 \
  bash scripts/run_training_oss10.sh --config /shared/train.yml
~~~

The following training and inference examples use **Wall-OSS-0.5**.

### Finetune on LeRobot Datasets

Before training, see `workspace/README.md` for configuration details,
including:

- Training script configuration
- GPU setup
- Model and data paths
- Robot DOF configuration
- Training hyperparameters

For a one-step Wall-OSS-0.5 check, [download the base weights](workspace/README.md#11-download-wall-oss-05)
and copy the [dual-arm example](workspace/example/lerobot/wall_oss05_dualarm_smoke.yml).
Set the checkpoint, dataset, statistics and output paths. Check the camera
keys and pose layout before computing statistics. This example uses absolute
XYZ, 6D rotation and a gripper per arm, left arm first. It trains on relative
poses and pads the 20 channels to 26. Use a new output directory.

~~~bash
conda activate wallx-oss05
CONFIG=/path/to/my_dualarm.yml
python scripts/compute_norm_stats.py --train_config "$CONFIG"
WALLX_VISION_ATTN_IMPLEMENTATION=flash_attention_2 torchrun --nproc_per_node=2 -m wall_x.trainer.fsdp_trainer.train_fsdp --config "$CONFIG"
~~~

Use the base model's 512-bin text state encoding in this example. The
trainer reads it from `task.use_state_string_representation` and
`data.state_bins`. The first update saves checkpoint `0`. For a full run, set the scheduler
duration, warmup, logging and save intervals for your dataset. For a custom
robot see the [mapping template](workspace/example/lerobot/qwen2_5_lerobot_template.yml).

For Wall-OSS-0.5 fine-tuning, normalization, LIBERO evaluation, and open-loop
WebSocket evaluation instructions, see `workspace/README.md`.

### Wall-OSS-0.5 inference export

Use a completed, unsharded Wall-OSS-0.5 LeRobot fine-tuning checkpoint
with a typed `config.yml`, `model.safetensors`, processor and tokenizer
files, and `norm_stats.json`. Run in the Wall-OSS-0.5 environment on CPU.
Choose a new output directory outside the checkpoint.

~~~bash
python -m wall_x.trainer.export_oss05 \
  --checkpoint-path /path/to/output/0 --out /path/to/oss05-serving
~~~

The export keeps the model tensors in their original precision and verifies
them on readback. It omits training state and redundant normalizer buffers.
Serving rebuilds the normalizers from the packaged action and state quantiles.
Allow space for a full copy of the model. This command supports the standard
LeRobot flow setup without an external action tokenizer. The flat base
checkpoint and WALL-OSS-1.0 use different formats.

Copy the entire output directory and use it as `CKPT` in the
[serving example](#websocket-serving). Keep the original checkpoint for
training. Before distribution, review custom metadata and replay a known
observation with identical preprocessing and noise.

## Inference

For WALL-OSS-1.0 see [teletwin_desktop](docs/WALL_OSS_1_0.md#local-replay) or [quanta_x1_pro full-body](docs/WALL_OSS_1_0.md#quanta_x1_pro-full-body-replay) inference.

### Basic Action Inference

For a minimal end-to-end example, run:

```bash
python scripts/fake_inference.py --checkpoint-path /path/to/checkpoint
```

This script demonstrates how to:

- Load the Wall-OSS model with `Qwen2_5_VLMoEForAction.from_pretrained()`
- Prepare proprioceptive inputs, attention masks, and dataset specs
- Run inference in `validate` mode at bfloat16
- Validate output shape and check numerical stability

### Simulator Evaluation

For WALL-OSS-1.0, follow the [LIBERO Panda training and closed-loop evaluation guide](docs/LIBERO_OSS10.md).

#### Wall-OSS-0.5

Convenience launchers for closed-loop simulator evaluation live under
`scripts/`. LIBERO simulator setup is optional and documented with the helper
scripts; see `scripts/README.md`.

```bash
bash scripts/run_libero.sh /path/to/checkpoint
```

### WebSocket Serving

For a local quanta_x1_pro replay, use the Wall-OSS-0.5 base directory or the
checkpoint from the dual-arm example. Both must contain a `config.yml`.
The published 0.5 base uses a flat `dof_config`. When the typed loader warns
that `task.dof_config` is empty, the service can still load the flat layout.
Verify the actual health response and replay output before deployment.

~~~bash
conda activate wallx-oss05
export ENABLE_FAST_PREPROCESS=false
export WALLX_VISION_ATTN_IMPLEMENTATION=flash_attention_2
CKPT=/path/to/output/0
bash scripts/run_serving.sh \
  --checkpoint-path "$CKPT" --train-config-path "$CKPT/config.yml" \
  --host 127.0.0.1 --port 32195 --cuda-id 0 --robot-type quanta_x1_pro \
  --serialize-actions --action-horizon 32
~~~

From a second shell run `curl -f http://127.0.0.1:32195/healthz`.
Use the [WALL-OSS-1.0 startup command](docs/WALL_OSS_1_0.md#local-replay) for the dual-head bundle.

The wrapper has no built-in checkpoint path. It returns raw model action chunks
by default, which is suitable for open-loop evaluation. Pass
`--serialize-actions` for clients that expect robot-serialized actions.

### Open-Loop WebSocket Evaluation

To compare predictions from a running Wall-X WebSocket server against LeRobot
ground truth, omit `--serialize-actions` when starting the 0.5 server.
Then run the evaluator against that server.

```bash
python scripts/draw_openloop_plot.py \
  --uri ws://127.0.0.1:32195 \
  --dataset-root /path/to/lerobot_dataset \
  --train-config /path/to/config.yml \
  --episode-indices 0,1,2
```

## Join Our Community

Scan the QR code on WeChat to join the discussion group.

<img src="assets/QRcode_community.jpg" alt="QR Code" width="400">

## Cite Us

If you find WALL-OSS models useful, please cite:

```bibtex
@article{zhai2025igniting,
  title   = {Igniting VLMs Toward the Embodied Space},
  author  = {Zhai, Andy and Liu, Brae and Fang, Bruno and Cai, Chalse and Ma, Ellie and Yin, Ethan and Wang, Hao and Zhou, Hugo and Wang, James and Shi, Lights and Liang, Lucy and Wang, Make and Wang, Qian and Gan, Roy and Yu, Ryan and Li, Shalfun and Liu, Starrick and Chen, Sylas and Chen, Vincent and Xu, Zach},
  journal = {arXiv preprint arXiv:2509.11766},
  year    = {2025}
}
```
