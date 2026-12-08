# Qwen3.5-2606 environment

Use a new Linux x86_64 environment for the desktop 2606 SDPA/AdamW path.
The inference recipe was installed into a new isolated environment on 2026-12-08
and loaded the standard-vision takeover checkpoint. See
[FRESH_INSTALL_VALIDATION.md](FRESH_INSTALL_VALIDATION.md) for results and limits.
The optional desktop training overlay (`requirements-qwen35-training.txt` plus
`lerobot==0.4.4 --no-deps`) was also installed into the same isolated
environment and verified with a 2-step single-GPU FSDP2 training, checkpoint
save, and offline reload check (see [FRESH_INSTALL_VALIDATION.md](FRESH_INSTALL_VALIDATION.md)).

## Reference versions

| Component | Observed version |
| --- | --- |
| Python | 3.10.22 |
| torch / torchvision / torchaudio | 2.10.0+cu128 / 0.25.0+cu128 / 2.10.0+cu128 |
| Transformers / Accelerate / PEFT | 5.2.0 / 1.13.0 / 0.18.1 |
| flash-linear-attention / fla-core | 0.5.2 / 0.5.2 |
| causal-conv1d / Triton / einops | 1.6.2.post1 / 3.6.0 / 0.8.2 |
| LeRobot / datasets / huggingface-hub | 0.4.4 / 4.8.5 / 1.33.0 |
| NumPy / pandas / PyArrow | 1.26.4 / 2.3.3 / 22.0.0 |
| Pillow / packaging / fsspec | 11.3.0 / 25.0 / 2026.2.0 |
| PyAV / opencv-python-headless | **17.1.0** / 4.11.0.86 |

The observed hardware was NVIDIA A800-SXM4-80GB with driver 580.95.05.
Torch reports CUDA 12.8. The separately installed compiler reports CUDA 13.0.88;
that is **not evidence of a suitable toolkit for building cu128 extensions**.
Other GPU, driver and toolkit combinations have not been validated here.

## Inference installation

Initialize conda using your own installation, then choose an unused environment
name and replace the two example paths:

```bash
conda create -n wallx_qwen35_2606 python=3.10.22 pip=24.3.1 -y
conda activate wallx_qwen35_2606
cd /path/to/wall-x
export RELEASE_WORK=/path/to/release-work
mkdir -p "$RELEASE_WORK/tmp"
export TMPDIR="$RELEASE_WORK/tmp"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR="$RELEASE_WORK/pip-cache"
export HF_HOME="$RELEASE_WORK/hf-cache"

# Keep JIT compilation caches on local disk, not a shared filesystem.
export WALLX_LOCAL_CACHE="$(mktemp -d /tmp/wallx-qwen35-XXXXXX)"
mkdir -p "$WALLX_LOCAL_CACHE/tmp"
export TORCH_EXTENSIONS_DIR="$WALLX_LOCAL_CACHE/torch-extensions"
export TRITON_CACHE_DIR="$WALLX_LOCAL_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$WALLX_LOCAL_CACHE/inductor"

# Install the matching GPU torch family FIRST.
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install setuptools==84.0.0 wheel==0.48.0 ninja==1.13.2 packaging==25.0

# This wheel targets CPython 3.10, Linux x86_64, torch 2.10 CUDA 12, CXX11 ABI.
python - <<'PY'
import platform, sys, torch
assert sys.version_info[:2] == (3, 10)
assert platform.system() == "Linux" and platform.machine() == "x86_64"
assert torch.__version__.startswith("2.10.") and torch.version.cuda.startswith("12.")
assert torch.compiled_with_cxx11_abi()
PY
python -m pip install --no-deps \
  "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.2.post1/causal_conv1d-1.6.2.post1+cu12torch2.10cxx11abiTRUE-cp310-cp310-linux_x86_64.whl#sha256=659bb399a79bfcab771e7af355df64bdc29458c308321d7711b4363c0ca89345"
python -m pip install --no-build-isolation \
  -r requirements.txt -r requirements-qwen35.txt

# Optional editable install, skipping WALL-X's upstream CUDA operator build.
WALLX_BUILD_CUDA=0 python -m pip install --no-build-isolation --no-deps -e .

# After package installation, use local scratch for runtime compilation too.
export TMPDIR="$WALLX_LOCAL_CACHE/tmp"
```

The torch command follows the [official PyTorch 2.10 wheel matrix](https://pytorch.org/get-started/previous-versions/#v2100).
The GPU add-on pins FLA, causal-conv1d, einops, PyAV and Hub. Base requirements
retain some ranges: this is a pinned core recipe, **not a full transitive lock**.
Record resolved versions after installation.

The [upstream causal-conv1d wheel](https://github.com/Dao-AILab/causal-conv1d/releases/tag/v1.6.2.post1)
is installed directly and checked against its published SHA-256. This avoids
local compilation. The PyPI source installer probes `nvcc` before its custom
wheel download step; a CUDA-enabled torch installation alone does not satisfy
that bootstrap. Do not skip the direct-wheel step on a driver-only machine.
For another Python, architecture, torch version or ABI, select a matching
upstream wheel or separately validate a compatible source-build toolchain.
Keep the wheel installation before the requirements command.

Allow sufficient space for several GiB of CUDA downloads and installed packages.
The recipe keeps downloads and package-installation temporary files under
`RELEASE_WORK`. Conda environment and package-cache locations also need free space.
JIT caches and runtime compiler scratch use a separate **local** directory:
the fresh validation encountered `OSError: [Errno 116] Stale file handle`
during Triton compilation with a cache on CPFS. Re-export the local cache
variables in every serving or training job. Reusing a validated local cache
avoids repeated compilation; the fresh test starts with an empty directory.

If pip appears stalled, retry with `-v --timeout 30 --retries 2` and inspect
download progress before changing package versions. On slow networks, download
the same wheels separately, verify their upstream SHA-256 digests, then install
the local files. A public PyPI mirror can also be selected for Python packages;
keep the explicit PyTorch cu128 index and the matching upstream causal-conv1d
wheel. Download transport does not justify reusing another environment's
`site-packages`.

`WALLX_BUILD_CUDA=0` skips only WALL-X's upstream extension, not causal-conv1d
or FLA/Triton. After validating a toolchain in a separate build environment,
the optional upstream build is:

```bash
WALLX_BUILD_CUDA=1 python -m pip install --no-build-isolation --no-deps -e .
```

The default is `1`; this optional CUDA build was not tested in the audit.
For source execution without editable installation, use
`export PYTHONPATH="$PWD"` instead.

Use `model.attn_implementation: sdpa` and
`hyperparams.optimizer.optimizer_type: adamw`. **FlashAttn and DMuon are not
required for this path.** FLA is a separate linear-attention dependency.

## Verify inference before adding training packages

From the checkout, with the new environment and local cache variables active:

```bash
python -m pip check
python - <<'PY'
import site, sys, torch
from causal_conv1d import causal_conv1d_fn
from wall_x.inference.qwen35.runtime import Runtime
from wall_x.inference.qwen35.policy import Policy
assert not site.ENABLE_USER_SITE
assert torch.cuda.is_available()
print("Python:", sys.executable)
print("Torch / CUDA:", torch.__version__, torch.version.cuda)
print("GPU:", torch.cuda.get_device_name())
PY
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python scripts/check_qwen35_2606.py \
  --checkpoint-path /path/to/complete-2606-checkpoint \
  --device cuda:0 --output "$RELEASE_WORK/candidate.npz"
```

For inference alone, `pip check` must pass. LeRobot is not required.
The numerical check loads local checkpoint assets, runs three seeded cases,
and checks finite actions and desktop serialization. Comparison against a
reference implementation is described in [README.md](README.md#offline-numerical-check).
Use the same device mapping, kernels, precision settings, and cache conditions
for both sides; retained golden files do not by themselves establish portability
across execution environments.

## Optional desktop training dependencies

After the inference installation, in the same new environment:

```bash
python -m pip install -r requirements-qwen35-training.txt
python -m pip install --only-binary=:all: --no-deps lerobot==0.4.4
```

The training file contains only data-reader dependencies. CPU CI can install it
alongside base requirements and CPU torch wheels **without**
`requirements-qwen35.txt`, FLA or causal-conv1d. Its direct dependencies cover
LeRobot's local reader: datasets, Hub, accelerate, NumPy, pandas, PyArrow,
Pillow, packaging, fsspec and PyAV; torch/torchvision are installed separately.
Base requirements provide the trainer/model dependencies, including W&B, which
the trainer imports even when remote logging is disabled.

LeRobot is deliberately installed separately because requirements files cannot
apply `--no-deps` to one package only. Install the training requirements normally
so their transitive dependencies are resolved.

[LeRobot 0.4.4 metadata](https://github.com/huggingface/lerobot/blob/v0.4.4/pyproject.toml)
requires Hub >=0.34.2,<0.36 and PyAV >=15,<16, while
[Transformers 5.2.0](https://github.com/huggingface/transformers/blob/v5.2.0/setup.py)
requires Hub >=1.3,<2. The observed stack uses Hub 1.33.0 and PyAV 17.1.0:
**these unmodified metadata are incompatible**. This recipe deliberately tests
a narrow local-dataset path, not general LeRobot compatibility. Do not use
`lerobot[wallx]`, which pins Transformers 4.49.0, or let an ordinary
`pip install lerobot` replace this stack.

Robot, simulator, teleoperation, LeRobot policy, conversion/export and viewer
dependencies are outside this recipe. draccus 0.10.0, jsonlines 4.0.0 and
deepdiff 8.6.2 were present in the reference but were not needed by the tested
reader. The tested reader also did not need diffusers, gymnasium, pynput,
pyserial, rerun-sdk, cmake, TorchCodec or Decord.

### Video decoding

The training bridge explicitly sets `video_backend="pyav"`. Preserve it.
[LeRobot's pinned decoder](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/datasets/video_utils.py)
uses `torchvision.io.VideoReader` on this path. TorchCodec and Decord were absent.
torchvision emits a video API deprecation warning; retain the tested version
pair rather than assuming later versions preserve this API.

The actual decoder was **PyAV 17.1.0**, reporting libavcodec 62.28.101 and
libavformat 62.12.101. Separate tools present in the reference were imageio
2.38.0, imageio-ffmpeg 0.6.0 (FFmpeg 7.0.2-static), and system FFmpeg
4.4.2-0ubuntu0.22.04.1. They do not identify PyAV's linked libraries and were
not prerequisites of the tested reader. [PyAV's versioned installation guide](https://github.com/PyAV-Org/PyAV/blob/v17.1.0/docs/overview/installation.rst)
describes its binary wheels linked against FFmpeg. Conversion/export tools
may have additional requirements.

## Verification and limitations

Run the following after the training dependency installation:

```bash
python - <<'PY'
import importlib.metadata as m
import torch, torchvision, av
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.video_utils import decode_video_frames
for name in ("torch", "torchvision", "transformers", "lerobot", "av",
             "datasets", "huggingface-hub"):
    print(name, m.version(name))
print("torch CUDA:", torch.version.cuda)
print("PyAV libraries:", av.library_versions)
PY
python -m pip check > "$RELEASE_WORK/pip-check.txt" 2>&1
```

`pip check` is expected to report LeRobot's deliberately omitted dependencies
and incompatible Hub/PyAV/setuptools bounds (setuptools 84.0.0 exceeds its <81
bound). A minimal reader environment can also report omitted support packages
such as draccus/jsonlines/deepdiff/imageio. Review additional failures rather
than ignoring every nonzero result.

Record versions without exporting credentials, private indexes or direct URLs:

```bash
python - <<'PY' > "$RELEASE_WORK/resolved-name-version-pins.txt"
from importlib.metadata import distributions
for line in sorted(
    d.metadata["Name"].lower().replace("_", "-") + "==" + d.version
    for d in distributions()
):
    print(line)
PY
```

Audit evidence is kept outside the repository in an external
`$RELEASE_WORK/environment/` directory:

- **Passed in the existing environment:** LeRobot imports, synthetic MP4
  encode/decode, and the first sample of each of two desktop datasets: three
  finite camera tensors, 26D state, and 32x26 actions with finite first 20 arm
  channels. Repeated with optional support/robot/simulator imports blocked.
  Evidence: `existing-smoke.log`, `existing-minimal-smoke-retry.log`.
- **Passed:** `WALLX_BUILD_CUDA=0 python setup.py --name` and requirement-pin
  checks. This tests the metadata path, not wheel installation or CUDA builds.
  Evidence: `setup-skip-metadata.log`, `requirements-pin-validation.txt`.
- **Fresh CPU attempt incomplete:** an isolated venv obtained its own
  torch 2.10.0+cpu and torchvision 0.25.0+cpu wheels, but supporting dependency
  installation was stopped after slow downloads. No fresh LeRobot import,
  dataset-read or full-environment success is claimed.
  Evidence: `fresh-cpu-install-pinned.log`, `fresh-cpu-status.json`.
- Exact inspected metadata and video-library versions are retained in
  `installed-metadata.json`, `existing-pip-check.txt` and `video-runtime.json`.

The earlier audit above did not perform fresh GPU provisioning, a CUDA
extension build, a full video scan or a training run. Subsequent fresh GPU
inference installation, checkpoint loading, and 2-step training-overlay
validation evidence are recorded in
[FRESH_INSTALL_VALIDATION.md](FRESH_INSTALL_VALIDATION.md).
The reference environment was not modified. Existing training/inference results are described in
[TRAINING.md](TRAINING.md) and [VALIDATION.md](VALIDATION.md), separately from
fresh-environment validation. Use [POSTTRAINING.md](POSTTRAINING.md) for launch
and checkpoint instructions.
