# Qwen3.5-2606 environment

Use a new Linux x86_64 environment for the desktop 2606 SDPA/AdamW path.
The versions below were inspected in an existing development environment on
2026-12-08; that environment was not modified.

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
mkdir -p "$RELEASE_WORK"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR="$RELEASE_WORK/pip-cache"
export HF_HOME="$RELEASE_WORK/hf-cache"
export TORCH_EXTENSIONS_DIR="$RELEASE_WORK/torch-extensions"
export TRITON_CACHE_DIR="$RELEASE_WORK/triton-cache"

# Install the matching GPU torch family FIRST.
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install setuptools==84.0.0 wheel==0.48.0 ninja==1.13.2 packaging==25.0
python -m pip install --no-build-isolation \
  -r requirements.txt -r requirements-qwen35.txt

# Optional editable install, skipping WALL-X's upstream CUDA operator build.
WALLX_BUILD_CUDA=0 python -m pip install --no-build-isolation --no-deps -e .
```

The torch command follows the [official PyTorch 2.10 wheel matrix](https://pytorch.org/get-started/previous-versions/#v2100).
The GPU add-on pins FLA, causal-conv1d, einops, PyAV and Hub. Base requirements
retain some ranges: this is a pinned core recipe, **not a full transitive lock**.
Record resolved versions after installation.

The [causal-conv1d 1.6.2.post1 build script](https://github.com/Dao-AILab/causal-conv1d/blob/v1.6.2.post1/setup.py)
imports torch. Install torch and the build helpers first; use
`--no-build-isolation`. Its installer may obtain an upstream wheel or attempt
local compilation. If no matching wheel is available, provision and separately
validate a toolkit/compiler suitable for the installed torch. An already
installed binary does not establish that a fresh local build will succeed.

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

No full fresh GPU provisioning, CUDA extension build, full video scan or
training run was performed in this audit. The reference environment was not
modified. Existing training/inference results are described in
[TRAINING.md](TRAINING.md) and [VALIDATION.md](VALIDATION.md), separately from
fresh-environment validation. Use [POSTTRAINING.md](POSTTRAINING.md) for launch
and checkpoint instructions.
