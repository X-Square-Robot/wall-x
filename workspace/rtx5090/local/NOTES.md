# RTX 5090 Inference Host Deployment Notes

This document records an actual installation and inference validation performed on **2026-08-23** on an **NVIDIA RTX 5090 / Ubuntu 24.04** inference host. For local paths, copy [`../env.example`](../env.example) to `local/env.sh` and fill in your machine-specific values (`env.sh` is not tracked in git).

For the generic deployment workflow, see [`../DEPLOY.md`](../DEPLOY.md).

## Environment Details

| Item | Value |
|------|-------|
| GPU | NVIDIA GeForce RTX 5090 (32GB) |
| Repository | `<path/to/wall-x>` |
| Branch | `feat/arrange-3-flowers` |
| Model checkpoint | `<path/to/checkpoint>` |
| Conda environment | `<path/to/conda/envs/wallx>` |
| Server port | `44660` |

## 1. Create the Conda Environment

> **Note**: On this host, the `miniforge3/envs/` directory layout prevented running `conda create -n wallx` directly.
> Use a `--prefix` path in `local/env.sh` instead.

```bash
conda create --prefix <path/to/conda/envs/wallx> python=3.10 -y
conda activate <path/to/conda/envs/wallx>
```

Or use the one-step script:

```bash
bash workspace/rtx5090/install.sh
```

## 2. Install Dependencies (Manual Steps)

**Always use `pip` inside the conda environment** to avoid being shadowed by `pyenv`:

```bash
PIP=<path/to/conda/envs/wallx>/bin/pip
REPO=<path/to/wall-x>

# 1. Base dependencies
$PIP install -r $REPO/requirements.txt

# 2. dmuon
$PIP install "dmuon @ git+https://github.com/X-Square-Robot/dmuon.git"

# 3. LeRobot 0.4.4 (do not use the c66cd401 commit referenced in the older README)
git clone https://github.com/huggingface/lerobot.git <path/to/lerobot>
cd <path/to/lerobot>
git checkout v0.4.4
$PIP install --no-deps -e .
cd -

# 4. CUDA 12.8 build toolchain (system default was CUDA 13.2, mismatching torch cu128)
conda install -p <path/to/conda/envs/wallx> \
  -y -c conda-forge cuda-nvcc=12.8 cuda-cudart-dev=12.8

export CUDA_HOME=<path/to/conda/envs/wallx>
export PATH=$CUDA_HOME/bin:$PATH
export CPATH=$CUDA_HOME/targets/x86_64-linux/include:$CPATH
export FLASH_ATTN_CUDA_ARCHS=120   # RTX 5090 = sm_120

# 5. flash-attn (required for inference; otherwise qwen2_5 models fail to load)
MAX_JOBS=4 $PIP install flash-attn==2.8.3 --no-build-isolation

# 6. wall-x package (builds CUDA operators)
cd $REPO
MAX_JOBS=8 $PIP install --no-build-isolation -e .
```

### Verify Installation

```bash
<path/to/conda/envs/wallx>/bin/python -c "
import torch, flash_attn, lerobot, wall_x
import wall_x.model.core.ops._cuda_ext_bin as cuda_ext
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
print('lerobot', lerobot.__version__)
print('cuda_ext', cuda_ext.__file__)
"
```

## 3. Deploy the Model Server

The model directory must contain at least:

- `model.safetensors`
- `config.json` / `config.yml`
- `preprocessor_config.json`
- `norm_stats.json`
- tokenizer files

Launch script:

```bash
bash workspace/rtx5090/run_server.sh
```

Key environment variables (already set inside `run_server.sh`):

| Variable | Recommended Value | Notes |
|----------|-------------------|-------|
| `HOST` | `0.0.0.0` | Activating conda overwrites `HOST` with the compiler triplet, so it must be set explicitly |
| `WALLX_VISION_ATTN_IMPLEMENTATION` | `flash_attention_2` | Requires `flash-attn` |
| `ENABLE_FAST_PREPROCESS` | `false` | **Must be `false`**, otherwise image token counts mismatch |
| `ENABLE_CUDA_GRAPH` | `true` | Verified working on RTX 5090; significantly lowers latency after warmup |
| `ENABLE_EXPERIMENTAL_INFERENCE_ENGINE` | `true` | Can be enabled together with CUDA Graph |

### Health Check

```bash
curl http://127.0.0.1:44660/healthz
# Expected output: OK
```

WebSocket endpoint: `ws://<inference-host-ip>:44660`

## 4. Inference Verification Results

| Check | Result |
|-------|--------|
| Model loading | Passed (~1 min cold start) |
| `/healthz` | `OK` |
| WebSocket inference (ex001 + 3 cameras) | Passed; ~1.5s first request, ~0.22s after warmup |
| Returned fields | `follow1_pos`, `follow2_pos`, `head_pos`, `lift`, `velocity_decomposed_odom` |

Example client payload (base64 image mode):

```python
{
  "state": {
    "follow1_pos": [7 floats],
    "follow2_pos": [7 floats],
  },
  "views": {
    "camera_front": "<base64 JPEG>",
    "camera_left": "<base64 JPEG>",
    "camera_right": "<base64 JPEG>",
  },
  "instruction": "arrange flower",
}
```

## 5. Host Troubleshooting Notes

### 1. `conda create -n wallx` fails

```
CondaValueError: Environment paths cannot be immediately nested...
```

**Resolution**: Use a `--prefix` path in `local/env.sh`.

### 2. `pip install` installs into `pyenv`

**Symptom**: Packages are installed under `~/.pyenv/versions/3.10.20` instead of the conda environment.

**Resolution**: Always invoke `$CONDA_ENV/bin/pip` or `$CONDA_ENV/bin/python -m pip`.

### 3. CUDA version mismatch when building `wall-x` / `flash-attn`

```
CUDA version (13.2) mismatches ... (12.8)
```

**Resolution**: Install `cuda-nvcc=12.8` from `conda-forge` and point `CUDA_HOME` to the conda environment.

### 4. `cuda_runtime.h: No such file` when building `flash-attn`

**Resolution**:

```bash
export CPATH=$CUDA_HOME/targets/x86_64-linux/include:$CPATH
```

### 5. Inference error: `Image features and image tokens do not match`

**Resolution**: Set `export ENABLE_FAST_PREPROCESS=false` and restart the server.

### 6. Server binds to the wrong host

**Symptom**: Logs report `Host: x86_64-conda-linux-gnu`.

**Resolution**: Run `export HOST=0.0.0.0` before launching.

## 6. Differences from Upstream Docs

| Upstream Doc | Host Practice |
|--------------|---------------|
| `conda create -n wallx` | `conda create --prefix .../conda_envs/wallx` |
| Unpinned LeRobot version | `git checkout v0.4.4` |
| `flash-attn` omitted | **Required**: `flash-attn==2.8.3` |
| CUDA toolchain omitted | Install `cuda-nvcc=12.8` via conda |
| Serving config omitted | Use `workspace/rtx5090/run_server.sh` |

## 7. Run in Background (Optional)

```bash
nohup bash workspace/rtx5090/run_server.sh > /tmp/wallx_serve_5090.log 2>&1 &
tail -f /tmp/wallx_serve_5090.log
```

Stop the server:

```bash
pkill -f 'launch_serving.*44660'
```
