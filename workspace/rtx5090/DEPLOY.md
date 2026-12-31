# Wall-X Model Deployment Guide for RTX 5090

> **Wall-OSS-0.5 only.** The wrappers below set 0.5-specific CUDA Graph,
> experimental engine and training configuration options. For WALL-OSS-1.0
> use a separate `oss10` environment and the [dual-head guide](../../docs/WALL_OSS_1_0.md).
> Pass the Hub root to `scripts/run_serving.sh` without these options. This
> guide does not establish WALL-OSS-1.0 compatibility on an RTX 5090.

Use this guide for Wall-OSS-0.5 on RTX 5090 (Blackwell, SM120). Verify the build on your target machine.

Related files are in `workspace/rtx5090/`:

| File | Description |
|------|------|
| [README.md](./README.md) | Directory overview and quick start |
| [install.sh](./install.sh) | One-command installation script |
| [run_server.sh](./run_server.sh) | One-command service startup |
| [env.example](./env.example) | Path configuration template -> copy to `local/env.sh` |

## 1. Requirements

| Item | Requirement |
|------|------|
| GPU | NVIDIA RTX 5090 (Compute Capability 12.0) |
| Operating system | Ubuntu 22.04 / 24.04 (recommended) |
| Python | 3.10 |
| Driver | NVIDIA driver supporting CUDA 12.8 and the target GPU |
| Repository | [X-Square-Robot/wall-x](https://github.com/X-Square-Robot/wall-x) |

Prepare the following before deployment:

- Wall-X code (a local clone or fork)
- Checkpoint directory for fine-tuning/inference
- Sufficient disk space (approximately 15-20GB for the environment; approximately **17GB each** for full Wall-OSS-style checkpoints, mostly occupied by `model.safetensors`)

## 2. Path and Environment Variable Conventions

Create `workspace/rtx5090/local/`. Store machine-specific paths in `workspace/rtx5090/local/env.sh` (copied from `env.example`):

```bash
export CONDA_SH=/path/to/miniforge3/etc/profile.d/conda.sh
export CONDA_ENV=wallx                              # Or /path/to/conda/envs/wallx
export CHECKPOINT_PATH=/path/to/checkpoint          # Contains model.safetensors
export PORT=32195
export CUDA_ID=0
```

The manual steps below also use:

```bash
export REPO_ROOT=/path/to/wall-x   # Wall-X repository root
```

After environment activation, `$CONDA_PREFIX` automatically points to the current conda environment. The pip/python commands below use this variable.

## 3. Create a Conda Environment

```bash
conda create -n wallx python=3.10 pip=24.3.1 -y
conda activate wallx
```

> **Alternative**: If `conda create -n wallx` reports `Environment paths cannot be immediately nested...`,
> the local conda directory structure is abnormal. Create the environment at a separate path instead:
> `conda create --prefix /path/to/conda/envs/wallx python=3.10 pip=24.3.1 -y`,
> Then activate it with `conda activate /path/to/conda/envs/wallx`.

**Always use pip/python from the conda environment** to prevent tools such as pyenv from taking precedence:

```bash
export PIP="${CONDA_PREFIX}/bin/pip"
export PY="${CONDA_PREFIX}/bin/python"
which pip    # Should point to ${CONDA_PREFIX}/bin/pip
which python # Should point to ${CONDA_PREFIX}/bin/python
```

### One-Command Installation (Recommended)

After configuring `local/env.sh`, run from the repository root:

```bash
bash workspace/rtx5090/install.sh
```

## 4. Install Dependencies

Skip this step after the one-command installation. With an active Python
3.10 environment and CUDA 12.8 toolkit, run from the repository root:

~~~bash
TORCH_CUDA_ARCH_LIST=12.0 FLASH_ATTN_CUDA_ARCHS=120 bash scripts/install_gpu.sh oss05
~~~

See the [shared prerequisites](../../README.md#environment-setup).
The A800 release checks do not cover this GPU.

### Verify the Installation

```bash
${PY} -c "
import torch, flash_attn, lerobot, wall_x
import wall_x.model.core.ops._cuda_ext_bin as cuda_ext
print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())
print('lerobot:', lerobot.__version__)
print('flash_attn: ok')
print('cuda_ext:', cuda_ext.__file__)
"
```

Expected output: `torch` version `2.10.0+cu128`, `cuda: True`, and no import errors.

## 5. Prepare the Checkpoint

The inference checkpoint directory should contain at least:

| File | Description |
|------|------|
| `model.safetensors` | Model weights |
| `config.json` | Model architecture configuration |
| `config.yml` | Training configuration (serving reads DOF, camera mappings, etc.) |
| `preprocessor_config.json` | Image preprocessor configuration |
| `norm_stats.json` | Normalization statistics (or specify via `--model-config.norm-key`) |
| `tokenizer.json`, etc. | Tokenizer files |

Set `CHECKPOINT_PATH` in `local/env.sh` to the checkpoint path.

## 6. Start the Model Service

### 6.1 Recommended Environment Variables (RTX 5090)

| Variable | Recommended value | Description |
|------|--------|------|
| `WALLX_HOST` | `127.0.0.1` | Set a private interface address only for trusted remote clients. |
| `WALLX_VISION_ATTN_IMPLEMENTATION` | `flash_attention_2` | Requires flash-attn |
| `ENABLE_FAST_PREPROCESS` | `false` | Recommended to keep disabled; enabling it may cause image token count mismatches |
| `ENABLE_CUDA_GRAPH` | `true` (`--enable-cuda-graph`) | CUDA Graph acceleration, verified on the 5090; the first inference is slower, with substantially lower latency after warmup |
| `ENABLE_EXPERIMENTAL_INFERENCE_ENGINE` | `true` (`--enable-experimental-engine`) | Experimental inference engine, verified to work alongside CUDA Graph on the 5090 |

### 6.2 Launch Commands

**Option A: One-command script** (requires `local/env.sh` to be configured)

```bash
bash workspace/rtx5090/run_server.sh
```

**Option B: Manual launch**

```bash
conda activate wallx

export CUDA_HOME="${CONDA_PREFIX}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTHON_BIN="${CONDA_PREFIX}/bin/python"
export WALLX_HOST="127.0.0.1"
export ENABLE_FAST_PREPROCESS=false
export WALLX_VISION_ATTN_IMPLEMENTATION=flash_attention_2
export ENABLE_CUDA_GRAPH=1
export ENABLE_EXPERIMENTAL_ENGINE=1

cd "${REPO_ROOT}"
bash scripts/run_serving.sh \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --train-config-path "${CHECKPOINT_PATH}/config.yml" \
  --port "${PORT}" \
  --cuda-id "${CUDA_ID}" \
  --robot-type quanta_x1_pro \
  --serialize-actions \
  --enable-cuda-graph \
  --enable-experimental-engine \
  -- \
  --model-config.norm-key ex_normal
```

Parameter descriptions:

- `--robot-type`: select according to the robot platform (`quanta_x1_pro` / `teletwin_desktop` / `turtle`)
- `--serialize-actions`: return serialized actions that the robot can execute directly; use `--no-serialize-actions` for debugging if needed
- `--model-config.norm-key`: corresponds to the key in the checkpoint's `norm_stats.json`

### 6.3 Health Check

Model cold startup takes approximately 1-2 minutes. Once the logs show `Server started on 127.0.0.1:<PORT>`:

```bash
curl http://127.0.0.1:${PORT}/healthz
# Expected output: OK
```

The default WebSocket endpoint is `ws://127.0.0.1:<PORT>`. Use an authenticated tunnel for remote access.

### 6.4 Run in the Background

```bash
nohup bash workspace/rtx5090/run_server.sh > /tmp/wallx_serve.log 2>&1 &
tail -f /tmp/wallx_serve.log
```

Stop the service:

```bash
pkill -f "launch_serving.*${PORT}"
```

## 7. Inference Validation

### 7.1 Client Payload Format (quanta_x1_pro + Base64 Images)

```python
{
    "state": {
        "follow1_pos": [7 floats],  # Left arm pose + gripper
        "follow2_pos": [7 floats],  # Right arm pose + gripper
    },
    "views": {
        "camera_front": "<base64 JPEG>",
        "camera_left": "<base64 JPEG>",
        "camera_right": "<base64 JPEG>",
    },
    "instruction": "Task description text",
}
```

After connection, the server first sends metadata (msgpack). The client then sends the observation shown above, and the server returns serialized actions.

### 7.2 Expected Response (`--serialize-actions` + quanta_x1_pro)

Common fields: `follow1_pos`, `follow2_pos`, `head_pos`, `lift`, `velocity_decomposed_odom`.

## 8. Troubleshooting

### Q1: CUDA Version Mismatch

**Symptom**: Compiling wall-x or flash-attn reports `CUDA version (13.x) mismatches ... (12.8)`.

**Resolution**: Install `cuda-nvcc=12.8` in the conda environment and set `CUDA_HOME` to that environment. Do not use the system `/usr/local/cuda` (usually 13.x).

### Q2: flash-attn Compilation Fails Due to Missing Headers

**Symptom**: `fatal error: cuda_runtime.h: No such file or directory`.

**Resolution**:

```bash
export CPATH="${CUDA_HOME}/targets/x86_64-linux/include:${CPATH:-}"
```

### Q3: Image Token Mismatch During Inference

**Symptom**:

```
ValueError: Image features and image tokens do not match: tokens: 730, features 768
```

**Resolution**: Set `ENABLE_FAST_PREPROCESS=false` and restart the service.

### Q4: Service Binds to the Wrong Host

**Symptom**: Logs show `Host: x86_64-conda-linux-gnu`, and external clients cannot connect.

**Resolution**: Set `WALLX_HOST` in `local/env.sh` to the intended interface address before startup.

### Q5: `ModuleNotFoundError: No module named 'flash_attn'`

**Resolution**: Install flash-attn as described in section 4. Do not work around this with `WALLX_VISION_ATTN_IMPLEMENTATION=sdpa`; the sdpa path has compatibility issues with the current transformers version.

### Q6: pip Installs into the Wrong Environment

**Symptom**: Packages are installed into pyenv or system Python, and imports fail in the conda environment.

**Resolution**: Always use `${CONDA_PREFIX}/bin/pip` or `${CONDA_PREFIX}/bin/python -m pip` (run `conda activate wallx` first).

## 9. Minimal Checklist

After deployment, verify the following in order:

- [ ] `nvidia-smi` detects the RTX 5090
- [ ] `torch` / `flash_attn` / `wall_x` / `lerobot` all import in the conda environment
- [ ] The checkpoint directory contains all required files, and `model.safetensors` has the expected size (approximately 17GB for full Wall-OSS weights, depending on model size)
- [ ] Service startup logs contain no ERROR, and `/healthz` returns `OK`
- [ ] Sending a test observation over WebSocket returns an action response
- [ ] The real-robot/simulation client can connect to `ws://<IP>:<PORT>`
