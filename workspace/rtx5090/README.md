# RTX 5090 Inference Deployment

This directory contains scripts and documentation for deploying the Wall-OSS-0.5 inference server on **NVIDIA RTX 5090**.

## Directory Structure

```
workspace/rtx5090/
|-- README.md          # This file
|-- DEPLOY.md          # Generic deployment guide (any RTX 5090 machine)
|-- install.sh         # Environment installation script
|-- run_server.sh      # Launch inference server
|-- env.example        # Path configuration template
`-- local/             # Machine-specific config (edit as needed; do not commit private paths)
    `-- env.sh         # Local machine paths
```

## Quick Start

**1. Configure paths**

```bash
mkdir -p workspace/rtx5090/local
cp workspace/rtx5090/env.example workspace/rtx5090/local/env.sh
# Edit local/env.sh and fill in CONDA_SH, CONDA_ENV, CHECKPOINT_PATH
```

**2. Install the environment** (run from the repository root)

```bash
bash workspace/rtx5090/install.sh
```

**3. Start the server**

```bash
bash workspace/rtx5090/run_server.sh
```

**4. Health check**

```bash
curl http://127.0.0.1:32195/healthz   # Expected: OK
```

## Documentation

| File | Purpose |
|------|---------|
| [DEPLOY.md](./DEPLOY.md) | Generic deployment workflow with placeholder paths, suitable for any RTX 5090 inference host |

## Environment Variables

The scripts load the following variables from `local/env.sh`:

| Variable | Description |
|----------|-------------|
| `CONDA_SH` | Path to the conda initialization script |
| `CONDA_ENV` | Conda environment name or full `--prefix` path |
| `CHECKPOINT_PATH` | Model checkpoint directory |
| `WALLX_HOST` | Loopback by default. Set a private interface address for trusted remote clients. |
| `PORT` | Server port (default `32195`) |
| `CUDA_ID` | GPU device index (default `0`) |

When starting the server, variables such as `ENABLE_FAST_PREPROCESS=false` and `ENABLE_CUDA_GRAPH=1` are also set. See [DEPLOY.md](./DEPLOY.md) for details.
