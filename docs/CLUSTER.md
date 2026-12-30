# GPU cluster setup

These examples use one Linux node per job. Run the commands in Bash from
the checkout root. Use a separate checkout and Python 3.10 environment for
each model. The [installation guide](../README.md#environment-setup) lists
the host prerequisites. Reserve GPUs through your scheduler before testing.

## Storage and processes

Keep recordings, prepared data, normalization statistics, weights and run
outputs on persistent storage. Use absolute paths visible to every worker.
Give each run a new output directory. Check that every video symlink resolves
inside the worker container. Put build files, multiprocessing sockets and JIT
caches on local storage. Run this block once per job on each node before
starting Python. Child workers inherit the same directory.

~~~bash
set -euo pipefail
umask 077
scratch_base="${WALLX_LOCAL_SCRATCH:-/tmp}"
df -h "$scratch_base"
job_tmp=$(mktemp -d "$scratch_base/wallx.XXXXXXXX")
export TMPDIR="$job_tmp/tmp" TRITON_CACHE_DIR="$job_tmp/triton"
export TORCH_EXTENSIONS_DIR="$job_tmp/extensions"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29501 NPROC_PER_NODE=2
python - <<'PY'
import os, socket, tempfile
with tempfile.TemporaryDirectory() as tmp, socket.socket(socket.AF_UNIX) as sock:
    sock.bind(os.path.join(tmp, "probe"))
with socket.socket() as sock:
    sock.bind((os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"])))
PY
~~~

Pick a short, writable, executable scratch path with room for CUDA builds and
wheel extraction. Use the scheduler's scratch volume if the container's
`/tmp` is small. Keep the directory until every worker exits, then let the
scheduler reclaim it. A stale file handle during Triton compilation or
`Operation not supported` while creating a socket can indicate a remote
filesystem. Check `/dev/shm` capacity and worker counts if data loaders fail.

Respect the scheduler's `CUDA_VISIBLE_DEVICES`. Set `NPROC_PER_NODE` to the
number of GPUs allocated to this job. Choose an available, permitted
`MASTER_PORT` per job. The probe only checks availability at startup.
Choose a separate port for the WebSocket service. These commands launch
their own workers. Configure the scheduler to invoke the launcher once.

## Network and builds

Use the installer once in the build environment, before launching workers.
Allow access to PyPI, its distribution files, the PyTorch cu128 index, GitHub
and GitHub release assets. If necessary, point `PIP_INDEX_URL` at a trusted
public PyPI mirror. The PyTorch step explicitly selects the cu128 index.
Check mirrored wheels against the SHA-256 published by the upstream index.
Keep TLS certificate verification enabled.

~~~bash
export CUDA_HOME=/path/to/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
"$CUDA_HOME/bin/nvcc" --version
# A800 example. Change both architecture settings for a different target.
export TORCH_CUDA_ARCH_LIST=8.0 FLASH_ATTN_CUDA_ARCHS=80
export MAX_JOBS=4 NVCC_THREADS=1
MODEL=oss05  # or oss10
bash scripts/install_gpu.sh "$MODEL"
python -m pip check
python -c 'import os, torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count()); assert torch.cuda.device_count() >= int(os.environ["NPROC_PER_NODE"])'
~~~

When the GPU workers have no internet access, prepare a complete wheel
directory on a connected build host with matching Python, Linux, GPU
architecture, CUDA, Torch and C++ ABI. Include the build tools, transitive
dependencies, a matching FlashAttention wheel and, for WALL-OSS-1.0, the wheel
from `python scripts/fetch_causal_wheel.py "$WHEELS"`. For Wall-OSS-0.5
also provide the DMuon wheel or source at the revision pinned in
`scripts/install_gpu.sh`. On the worker, use the same CUDA settings.

~~~bash
export WHEELS=/path/to/verified-wheels
export PIP_NO_INDEX=1 PIP_FIND_LINKS="$WHEELS"
# Only for oss05
export DMUON_PACKAGE=/path/to/pinned-dmuon
bash scripts/install_gpu.sh "$MODEL"
~~~

A missing `cusparse.h` during a manual DMuon build can occur when the
CUDA headers are split between the toolkit and the installed NVIDIA wheels.
Use the installer so it adds both include locations to `CPATH` after Torch
is installed. A successful `pip check` alone does not test native imports.
The installer also imports the model's extensions outside the checkout.

## Single-node fine-tuning

Activate the matching environment and repeat the scratch and port setup in
the training job. Set `CONFIG` to an edited copy of the model example.
Keep the original full checkpoints to resume training.

### Wall-OSS-0.5

Follow the [LeRobot example](../README.md#finetune-on-lerobot-datasets).
Compute statistics once for the configured data and pose layout. Recompute
them when either changes. Start training after the file is complete.

~~~bash
CONFIG=/path/to/my_dualarm.yml
python scripts/compute_norm_stats.py --train_config "$CONFIG"
export WALLX_VISION_ATTN_IMPLEMENTATION=flash_attention_2
torchrun --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  --nproc_per_node="$NPROC_PER_NODE" \
  -m wall_x.trainer.fsdp_trainer.train_fsdp --config "$CONFIG"
~~~

For serving, [export the completed checkpoint](../README.md#wall-oss-05-inference-export).

### WALL-OSS-1.0

Stage the [Hub layout](WALL_OSS_1_0.md#assets) on a shared mount. Use the same
`checkpoint_path` on every worker and keep run, dataset and cache directories
outside `model/`. The launcher accepts the Hub root via `--checkpoint-path`
to override the YAML. Keep that override on resume. A local-directory download
avoids symlinks to a per-user Hub cache. Budget for a full hash read per worker.

Choose the [teletwin_desktop](WALL_OSS_1_0.md#teletwin_desktop-fine-tuning) or
[quanta_x1_pro](WALL_OSS_1_0.md#quanta_x1_pro-fine-tuning) config and its matching calibration.
The wrapper calls torchrun internally. Preparation is optional and useful
for checking data access before reserving the full training allocation.

~~~bash
CONFIG=/path/to/train.yml
bash scripts/run_training_oss10.sh --config "$CONFIG" --prepare-only
bash scripts/run_training_oss10.sh --config "$CONFIG"
~~~

For a short check, append `--max-steps 1` to the last command and use a
separate run directory. Follow the [DCP export guide](WALL_OSS_1_0.md#export-and-verification)
after the step has a `_SUCCESS` marker.


## Multi-node WALL-OSS-1.0

Use the same code, training YAML, base model, dataset, cache and output paths
on every host. The cache and run directory must be writable shared storage.
Run the launcher once per host. The following example uses two hosts and four
visible GPUs per host. Set `NODE_RANK=1` on the second host. Replace the master
hostname with the reachable address of host zero and use an available port.

~~~bash
export NNODES=2 NODE_RANK=0 NPROC_PER_NODE=4
export MASTER_ADDR=train-0.example.org MASTER_PORT=29501
bash scripts/run_training_oss10.sh --config /shared/train.yml
~~~

Use a private network with routing for both Gloo and NCCL. The script starts
torchrun. Global rank zero prepares the shared cache once, broadcasts its
fingerprint and synchronizes all ranks before loading training data. To
pre-stage a large dataset run `--prepare-only` on host zero once ahead of time.
Use the same `--max-steps` and `--resume-from` arguments on all hosts. Each rank
writes its own RNG state and DCP shards. Only global rank zero writes metrics,
logs to W&B and publishes `_SUCCESS` after all shards finish.

For `micro_batch_size: 4` and `gradient_accumulation_steps: 1` the global batch
is 32. Start with four workers per GPU, checkpointing enabled and the
[batching recipe](WALL_OSS_1_0.md#batching-and-throughput). Validation draws a
fixed global grid of `eval_samples_per_rank × WORLD_SIZE` anchors, partitions
it between ranks and reduces loss totals and counts. Size the validation
split accordingly.

In a short single-GPU test with FSDP2 CPU offload, batch four with prefetch
processed 0.365 samples/s versus 0.154 for four single-sample microsteps.
Compare global `samples_per_sec` divided by world size after warm-up on your
own hosts. Compare `t_data` and `t_step` across configurations before adding
more workers. See the [measurement conditions](WALL_OSS_1_0.md#batching-and-throughput).

## Installation overrides

The validated stack uses Python 3.10, CUDA 12.8 and PyTorch 2.10.0+cu128.
The following Bash example makes the installer defaults explicit.

~~~bash
export TORCH_VERSION=2.10.0+cu128 TORCHVISION_VERSION=0.25.0+cu128
export TORCHAUDIO_VERSION=2.10.0+cu128
export TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
export CUDA_EXPECTED_VERSION=12.8
bash scripts/install_gpu.sh oss10
~~~

Wall-OSS-0.5 also installs torchaudio. Match all version pins to the wheel
index and toolkit. `WALLX_SKIP_ENV_CHECK=1` bypasses the Python, nvcc and
visible GPU preflight checks. It leaves dependency resolution, wheel integrity
checks and the final import tests enabled. Use `TORCH_CUDA_ARCH_LIST` when
building without visible GPUs. Only the matching Linux x86-64 CPython 3.10,
CUDA 12.8, Torch 2.10.0+cu128 C++11 ABI uses the verified causal-conv1d wheel.
Other environments resolve causal-conv1d through pip and may need a compiler.
Custom environments need their own compatibility and numerical checks.
Keep the same [sampling configuration](WALL_OSS_1_0.md#sampling-options) on all ranks.
