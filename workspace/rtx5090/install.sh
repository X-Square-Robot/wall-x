#!/bin/bash
# Install Wall-X conda env on RTX 5090.
# Usage (from repo root): bash workspace/rtx5090/install.sh
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ -f "${SCRIPT_DIR}/local/env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${SCRIPT_DIR}/local/env.sh"
elif [[ -f "${SCRIPT_DIR}/env.example" ]]; then
  # shellcheck source=/dev/null
  source "${SCRIPT_DIR}/env.example"
else
  echo "Missing ${SCRIPT_DIR}/local/env.sh (copy from env.example)" >&2
  exit 1
fi

: "${CONDA_SH:?Set CONDA_SH in local/env.sh}"
: "${CONDA_ENV:?Set CONDA_ENV in local/env.sh}"

# shellcheck source=/dev/null
source "${CONDA_SH}"

if [[ "${CONDA_ENV}" == */* ]]; then
  PY="${CONDA_ENV}/bin/python"
else
  PY="$(conda run -n "${CONDA_ENV}" which python 2>/dev/null || true)"
fi

if [[ ! -x "${PY}" ]]; then
  echo "[1/3] Creating conda env: ${CONDA_ENV}"
  if [[ "${CONDA_ENV}" == */* ]]; then
    conda create --prefix "${CONDA_ENV}" python=3.10 pip=24.3.1 -y
  else
    conda create -n "${CONDA_ENV}" python=3.10 pip=24.3.1 -y
  fi
else
  echo "[1/3] Using existing env: ${CONDA_ENV}"
fi

conda activate "$CONDA_ENV"
echo "[2/3] Installing CUDA 12.8 compiler and headers"
conda install -p "$CONDA_PREFIX" -y -c conda-forge cuda-nvcc=12.8 cuda-cudart-dev=12.8
export CUDA_HOME="$CONDA_PREFIX"
echo "[3/3] Installing Wall-OSS-0.5 for SM120"
TORCH_CUDA_ARCH_LIST=12.0 FLASH_ATTN_CUDA_ARCHS=120 bash "$REPO_ROOT/scripts/install_gpu.sh" oss05
