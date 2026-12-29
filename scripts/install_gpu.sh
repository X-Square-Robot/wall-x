#!/usr/bin/env bash
# Run from a clean Python 3.10 environment, once per model.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  oss05) requirements=requirements-oss05-training.txt; export WALLX_BUILD_CUDA=1 ;;
  oss10|mot2612) requirements=requirements-mot2612-training.txt; export WALLX_BUILD_CUDA=0 ;;
  *) echo "Usage: bash scripts/install_gpu.sh {oss05|oss10|mot2612}" >&2; exit 2 ;;
esac

TORCH_VERSION="${TORCH_VERSION:-2.10.0+cu128}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.25.0+cu128}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.10.0+cu128}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
CUDA_EXPECTED_VERSION="${CUDA_EXPECTED_VERSION:-12.8}"
skip="${WALLX_SKIP_ENV_CHECK:-0}"
if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null; then
  export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
fi
if [[ -n "${CUDA_HOME:-}" ]]; then export PATH="$CUDA_HOME/bin:$PATH"; fi
if [[ "$skip" != 1 ]]; then
  if ! nvcc --version | grep -Fq "release $CUDA_EXPECTED_VERSION,"; then
    echo "Expected CUDA $CUDA_EXPECTED_VERSION nvcc. Set CUDA_HOME or CUDA_EXPECTED_VERSION." >&2
    exit 1
  fi
  python -c 'import sys; sys.version_info[:2] == (3, 10) or sys.exit("Use Python 3.10 or set WALLX_SKIP_ENV_CHECK=1 for an untested environment.")'
fi

python -m pip install "setuptools==80.9.0" wheel "packaging>=24,<26" ninja psutil
torch_packages=("torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION")
if [[ "$1" == oss05 ]]; then torch_packages+=("torchaudio==$TORCHAUDIO_VERSION"); fi
python -m pip install --index-url "$TORCH_INDEX_URL" "${torch_packages[@]}"

# Preserve overrides through pip's second resolver pass and nested -r files.
tmp_wheels=$(mktemp -d)
trap 'rm -rf -- "$tmp_wheels"' EXIT
if [[ "$TORCH_VERSION" != 2.10.0+cu128 || "$TORCHVISION_VERSION" != 0.25.0+cu128 || "$TORCHAUDIO_VERSION" != 2.10.0+cu128 ]]; then
  if [[ "$1" == oss05 ]]; then base=requirements.txt; else base=requirements-mot2612.txt; fi
  grep -Ev '^(torch|torchvision|torchaudio)==' "$base" > "$tmp_wheels/$base"
  printf '%s\n' "${torch_packages[@]}" >> "$tmp_wheels/$base"
  cp "$requirements" "$tmp_wheels/"
  requirements="$tmp_wheels/$requirements"
fi

# Conda toolkits put headers under targets/. CUDA library wheels ship their
# headers separately. Include both for extensions that use ATen CUDA headers.
site_dir=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
for path in "${CUDA_HOME:-/usr/local/cuda}/targets/$(uname -m)-linux/include" "$site_dir"/nvidia/*/include; do
  if [[ -d "$path" ]]; then export CPATH="$path${CPATH:+:$CPATH}"; fi
done
if [[ -z "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
  TORCH_CUDA_ARCH_LIST=$(python -c 'import torch; print(";".join(sorted({"%d.%d" % torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})))')
  [[ "$skip" == 1 || -n "$TORCH_CUDA_ARCH_LIST" ]] || { echo "No visible GPU. Set TORCH_CUDA_ARCH_LIST for the deployment GPU." >&2; exit 1; }
  export TORCH_CUDA_ARCH_LIST
fi
export FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-${TORCH_CUDA_ARCH_LIST//./}}"
# The upstream causal-conv1d release names the ABI in its download URL,
# but its wheel metadata uses the plain version. Verify before renaming.
if [[ "$1" != oss05 && -z "${PIP_NO_INDEX:-}" && "${WALLX_CAUSAL_SOURCE:-0}" != 1 ]] &&
   python scripts/fetch_causal_wheel.py --compatible &&
   ! python -c 'import causal_conv1d' 2>/dev/null; then
  python scripts/fetch_causal_wheel.py "$tmp_wheels"
  python -m pip install --no-build-isolation "$tmp_wheels/"*.whl
fi
python -m pip install --no-build-isolation -r "$requirements"
if [[ "$1" == oss05 ]]; then
  python -m pip install --no-build-isolation "flash-attn==2.8.3" \
    "${DMUON_PACKAGE:-dmuon @ git+https://github.com/X-Square-Robot/dmuon.git@03b665c6356d060ec064c6f0a0f5ae8956e3cbfa}"
  # Source launchers prepend the checkout to PYTHONPATH. Put the extension
  # there too so they cannot silently import the Python fallback.
  python -m pip install --no-build-isolation -e .
else
  python -m pip install --no-build-isolation .
fi
python -m pip check
# Do not accidentally import the source tree in place of the installed wheel.
(cd / && python -I - "$1" <<'PY'
import sys
import torch
import flash_attn

if sys.argv[1] == "oss05":
    from dmuon import _fast_clip_cuda, _layout_copy_cuda
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from wall_x.model.core.ops._cuda_ext import load

    print("Wall-X CUDA extension", load().__file__)
else:
    from wall_x.inference.dual_head.engine import configure_runtime
    from wall_x.inference.mot2612.engine import MoT2612Engine

    configure_runtime()
    import causal_conv1d
    import fla

print(sys.argv[1], "installed with torch", torch.__version__)
PY
)
