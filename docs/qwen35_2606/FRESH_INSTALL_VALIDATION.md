# Fresh installation validation (inference and training overlay)

Validation date: 2026-12-08. Source baseline: `abdd2ea`, with the installation
documentation, WebSockets lower bound, and model API docstring corrections
described below. This validates the Qwen3.5-2606 single-head standard-vision
takeover `0_20000` checkpoint, not the dual-head 55K or 180K models.

## Scope and isolation

A new conda prefix was created with Python 3.10.22 and pip 24.3.1.
Packages and download caches were separate from the development environment.
Python user-site loading was disabled, and inherited Python/library path
overrides were removed. Core imports were checked to resolve under the new
prefix. No existing environment's site-packages were copied or linked.

Hardware: NVIDIA A800-SXM4-80GB, driver 580.95.05. The tested inference path uses
torch 2.10.0+cu128, torchvision 0.25.0+cu128, Transformers 5.2.0,
FLA/fla-core 0.5.2, causal-conv1d 1.6.2.post1, and Triton 3.6.0.
See [ENVIRONMENT.md](ENVIRONMENT.md) for the complete core installation recipe.

Large official downloads stalled on the test network. Public wheels were
downloaded separately with resumable/parallel byte-range transport; ordinary
Python dependencies also used a public PyPI mirror. A temporary download
adapter changed transfer transport only, not pip's dependency resolver or
installed package code. All 123 retained wheel artifacts were checked against
official PyPI, PyTorch, or upstream release SHA-256 digests.
This was not an uninterrupted copy-and-paste download on a fast network.

## Results

| Check | Result |
| --- | --- |
| Fresh dependency installation | Passed |
| Editable installation with `WALLX_BUILD_CUDA=0` | Passed |
| `pip check` for inference environment | Passed, no broken requirements |
| Core imports from new prefix; user-site disabled | Passed |
| CUDA causal-conv1d against PyTorch convolution | Passed at FP32 rtol/atol 1e-5 |
| Runtime and serving policy imports | Passed |
| Complete checkpoint load with Hub offline and fresh HF cache | Passed |
| Three seeded offline inference cases | Passed; finite 1x32x26 actions |
| Desktop action restoration and serialization | Passed; two 33x7 trajectories per case |
| Original reference model vs port, same new environment/device/cache | Passed; all 30 arrays identical, max absolute error 0 |
| Old environment vs new environment, current code and same runtime conditions | First-case control passed; all 10 arrays identical |

LeRobot, the optional flash-attn package, and WALL-X's custom CUDA extension
were not required for these inference checks. FLA/Triton and causal-conv1d
GPU kernels were active. Installed packages occupied approximately 9.4 GiB;
the observed local runtime cache was approximately 57 MiB. Allow additional
space for downloads, temporary files, checkpoint assets, and future JIT variants.

The retained historical golden did not pass the strict absolute tolerance
of 1e-5 in the initial fresh run: the largest raw-action difference was about
0.013124 and the largest serialized-array difference about 0.013497.
All preprocessing arrays matched. A same-condition rerun of the original
reference implementation matched the port exactly, and a one-case rerun in
the old environment also matched the new output exactly.
Repeating the full three-case test with the historical logical device setting
(cuda:3 without a visibility remap) produced the same current output, so that
device-number difference did not explain the discrepancy. The historical-golden
difference remains unresolved. Its tolerance was not relaxed and the old golden
was not overwritten.

## Installation corrections

- The top-level README now routes this model family to its specific recipe.
- Install the matching upstream causal-conv1d wheel before requirements.
  Its PyPI source bootstrap probes nvcc even when a matching public wheel exists.
  The documented wheel has an explicit SHA-256 and platform/torch/ABI checks.
- WebSockets must be at least 13 because the serving import uses
  `websockets.asyncio`. The previously allowed version 12 is insufficient.
- Keep Triton and extension JIT caches and runtime compilation scratch on local
  disk. The CPFS-cache run emitted `OSError: [Errno 116] Stale file handle`;
  the empty local-cache rerun completed without that error.
- Document missing model parameters for Transformers' API-doc generator, avoiding
  misleading import-time `[ERROR]` messages. This does not change model computation.

## Evidence and boundaries

Raw evidence is retained outside the source tree under the validation workspace:
`installed-versions.json`, `resolved-name-version-pins.txt`,
`verified-wheel-digests.json`, `logs/08-pip-check.log`,
`logs/09-environment-check.log`, `logs/11-model-parity-local-cache.log`,
`fresh-gpu.npz`, `old-env-control.npz`,
`fresh-reference-control.npz`, and
`same-environment-reference-parity.json`, and
`device-mapping-comparison.json`.
Release contract checks also passed: 11 tests passed and one optional built-package
check skipped; all six documented Bash blocks passed syntax checks and
`git diff --check` passed.
The historical-golden failure log is retained alongside the successful
same-environment comparison.

## Fresh training overlay validation

In the same isolated environment (Python 3.10.22, `PYTHONNOUSERSITE=1`, no
inherited `PYTHONPATH`/`LD_LIBRARY_PATH`), the optional desktop training overlay
from [ENVIRONMENT.md](ENVIRONMENT.md#optional-desktop-training-dependencies) was
installed and tested on NVIDIA A800-SXM4-80GB:

| Check | Result |
| --- | --- |
| `pip install -r requirements-qwen35-training.txt` | Passed (all pinned reader packages satisfied) |
| `pip install --only-binary=:all: --no-deps lerobot==0.4.4` | Passed (`lerobot-0.4.4-py3-none-any.whl`) |
| LeRobot + PyAV 17.1.0 + `wall_x.trainer.fsdp_trainer.train_fsdp` imports | Passed |
| `pip check` audit after LeRobot overlay | Only the documented LeRobot omissions (12 optional extras) and 3 version bounds (`av<16`, `huggingface-hub<0.36`, `setuptools<81`) |
| Public config generator `scripts/prepare_qwen35_2606_config.py` + launcher `--dry-run` | Passed |
| 2-step single-GPU FSDP2 training via `scripts/run_qwen35_training.sh` (4 episodes, PyAV decoding, `HF_HUB_OFFLINE=1`, `WANDB_MODE=disabled`, local JIT cache) | Passed; finite losses (`0.018893`, `0.028351`), finite grad norms (`1.347`, `1.916`), saved full FSDP2 checkpoint `0_1` |
| Offline reload of saved `0_1` checkpoint via `scripts/check_qwen35_2606.py` | Passed; 3 seeded cases, 30 arrays, all finite |

Training-overlay evidence is retained outside the source tree under
`fresh-gpu-training-20261208/` (`logs/01-install-training-reqs.log` through
`logs/07-reload-saved-ckpt.log` and `resolved-training-pins.txt`).

## Scope limits

This validates source/editable installation, offline model inference, and a
2-step single-GPU FSDP2 training + save + reload cycle on the listed hardware.
It does not validate a newly built wheel end to end on this GPU, other
platforms, the optional WALL-X CUDA build, multi-node throughput, convergence,
robot actuation, or task success. Public checkpoint download availability and
redistribution rights are separate release requirements. The test used a complete
local checkpoint bundle and made no robot connections.
