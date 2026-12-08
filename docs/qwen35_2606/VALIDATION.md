# Validation record

Validated on 2026-12-08. The initial port covered inference; the subsequent desktop training bridge is documented in TRAINING.md.

## Revisions and checkpoint

- Official main base: ce2a1ae31d9ee1028b97ca40e3f66034cf8c0e5f.
- Source model implementation: 0d5d6da122b55b44a9dbca73de7da37308210001.
- Checkpoint: bus2606_ckpts/takeover_finetune/0_20000.
- Full saved embedding: 256277 rows. No vocabulary truncation or checkpoint rewriting.
- Model parameters loaded: 2,581,054,088.
- Desktop normalization key used for these checks: ex_normal.

## Environment and execution path

Linux, NVIDIA A800 80GB, Python 3.10, PyTorch 2.10.0+cu128,
Transformers 5.2.0, NumPy 1.26.4, SciPy 1.15.3,
flash-linear-attention 0.5.2, causal-conv1d 1.6.2.post1.
FlashAttention 2.8.3 was present in the environment, but this check selected SDPA.
The Flow sampler retains its source prefix KV-cache path. GatedDeltaNet uses
FLA; the isolated operator proxies use PyTorch fallbacks. TF32 was disabled for
the offline parity checks. A fresh environment installation was not tested.

## Numerical parity

Three seeded synthetic observations used three cameras, nonzero arm poses,
state-string preprocessing, 32 prediction steps, and identical initial Flow
noise in the reference and ported models. All 30 recorded arrays passed an
absolute tolerance of 1e-5, with maximum absolute difference **0.0**:

- Token IDs, image patches, image grids, proprioception, state/action masks,
  and expert routing masks.
- Raw 1x32x26 action chunks.
- Both arms' restored and serialized trajectories.

The reference model code comes from the detached source revision. Both runs
share the explicit checkpoint compatibility loader and preprocessing adapter.
Thus this verifies the model implementation port and its deterministic data
path; it is not an independent audit of the private original serving pipeline,
a dataset open-loop benchmark, or evidence of physical task success.

Reproduce using scripts/check_qwen35_2606.py as described in README.md.
On the development machine, reference.npz, final.npz, final.json and logs are
under work/qwen35-2606-port next to the user workspace.

## Serving integration

The unmodified scripts/run_serving.sh selected the new policy through
--checkpoint-path. The test bound only 127.0.0.1:43801 and used GPU 3.

- HTTP /healthz returned 200.
- WebSocket metadata identified qwen3_5_2606, 26 action dimensions, horizon 32.
- Two consecutive base64-image requests completed on one connection.
- Both follow1_pos and follow2_pos had shape 33x7 and finite values.
- The first serialized point matched the supplied current pose.
- The shared launcher's default fast-preprocessing flag did not override the
  Qwen3.5 PIL preprocessing contract.
- The test service was stopped afterward. No robot controller was connected.

Observed server times were about 4.37 seconds for the first request and
0.825 seconds for the second. These are smoke-test observations on a shared GPU,
not a controlled performance benchmark.

## Automated checks

The repository test suite passed: **12 passed, 1 skipped**. The skipped test
requires the upstream compiled CUDA RMSNorm backend, which was unavailable.
Coverage includes strict weight-loading errors, state-string masking,
Qwen2.5 dispatch preservation, RGB wire decoding, RTC rejection, fixed PIL
preprocessing, and current-pose inclusion in serialized trajectories.

Ruff's F checks, Python compilation, shell syntax, and Git whitespace checks
are also part of the final verification.

## Boundaries

LIBERO evaluation, dual-head/TR072 models,
RTC, AR decoding, DINO/refiner deployment, CUDA graphs, and new custom CUDA
operators are not provided by this port. Do not reuse a LIBERO fine-tuning
configuration to serve the original desktop checkpoint.

## Release preparation, 2026-12-08

The public training template and launch/configuration tools do not reference
personal checkpoint/dataset directories or a private W&B service. The personal
training recipes and external DLC wrappers were retained without content
changes and are excluded from the code package.

A separate Python environment without PyTorch built both the source
distribution and pure-Python wheel with WALLX_BUILD_CUDA=0. All 12 release-tool
tests passed, including distribution inventory, DLC node/rank mapping,
argument quoting, opt-in W&B, overwrite refusal and checksum corruption checks.
The wheel was installed in that environment and its configuration generator,
launcher dry-run and bundle manifest tool worked outside the source checkout.

These packaging checks do not establish fresh GPU dependency provisioning.
The final existing-environment test suite passed: 40 passed, 1 skipped. The
skip requires the unavailable upstream CUDA RMSNorm extension. This includes
two rank-zero logging checks; worker ranks no longer race to open the same log.
The environment audit is separate evidence. ENVIRONMENT.md documents the intentional LeRobot
dependency-metadata exceptions; do not treat pip-check failures as universally
acceptable.

Source and wheel builds are local review artifacts, not uploaded releases.
A public model download URL, approved model license and completed model card
remain necessary before publishing weights. The two inherited RTX 5090
documents at workspace/rtx5090/README.md and workspace/rtx5090/local/NOTES.md
still contain Chinese and remain a separate documentation follow-up.
No claim of an entirely English repository is made yet.
