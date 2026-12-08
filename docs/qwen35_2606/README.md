# Qwen3.5-2606 single-head inference

This port starts from official main ce2a1ae31d9ee1028b97ca40e3f66034cf8c0e5f.
The Qwen3.5 model and preprocessing originate from
0d5d6da122b55b44a9dbca73de7da37308210001. It supports the standard-vision
Qwen3.5-2B takeover checkpoint's continuous-action Flow path, with 26 action
channels, state-string input, and 32-step desktop action chunks.

The upstream Qwen2.5 model and its data path are unchanged. Qwen3.5 runtime
operators live below its model package to avoid replacing Qwen2.5 operator
contracts. This first port uses PyTorch operators, SDPA, and FLA's GatedDeltaNet
kernels. It does not build a second set of custom CUDA operators. DINO/refiner
support code retained as model import dependencies is not a supported deployment
mode. Dual-head, discrete AR decoding, and RTC are outside this port.
Desktop Flow post-training is documented in [POSTTRAINING.md](POSTTRAINING.md).
Implementation and completed training checks are recorded in [TRAINING.md](TRAINING.md).

## Checkpoint contents

The checkpoint directory must contain config.json, config.yml,
model.safetensors, tokenizer.json, tokenizer_config.json, processor assets,
normalizer_action.pth, and normalizer_propri.pth.

The loader reads the embedded effective dataset processor configuration. It
does not open training datasets, the training-time normalizer JSON, or the
private discrete action tokenizer. Both tokenizer.json and tokenizer_config.json
are needed: the latter defines seven additional audio tokens before the six
shared VLA tokens. Their expected IDs are 248077 through 248082.

All saved embedding rows are retained, including unused AR token rows. Only the
unused state projection and saved normalizer entries are excluded from model
weight loading. Missing model weights, extra heads, and shape mismatches fail
rather than continuing with randomly initialized parameters. The original
normalizers and action layout are retained; the LIBERO fine-tuning configuration
must not be used to deploy the original desktop checkpoint.

## Environment

Follow [ENVIRONMENT.md](ENVIRONMENT.md) for pinned dependencies and installation.
The validated numerical path is recorded in [VALIDATION.md](VALIDATION.md).
This port always uses the validated PIL preprocessing path; the shared
launcher's ENABLE_FAST_PREPROCESS flag does not change Qwen3.5 preprocessing.
GPU image resizing and CUDA graphs are not part of this port.

## Serving

From the repository root:

~~~bash
ENABLE_FAST_PREPROCESS=false ENABLE_GPU_RESIZE=false \
bash scripts/run_serving.sh \
  --checkpoint-path /path/to/takeover_finetune/0_20000 \
  --cuda-id 0 --port 43821 --robot-type desktop \
  --action-horizon 32 --serialize-actions -- \
  --model-config.norm-key ex_normal
~~~

The checkpoint model_type selects the Qwen3.5 policy automatically. This uses
the existing internal WebSocket protocol: state.follow1_pos and follow2_pos
contain xyz, Euler rotation, and gripper; views contain camera_front,
camera_left, and camera_right. Instructions are supplied in instruction.
With the default full-chunk, 1x interpolation settings, serialized follow1_pos/
follow2_pos each contain 33 xyz/Euler/gripper points: the current pose followed
by 32 predictions. Raw output contains 32x26 predictions. Serving
itself does not connect to a robot controller.

For a mobile EX001 used as a desktop robot, use --robot-type ex001 and append
--model-config.ex001-as-desktop after --. Fixed base/head settings follow the
existing preprocessor. Validate the embodiment and action convention using
recorded observations before enabling actuation.

## Offline numerical check

~~~bash
python scripts/check_qwen35_2606.py \
  --checkpoint-path /path/to/checkpoint \
  --device cuda:0 --output /tmp/candidate.npz
~~~

The script uses seeded images, robot poses, and identical initial Flow noise.
It checks finite 32x26 actions and exercises action restoration/serialization.
It never sends robot commands. To compare the original model implementation,
run it first with --reference-repo pointing to a detached 0d5d6da checkout and a
different output path, then run the port with --compare /tmp/reference.npz.
The reference run uses the same explicit checkpoint compatibility loader; this
is an implementation-parity check, not proof of task success or comparison to
an unavailable private deployment server.

## Release and packaging

See [RELEASE.md](RELEASE.md) for source/wheel packaging, checkpoint inventory,
SHA-256 manifests and model-card requirements. Public weights are not included
in this code repository; use an approved complete 2606 bundle.
