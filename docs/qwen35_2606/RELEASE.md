# Preparing a Qwen3.5-2606 release

## Code distribution

Use train_configs/qwen35_2606_posttrain.yml and the public scripts in scripts/.
Personal place_balls_tube_2606_* recipes are ignored and excluded from packages;
the local files remain usable. The public launcher does not source a credential
file, force a W&B server or alter proxy/RDMA settings.

Build without the unrelated upstream CUDA extension:

~~~bash
python -m pip install build
WALLX_BUILD_CUDA=0 python -m build
~~~

The sdist and wheel include the public training template, normalization asset,
dependency lists, third-party notices, guides and launch/configuration scripts.
Installed examples and guides live under the environment's share/wall_x.
The Python inference/training modules are installed as wall_x.
Dependencies are installed separately using ENVIRONMENT.md.

## Inference model bundle

Prepare a separate release directory; do not rewrite a training checkpoint in
place. Include these files:

- config.json and safe-YAML config.yml, retaining ordered channel layouts and
  embedded dataset processor configuration.
- model.safetensors, retaining all vocabulary rows and trained model parameters.
- tokenizer.json, tokenizer_config.json, preprocessor_config.json and all
  additional tokenizer/processor assets saved alongside the checkpoint.
- normalizer_action.pth and normalizer_propri.pth.
- An approved LICENSE and a model card README.md based on MODEL_CARD_TEMPLATE.md.

Exclude optimizer, scheduler, RNG, per-rank dataset state and training logs from
an inference-only bundle. Review a copy of configuration metadata for private
dataset paths, service URLs and credentials. Preserve processor semantics,
normalization identity and channel order. The runtime uses checkpoint-local
processor and normalizer assets; it does not need the original training dataset.

Before upload, check inventory and generate a manifest:

~~~bash
python scripts/check_qwen35_release.py \
  --checkpoint-path /path/to/prepared_release --public \
  --model-id owner/model --code-revision "$(git rev-parse HEAD)" \
  --write-manifest /path/to/prepared_release/manifest.json

python scripts/check_qwen35_release.py \
  --checkpoint-path /path/to/prepared_release --public \
  --verify-manifest /path/to/prepared_release/manifest.json
~~~

The manifest records SHA-256 and file sizes without loading pickle files or
allocating a model. It is an inventory/integrity check, not numerical validation
or a comprehensive secret scan. Materialize symlinks in the release copy.
Re-run numerical checks on any sanitized release copy before publishing.

## Release boundary

The code can be reviewed without publishing private weights or data. Publishing
a model still requires an approved public model identifier/download URL, model
license and data provenance statement. None is invented by these tools.
Do not label an internal checkpoint path as a public download.

Keep unsupported model configurations rejected by the existing strict loader.
Optional acceleration and removal of unused imported DINO/refiner support code
can be separate changes; neither is required for this release.

## Maintenance

CPU contract tests and source/wheel packaging checks run in
.github/workflows/qwen35-release.yml. GPU numerical parity, open-loop benchmarks,
multi-node training and robot trials remain separate jobs. Update VALIDATION.md
with actual results and exact revisions; do not infer deployment success from
the CPU checks.
