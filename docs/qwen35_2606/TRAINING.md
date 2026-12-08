# Desktop 2606 training implementation and verification

Use POSTTRAINING.md and train_configs/qwen35_2606_posttrain.yml for public
configuration and launch instructions. This adapter targets the single-head
2606 0_20000 checkpoint, not dual-head 55K or TR072 180K models.

## Implementation

Qwen3_5Adapter registers the backbone with the existing FSDP trainer. It validates
the supported architecture, preserves the saved vocabulary size and VLA token
IDs, and loads model weights strictly. Flow-only training uses ar_loss_weight: 0.

FlowCollator shares serving image preprocessing, prompt construction,
state-string quantization and routing. It adds relative action targets,
normalization, padding/body masks and Flow time samples. Channel order in YAML
is part of the contract and is preserved in checkpoint serialization.

The bridge supports the desktop 26D layout with the first 20 arm channels
supervised. Invalid arm values fail; missing masked body values are replaced
with zero. DMuon, multi-sample Flow, RTC, history and exact data-cursor resume
are outside this bridge. Offline validation uses held-out episodes; there is
no automatic held-out metric loop in the trainer.

## Completed development checks

On 2026-12-08, single-GPU and two-GPU runs each completed two updates using seven
training episodes and one held-out episode per source. Two-GPU FSDP2 losses
were 0.00571966 and 0.01774664, with finite gradient norms 0.458856 and 0.684946.
A full checkpoint including optimizer and scheduler was saved.

The two internal datasets contained 5,178,461 frames with finite first-20-channel
state/action values, and no broken video links were found. This was not a
complete video decode or long-run training benchmark. Their merged version
uses regular videos without external symlinks.

The checkpoint writer uses safe YAML and preserves dictionary order. The test
checkpoint's config.yml was regenerated from its exact input configuration
after discovering a serialization bug; model, optimizer, scheduler and RNG files
were unchanged. A regression test covers the corrected writer.

The saved checkpoint was reloaded through the public inference runtime.
A seeded case produced finite 1x32x26 actions and two finite 33x7 serialized
arm trajectories. All seven preprocessing arrays matched the original fixed
case within absolute tolerance 1e-5. Predictions are expected to change after
optimizer updates. No robot controller was connected.

These small-batch checks do not establish full 30K convergence, microbatch-4
capacity or successful 24-GPU training. See VALIDATION.md for release-tool and
CPU contract checks, separately from GPU/task evaluation.

## Maintaining tests

tests/test_qwen35_training.py checks split isolation, relative targets, padding
masks, serialized metadata and final-checkpoint scheduling without private
dataset access. tests/test_qwen35_release.py covers public configuration,
launcher arguments, release inventory and distribution contents.

The public config leaves W&B disabled. Personal experiment recipes and the
machine-specific DLC wrapper remain local and are not included in release
packages.
