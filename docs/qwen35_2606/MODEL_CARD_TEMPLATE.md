# Qwen3.5-2606 desktop model card template

Complete the bracketed fields before publishing a model repository. This file
is a template, not a claim that the checkpoint is publicly available.

- Model identifier: [public owner/model and release revision]
- Download URL: [public model repository]
- Model license: [approved model license; include a LICENSE file]
- Code revision: [exact wall-x commit]
- Base-model provenance: [model identifiers, revisions and applicable notices]
- Post-training data: [publishable description, rights, coverage and exclusions]
- Evaluation: [dataset split, task metrics, conditions and limitations]

## Model and supported use

Single-head Qwen3.5-2B-derived desktop Flow VLA with standard vision, state-string
input, three RGB cameras and 32-step action chunks. The compatible source
checkpoint retains 256277 embedding rows and six VLA token IDs 248077–248082.
Do not shrink the vocabulary or replace the tokenizer with a base Qwen model.

The action layout contains 26 channels; the desktop training recipe supervises
the first 20 arm channels and masks six body channels. The source normalization
identity is ex_normal. Document any deviations in a fine-tuned release.

## Input/output contract

Document camera names, image format, pose units, Euler convention, coordinate
frames, gripper range, observation/action timing and control frequency.
The current dataset recipe uses absolute 26D targets and converts them to
base-frame relative arm targets before normalization. Grippers remain absolute.

The raw result has 32x26 values. With full-chunk 1x serialization, each arm has
33 xyz/Euler/gripper points: the current pose followed by 32 predicted points.
Do not execute normalized raw arrays as controller commands.

## Limitations

This port does not provide dual-head/TR072, LIBERO control adaptation, RTC,
AR action decoding, history-conditioned control, DINO/refiner deployment,
CUDA graphs or GPU image preprocessing. Task success and safe controller
behavior must be evaluated separately from fixed-input numerical agreement.

## Reproduction

Link the matching code revision, ENVIRONMENT.md, POSTTRAINING.md and checkpoint
manifest. State what was actually tested, including hardware, seeds and backend.
Publish approved aggregate results; exclude private paths and credentials.
