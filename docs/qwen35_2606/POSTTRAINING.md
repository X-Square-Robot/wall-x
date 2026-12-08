# Desktop 2606 post-training

This is full-parameter task post-training from the single-head Qwen3.5-2B
takeover 0_20000 model. It starts a fresh AdamW optimizer and trains vision,
language and action experts using Flow loss. It does not reproduce the source
multi-sample/RTC recipe. Install the environment in ENVIRONMENT.md first.

## Prepare a config

Use a complete checkpoint bundle and a local LeRobot v3 desktop dataset. Generate
a new YAML with absolute paths; the tool refuses to overwrite an existing file:

~~~bash
python scripts/prepare_qwen35_2606_config.py \
  --checkpoint-path /path/to/2606_checkpoint \
  --dataset-root /path/to/lerobot_dataset \
  --save-path /path/to/new_training_output \
  --instruction "Place the balls into the tube." \
  --output /path/to/my_posttrain.yml
~~~

The template is train_configs/qwen35_2606_posttrain.yml. W&B is disabled by
default. To enable it, add --wandb-project YOUR_PROJECT and optionally
--wandb-entity YOUR_ENTITY and --run-name YOUR_RUN to the generation command.
Use your existing wandb login or WANDB_API_KEY environment variable. Set
WANDB_BASE_URL only when using your own server; credentials are never embedded
in the generated YAML or read from a personal credential file by the launcher.

The bundled train_configs/assets/2606_ex_normal.json exports the source
checkpoint's ex_normal min/delta as q01/q99. It is specific to that checkpoint
and layout, not newly estimated dataset statistics. If your compatible
checkpoint uses different statistics, provide --norm-stats /path/to/stats.json
and ensure the statistics match its normalizers. Keep repo_id: ex_normal as the
normalization identity; the dataset directory is configured in sources[].root.

## Dataset contract

Review the generated YAML before launching. This bridge expects:

- observation.state and action: 26D vectors with the exact ordered channel layout
  in task.agent_pos_config and task.dof_config.
- Three image features: observation.images.faceImg, leftImg and rightImg (each
  with the observation.images. prefix), mapped to the front and two wrist views.
- Absolute end-effector targets, using the source 6D rotation convention.
  Targets are converted to base-frame relative positions/rotations against the
  current follower state before normalization. Grippers remain absolute.
- Left-arm channels 0–9 and right-arm channels 10–19 contain finite values.
  Channels 20–25 represent base/lift/head and are masked for desktop training.
  Missing body values can be NaN; they are filled only in the masked channels.
- A 32-frame target chunk starting at the current observation. Time offsets use
  the dataset's metadata FPS; the original desktop recipe was recorded at 20 Hz.
  End-of-episode padding is excluded from the loss.
- Matching pose units, coordinate frames, gripper conventions and camera order
  between recorded data and serving. A matching vector length alone is insufficient.

All episodes participate before a deterministic 95/5 episode split (seed
10222). Multiple sources can be added to sources; they are split separately
and combined with frame-proportional sampling. Held-out episodes are reserved
for offline evaluation; this adapter does not report validation loss.

## Training recipe

- Microbatch 4 per GPU, gradient accumulation 2.
- 30,000 optimizer updates, 1,000 warmup updates.
- AdamW, peak learning rate 2e-5, cosine minimum 2e-6, gradient clipping 1.
- BF16, FSDP2 full sharding, gradient checkpointing; EMA disabled.
- Three 224-resolution views, state strings and 32-step action chunks.
- One Flow sample per observation; no AR loss, RTC, history or augmentation.
- num_workers=0 for the synchronous video path.
- Logging every 10 updates and checkpoint interval 2,000, plus epoch/final saves.

Effective batch = GPU count x microbatch x accumulation: 64 on 8 GPUs and 192
on 24 GPUs. Changing the GPU count changes the number of observations consumed
by a fixed update budget. For the internal merged-data experiment, 4,912,698
training frames give approximately 25,587 updates per epoch at 24 GPUs; 30,000
updates cover about 1.17 epochs. Compute coverage again for your own data.

## Launch

Activate the environment first. Paths in a generated config are absolute.

~~~bash
# One node with eight GPUs.
NPROC_PER_NODE=8 bash scripts/run_qwen35_training.sh \
  --config /path/to/my_posttrain.yml

# DLC: configure three nodes with eight GPUs each; use this on every node.
NPROC_PER_NODE=8 bash scripts/run_qwen35_training.sh \
  --dlc --config /path/to/my_posttrain.yml

# Inspect the command without starting any training processes.
NPROC_PER_NODE=8 bash scripts/run_qwen35_training.sh \
  --dlc --config /path/to/my_posttrain.yml --dry-run
~~~

DLC injects WORLD_SIZE as the number of nodes and RANK as the node rank before
torchrun starts. The launcher maps those values to --nnodes and --node_rank.
Do not set DLC WORLD_SIZE to the total GPU count. Inside training, torchrun
sets WORLD_SIZE to the total process count.

For another cluster, omit --dlc and set NNODES, NODE_RANK, MASTER_ADDR and
MASTER_PORT explicitly on each node. All nodes must see the same code,
checkpoint, dataset and writable output directory, with working inter-node
communication. Network/RDMA configuration belongs to the cluster environment;
this launcher does not force a network interface or install drivers.

The source checkout's scripts are also installed as command-line scripts.
For example, run_qwen35_training.sh --config /path/to/my_posttrain.yml works
from outside the checkout after installation.

## Checkpoints and restart boundaries

The output directory contains epoch_step checkpoints. Step IDs are zero-based:
after 30,000 updates the final step suffix is 29999. The epoch prefix depends
on the dataset and effective batch; do not assume 0_29999. Keep config.json,
config.yml, processor/tokenizer files and both normalizers with the weights.

This recipe is a new post-training run (resume_from: null). Saved training
checkpoints include optimizer, scheduler and RNG state, but the adapter does
not promise exact mid-epoch data-cursor restoration. A resume is not guaranteed
to replay the same sample sequence. Use a new output directory for independent
experiments.

Serve a resulting model using scripts/run_serving.sh --checkpoint-path as
described in README.md. Select checkpoints using held-out task evaluation,
not training loss alone. See TRAINING.md for the checks actually completed;
a launch recipe is not evidence that a full multi-node run has passed.
