# Flower Arrangement Task (arrange_3_flowers) Training Guide

This document describes how to fine-tune a dual-arm flower arrangement task on an existing **LeRobot v3 dataset**, starting from **Wall-OSS-0.5** pretrained weights.

Task: **arranging three flowers** with a dual-arm robot, using flow action prediction. Example inference instruction: `arrange flower`.

---

## 1. Task and Action Space

### 1.1 Robot and Cameras

| Item | Configuration |
|------|------|
| Robot type | Dual-arm (ex001) |
| Camera keys | `observation.images.faceImg`, `leftImg`, `rightImg` |
| Training resolution | 448 x 448 (three views) |
| Recommended frame rate | 20 fps |

### 1.2 Action Dimensions (26 Dimensions, Aligned with Wall-OSS-0.5)

Training **predicts only the two arms**, excluding the base, lift, and head. `action_padding` pads the vector to 26 dimensions:

| Component | Dimensions | Description |
|------|------|------|
| Left arm relative pose + gripper | 3 + 6 + 1 = 10 | `follow_left_ee_*_relative` + gripper |
| Right arm relative pose + gripper | 3 + 6 + 1 = 10 | `follow_right_ee_*_relative` + gripper |
| **Total active action dimensions** | **20** | The loader takes the first 20 dimensions of the dataset vector |
| `action_padding` | 6 | Dummy padding; no loss is backpropagated through it |
| **Total model input dimensions** | **26** | Matches the Wall-OSS-0.5 pretraining space |

> If `action` / `observation.state` in the LeRobot dataset has **26 dimensions** (including extra DOF), the training configuration uses `dof_config` and the loader to truncate it, retaining only the first 20 active dual-arm dimensions.

Example training configurations are in `workspace/example/` (copy one and update it with your actual paths).

---

## 2. Prerequisites

### 2.1 Environment

Refer to `workspace/rtx5090/DEPLOY.md` or the official README. Install:

- Python 3.10 + wall-x + dmuon + **lerobot v0.4.4**
- flash-attn (required by the vision module for training/inference)
- CUDA 12.8 compilation toolchain (if you need to compile wall-x operators)

### 2.2 Pretrained Weights

Download these resources locally in advance:

| Resource | Purpose | Configuration fields |
|------|------|--------|
| [wall-oss-0.5](https://huggingface.co/X-Square-Robot/wall-oss-0.5) | Starting point for fine-tuning | `checkpoint.resume_from`, `model.config_path` |
| [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) | Processor | `model.processor_path`, `model.pretrained_path` |

```bash
huggingface-cli download X-Square-Robot/wall-oss-0.5 --local-dir /path/to/wall-oss-0.5
huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct --local-dir /path/to/Qwen2.5-VL-3B-Instruct
```

### 2.3 Path Conventions (Adjust as Needed)

```bash
export REPO_ROOT=/path/to/wall-x
export DATA_ROOT=/path/to/data
export MODEL_ROOT=/path/to/model
export CKPT_ROOT=/path/to/ckpt
```

| Path | Description |
|------|------|
| `${DATA_ROOT}/arrange_3_flowers_lerobot` | LeRobot v3 dataset root |
| `${DATA_ROOT}/arrange_3_flowers_norm_stats.json` | Normalization statistics |
| `${CKPT_ROOT}/arrange_3_flowers` | Training checkpoint output |
| `${MODEL_ROOT}/wall-oss-0.5` | Pretrained weights |
| `${MODEL_ROOT}/Qwen2.5-VL-3B-Instruct` | VLM processor |

---

## 2.4 Raw Data Conversion (x2robot -> LeRobot v3)

If the data is in the x2robot collection format, first convert it using `x2robot2lerobot.py` in the repository root:

```bash
cd "${REPO_ROOT}"

# 1. Copy and edit the conversion configuration (fill in src_path_list / output_path)
cp workspace/data_config/arrange_3_flowers_wrc_red_x2robot2lerobot.json /tmp/my_conversion.json

# 2. Run the conversion (requires lerobot==0.4.4)
python x2robot2lerobot.py --config /tmp/my_conversion.json
```

See the configuration templates and descriptions:

- `workspace/data_config/arrange_3_flowers_wrc_red_x2robot2lerobot.json`
- `workspace/data_config/arrange_3_flowers_wrc_red.yml` (example list of raw data collection paths)

The conversion output directory is the value of `data.lerobot_config.repo_id` in the training YAML.

---

## 3. LeRobot Dataset Requirements

Externally supplied training data should be a local **LeRobot v3** dataset at the path specified by `data.lerobot_config.repo_id`.

### 3.1 Required Fields

| Key | Description |
|----|------|
| `observation.state` | Proprioceptive state vector (float32) |
| `action` | Action vector (float32) |
| `observation.images.faceImg` | Front camera |
| `observation.images.leftImg` | Left wrist camera |
| `observation.images.rightImg` | Right wrist camera |

`key_mappings` in the training YAML maps the above keys to `face_view` / `left_wrist_view` / `right_wrist_view`:

```yaml
data:
  key_mappings:
    camera:
      observation.images.faceImg: face_view
      observation.images.leftImg: left_wrist_view
      observation.images.rightImg: right_wrist_view
    state: observation.state
    action: action
```

### 3.2 Dimensions and Contents

- **26 dimensions** are recommended for `observation.state` / `action`; if extra DOF are included, training automatically selects the first 20 dual-arm dimensions according to `dof_config`
- The original camera resolution is unrestricted; all images are resized to 448 x 448 during training
- The dataset must follow the LeRobot v3 directory structure (including `meta/`, `data/`, etc.)

### 3.3 Compute Normalization Statistics

You must generate `norm_stats.json` before training:

```bash
cd "${REPO_ROOT}"

# First copy the flower arrangement example configuration from workspace/example/ to my_flowers_train.yml and update the paths
python scripts/compute_norm_stats.py \
  --train_config /path/to/my_flowers_train.yml \
  --data_root "${DATA_ROOT}/arrange_3_flowers_lerobot" \
  --output_path "${DATA_ROOT}/arrange_3_flowers_norm_stats.json"
```

The script:

- Reads `dof_config` / `agent_pos_config` / `action_horizon` from the YAML
- Computes relative pose statistics for `_relative` keys consistently with the training loader
- Outputs mean/std/q01/q99 for the 20 active DOF (separately for state and action)

---

## 4. Training Configuration

Copy the flower arrangement example YAML from `workspace/example/` and update the paths before use.

**Example required paths:**

```yaml
model:
  config_path: ${MODEL_ROOT}/wall-oss-0.5/config.json
  processor_path: ${MODEL_ROOT}/Qwen2.5-VL-3B-Instruct
  pretrained_path: ${MODEL_ROOT}/Qwen2.5-VL-3B-Instruct

data:
  dataset_type: lerobot
  lerobot_config:
    repo_id: ${DATA_ROOT}/arrange_3_flowers_lerobot
    root: null
  norm_stats_path: ${DATA_ROOT}/arrange_3_flowers_norm_stats.json

checkpoint:
  save_path: ${CKPT_ROOT}/arrange_3_flowers
  resume_from: ${MODEL_ROOT}/wall-oss-0.5/model.safetensors
```

**Task DOF configuration (core settings, usually no changes needed):**

```yaml
task:
  dof_config:
    follow_left_ee_cartesian_pos_relative: 3
    follow_left_ee_rotation_6D_relative: 6
    follow_left_gripper: 1
    follow_right_ee_cartesian_pos_relative: 3
    follow_right_ee_rotation_6D_relative: 6
    follow_right_gripper: 1
    action_padding: 6
  action_horizon: 32
  action_horizon_flow: 32
```

### 4.1 Key Hyperparameters (Reference Values)

| Category | Parameter | Value |
|------|------|-----|
| Optimizer | AdamW, lr | 5e-5 |
| Scheduler | cosine, warmup | 1000 steps |
| Maximum training steps | `num_training_steps` | 200000 |
| Batch size per GPU | `batch_size_per_gpu` | 4 |
| Gradient accumulation | `gradient_accumulation_steps` | 4 |
| Effective batch size (4 GPUs) | 4 x 4 x 4 | **64** |
| Action horizon | `action_horizon` / `action_horizon_flow` | 32 |
| Mixed precision | bf16 + FSDP | Enabled |
| Save interval | `save_interval` | Every 2000 steps |
| W&B | `log_project` / `log_name` | `wall_oss_flowers` / `arrange_3_flowers` |

### 4.2 Data Loading Notes

- `data.num_workers: 0`: a network filesystem combined with a multiprocess DataLoader may trigger `Errno 95`; keeping this at 0 is recommended
- `data.train_test_split: 0.95`
- `data.max_length: 1024`
- `data.resolution`: 448 for all three views

---

## 5. Start Training

### 5.1 Smoke Test (Recommended First)

Copy the example configuration and reduce the number of steps/resolution, or use the launch script's `DEBUG=1` mode:

```bash
cd "${REPO_ROOT}"

CUDA_VISIBLE_DEVICES=0 \
  torchrun --nproc_per_node=1 \
    wall_x/trainer/fsdp_trainer/train_fsdp.py \
    --config /path/to/my_flowers_smoke.yml
```

```bash
DEBUG=1 CONFIG=/path/to/my_flowers_train.yml \
  bash workspace/example/run_oss_wandb_local.sh
```

`DEBUG=1` automatically generates a temporary configuration (approximately 30 steps, with a shorter save interval).

### 5.2 Full Training (Single Node, Multiple GPUs)

```bash
cd "${REPO_ROOT}"

CUDA_VISIBLE_DEVICES=0,1,2,3 \
  torchrun --nproc_per_node=4 \
    wall_x/trainer/fsdp_trainer/train_fsdp.py \
    --config /path/to/my_flowers_train.yml \
    --log_to_file
```

### 5.3 Cluster Launch Script

```bash
CONFIG=/path/to/my_flowers_train.yml \
  bash workspace/example/run_oss_wandb_local.sh
```

Script features:

- Automatically detects `NPROC_PER_NODE` / `WORLD_SIZE` (supports multiple nodes)
- Optional RDMA library installation (skip with `SKIP_RDMA_INSTALL=1`)
- wandb can run offline with `WANDB_OFFLINE=1`
- Requires `CONDA_HOME`, `CONDA_ENV`, and `CUDA_HOME` to be set

```bash
export CONDA_HOME=/path/to/miniconda3
export CONDA_ENV=wallx
export CUDA_HOME=/path/to/cuda-12.8
export WANDB_API_KEY=your_key
export WANDB_ENTITY=your_entity
```

---

## 6. Checkpoints and Resuming Training

### 6.1 Output Directory Structure

```
${CKPT_ROOT}/arrange_3_flowers/
├── 3_50000/
│   ├── model.safetensors      # ~17GB full weights
│   ├── config.json
│   ├── config.yml             # Training configuration snapshot
│   ├── norm_stats.json
│   ├── preprocessor_config.json
│   └── tokenizer*.json
├── 3_48000/
└── ...
```

### 6.2 Merge FSDP Shards

If checkpoints are saved as FSDP shards, merge them before inference:

```bash
python scripts/merge_sharded_weights.py \
  /path/to/sharded_checkpoint \
  /path/to/merged_checkpoint
```

### 6.3 Resume from a Checkpoint

```yaml
checkpoint:
  resume_from: ${CKPT_ROOT}/arrange_3_flowers/3_50000/model.safetensors
```

---

## 7. Post-Training Validation

### 7.1 Open-Loop Evaluation (Optional)

```bash
bash scripts/run_serving.sh \
  --checkpoint-path ${CKPT_ROOT}/arrange_3_flowers/3_50000 \
  --train-config-path ${CKPT_ROOT}/arrange_3_flowers/3_50000/config.yml \
  --port 44660 \
  --robot-type ex001 \
  --serialize-actions

python scripts/draw_openloop_plot.py \
  --uri ws://127.0.0.1:44660 \
  --dataset-root ${DATA_ROOT}/arrange_3_flowers_lerobot \
  --train-config /path/to/my_flowers_train.yml \
  --episode-indices 0,1,2 \
  --save-dir ./openloop_plots
```

### 7.2 Real-Robot Deployment

Refer to `workspace/rtx5090/DEPLOY.md` to deploy the checkpoint on the inference machine and start the WebSocket service.

---

## 8. Troubleshooting

### Q1: `num_workers > 0` Raises Errno 95

**Resolution**: Keep `data.num_workers: 0`.

### Q2: Normalization Statistics Dimensions Do Not Match Training

**Symptom**: The state/action statistics have a dimension count other than 20.

**Resolution**: Ensure `compute_norm_stats.py` and training use the same YAML, and that `dof_config` matches the example.

### Q3: The Dataset Has 26 Dimensions but Training Needs Only 20

**Explanation**: This is expected. The loader selects the first 20 dual-arm dimensions according to `dof_config`, and `action_padding(6)` pads them to 26 dimensions on the model side.

### Q4: Insufficient GPU Memory

- Reduce `batch_size_per_gpu` or increase `gradient_accumulation_steps`
- During smoke testing, you can reduce `resolution` to 256
- Multi-GPU FSDP is recommended for full training; a single GPU needs at least **48GB** of memory (at 448 resolution)

### Q5: Incorrect lerobot Version

Use the [Wall-OSS-0.5 installer](../README.md#environment-setup) in a clean environment. It resolves LeRobot 0.4.4 with its dependencies.

---

## 9. Related Files

| File | Purpose |
|------|------|
| `workspace/example/` | Example training / smoke-test YAML for the flower arrangement task |
| `workspace/example/run_oss_wandb_local.sh` | Cluster/local training launch script |
| `scripts/compute_norm_stats.py` | Normalization statistics |
| `wall_x/trainer/fsdp_trainer/train_fsdp.py` | FSDP training entry point |
| `scripts/merge_sharded_weights.py` | FSDP checkpoint merging |
| `scripts/draw_openloop_plot.py` | Open-loop evaluation |
| `workspace/rtx5090/DEPLOY.md` | Inference machine deployment |

---

## 10. Minimal Checklist

- [ ] Downloaded wall-oss-0.5 and Qwen2.5-VL-3B-Instruct
- [ ] Prepared the LeRobot v3 dataset, with keys matching `key_mappings`
- [ ] Generated `norm_stats.json` (20-dimensional state/action)
- [ ] Replaced all paths in the training YAML with actual paths
- [ ] Passed smoke training (smoke / `DEBUG=1`)
- [ ] Started full training, with logs / wandb working normally
- [ ] Checkpoint contains `model.safetensors` (approximately 17GB) and `config.yml`
- [ ] Inference service can load the checkpoint and return actions
