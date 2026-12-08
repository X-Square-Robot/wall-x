# Wall-X

> Compatibility note: This legacy filename is retained for existing links; the contents are now in English.

The Wall-X open-source repository provides training and inference code for the WALL family of open-source embodied foundation models. The current public release includes the LeRobot data pipeline, the Qwen2.5 model, Wall-OSS-0.5 training configurations, minimal fake inference, LIBERO simulation evaluation, open-loop WebSocket evaluation, and released CUDA operator source code compiled during installation.

## Latest News

- June 2026: Wall-X 1.1.0 updates the Wall-OSS-0.5 training and inference stack, including the public serving/evaluation runtime, DMuon training support, and CUDA operator compilation during installation.
- May 2026: Released [WALL-WM: Carving World Action Modeling at the Event Joints](https://arxiv.org/pdf/2606.01955).
- May 2026: Released [Wall-OSS-0.5: A Deployment-Ready VLA with Gradient-Bridged Pretraining](https://arxiv.org/pdf/2605.30877v2).
- September 2025: Released [WALL-OSS: Igniting VLMs toward the Embodied Space](https://arxiv.org/pdf/2509.11766).

## Models

- WALL-OSS-0.5: https://huggingface.co/x-square-robot/wall-oss-0.5
- WALL-OSS-FLOW-0.1: https://huggingface.co/x-square-robot/wall-oss-flow-0.1
- WALL-OSS-FLOW: https://huggingface.co/x-square-robot/wall-oss-flow
- WALL-OSS-FAST: https://huggingface.co/x-square-robot/wall-oss-fast

## Environment Setup

Create a Python environment:

```bash
conda create --name wallx python=3.10
conda activate wallx
```

Install dependencies:

```bash
pip install -r requirements.txt
export FLASH_ATTN_CUDA_ARCHS=$(python -c 'import torch; print(f"{torch.cuda.get_device_capability()[0]}{torch.cuda.get_device_capability()[1]}")')
MAX_JOBS=4 pip install flash-attn==2.8.3 --no-build-isolation
```

Install DMuon, which is used by the default training configuration:

```bash
pip install "dmuon @ git+https://github.com/X-Square-Robot/dmuon.git"
```

Install LeRobot:

```bash
git clone https://github.com/huggingface/lerobot.git
cd lerobot
pip install -e .
```

Install Wall-X:

```bash
MAX_JOBS=8 pip install --no-build-isolation -e .
```

Public helper scripts are located in `scripts/`. Commands in the documentation are written to run from the repository root, such as `python scripts/fake_inference.py` or `bash scripts/run_libero.sh`.

The released CUDA operator source code is in `wall_x/model/core/ops/csrc/`. When Wall-X is installed, `setup.py` compiles these operators using PyTorch `CUDAExtension`. `requirements.txt` already includes `ninja` for parallel compilation, and `MAX_JOBS` controls compilation concurrency. `--no-build-isolation` is required here so the build reuses torch already installed in the current environment.

## Training with LeRobot

The repository provides a Qwen2.5 + LeRobot training template:

```text
workspace/example/lerobot/qwen2_5_lerobot_template.yml
```

Copy this template, replace the dataset, normalization statistics, model, and checkpoint output paths, then run:

```bash
python -m wall_x.trainer.fsdp_trainer.train_fsdp --config <path/to/config.yml>
```

See `workspace/README.md` for complete instructions on Wall-OSS-0.5 fine-tuning, normalization statistics, LIBERO evaluation, and open-loop WebSocket evaluation.

## Fake Inference

`scripts/fake_inference.py` provides a minimal inference pipeline check to verify that the checkpoint, training configuration, processor, normalizer, and model calls work together:

```bash
python scripts/fake_inference.py --checkpoint-path <path/to/checkpoint>
```

If there is no `config.yml` or `config.yaml` alongside the checkpoint, you can specify the training configuration explicitly:

```bash
python scripts/fake_inference.py \
  --checkpoint-path <path/to/checkpoint> \
  --train-config-path <path/to/config.yml>
```

## LIBERO Evaluation

Run LIBERO evaluation with the wrapper script:

```bash
bash scripts/run_libero.sh <path/to/checkpoint>
```

Common environment variables:

```bash
CHECKPOINT_PATH=<path/to/checkpoint>
TRAIN_CONFIG_PATH=<path/to/config.yml>
TASK_SUITE_NAME=libero_spatial
TASK_INDICES=0,1,2
NUM_TRIALS_PER_TASK=50
CUDA_ID=0
SMOKE=1
MAX_INFER_TIMES=52
```

`MAX_INFER_TIMES` is optional. By default, the number of action chunks is aligned with LIBERO evaluation for each suite: spatial 22, object 28, goal 30, libero_10 52, and libero_90 40.

You can also invoke the Python entry point directly:

```bash
python scripts/infer_libero.py \
  --checkpoint-path <path/to/checkpoint> \
  --task-suite-name libero_spatial \
  --num-trials-per-task 50 \
  --driver-mode in_process
```

## Open-Loop WebSocket Evaluation

```bash
python scripts/draw_openloop_plot.py \
  --uri ws://127.0.0.1:32195 \
  --dataset-root <path/to/lerobot_dataset> \
  --train-config <path/to/config.yml> \
  --episode-indices 0,1,2
```

## Community

Scan the QR code to join the community discussion group.

<img src="assets/QRcode_community.jpg" alt="QR Code" width="400">

## Citation

If WALL-OSS helps your research or project, please cite:

```bibtex
@article{zhai2025igniting,
  title   = {Igniting VLMs Toward the Embodied Space},
  author  = {Zhai, Andy and Liu, Brae and Fang, Bruno and Cai, Chalse and Ma, Ellie and Yin, Ethan and Wang, Hao and Zhou, Hugo and Wang, James and Shi, Lights and Liang, Lucy and Wang, Make and Wang, Qian and Gan, Roy and Yu, Ryan and Li, Shalfun and Liu, Starrick and Chen, Sylas and Chen, Vincent and Xu, Zach},
  journal = {arXiv preprint arXiv:2509.11766},
  year    = {2025}
}
```
