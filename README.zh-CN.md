# Wall-X

Wall-X 开源仓库提供 WALL 系列开源具身基础模型的训练与推理代码，当前公开范围包含 LeRobot 数据链路、Qwen2.5 和 Qwen3.5 双头模型、Wall-OSS-0.5 训练配置、最小 fake inference、LIBERO 仿真评测、open-loop WebSocket 评测，以及安装时编译的导出 CUDA 算子源码。

## 最新动态

- 2026 年 6 月：Wall-X 1.1.0 更新 Wall-OSS-0.5 训练与推理栈，包含公开 serving/evaluation runtime、DMuon 训练支持，以及安装期 CUDA 算子编译。
- 2026 年 5 月：发布 [WALL-WM: Carving World Action Modeling at the Event Joints](https://arxiv.org/pdf/2606.01955)。
- 2026 年 5 月：发布 [Wall-OSS-0.5: A Deployment-Ready VLA with Gradient-Bridged Pretraining](https://arxiv.org/pdf/2605.30877v2)。
- 2025 年 9 月：发布 [WALL-OSS: Igniting VLMs toward the Embodied Space](https://arxiv.org/pdf/2509.11766)。

## 模型

- [Wall-OSS-0.5 权重](https://huggingface.co/x-square-robot/wall-oss-0.5) 对应下方训练和评测示例。
- 2612-2B 当前支持桌面双臂同步推理。请单独获取 step 100000 权重包及对应的 Golden 样例，按[数值自检与本机回放指南](docs/MOT2612.md)操作。

两版模型共用 `bash scripts/run_serving.sh --checkpoint-path DIR`，通过权重配置自动识别。Wall-OSS-0.5 默认返回原始动作，2612-2B 返回序列化的 R 头双臂指令，EX001 还包含 S 头的身体预测。

默认监听 `127.0.0.1:32195`，可访问 `/healthz` 检查服务。跨机连接请用 `--host` 指定内网地址。服务不提供客户端认证，请使用可信网络或带认证的隧道。单条请求上限为 32 MiB。出现文本错误后，用请求编号查询服务端日志，并重新连接。默认使用参考图像预处理流程。

Wall-OSS-0.5 默认禁止执行 FAST 动作分词器的自定义代码。如需使用，请先审查代码，再仅为可信进程设置 `WALLX_TRUST_REMOTE_CODE=1`。权重中的 YAML 无法开启此权限。

## 环境安装

请按[安装指南](README.md#environment-setup)为两个模型分别创建 Python 3.10 环境。安装前准备好 CUDA 12.8 工具链，在仓库根目录运行对应命令。脚本会安装训练和推理依赖，并检查 CUDA 扩展。

~~~bash
conda create -y -n wallx-oss05 python=3.10 pip=24.3.1
conda activate wallx-oss05
bash scripts/install_gpu.sh oss05

conda create -y -n wallx-mot2612 python=3.10 pip=24.3.1
conda activate wallx-mot2612
bash scripts/install_gpu.sh mot2612
~~~

使用 Wall-OSS-0.5 前切回 wallx-oss05 环境。双头模型请参考 [2612-2B 指南](docs/MOT2612.md)。

## 使用 LeRobot 训练

仓库内提供了 Qwen2.5 + LeRobot 训练模板：

```text
workspace/example/lerobot/qwen2_5_lerobot_template.yml
```

复制该模板，替换数据集、归一化统计、模型和 checkpoint 输出路径后运行：

```bash
torchrun --nproc_per_node=2 -m wall_x.trainer.fsdp_trainer.train_fsdp --config /path/to/config.yml
```

完整 Wall-OSS-0.5 微调、归一化统计、LIBERO 评测和 open-loop WebSocket 评测说明见 `workspace/README.md`。

## Fake Inference

`scripts/fake_inference.py` 提供最小推理链路检查，用于确认 checkpoint、训练配置、processor、normalizer 和模型调用可以连通：

```bash
python scripts/fake_inference.py --checkpoint-path /path/to/checkpoint
```

如果 checkpoint 旁边没有 `config.yml` 或 `config.yaml`，可以显式指定训练配置：

```bash
python scripts/fake_inference.py \
  --checkpoint-path /path/to/checkpoint \
  --train-config-path /path/to/config.yml
```

## LIBERO 评测

使用封装脚本运行 LIBERO 评测：

```bash
bash scripts/run_libero.sh /path/to/checkpoint
```

常用环境变量：

```bash
CHECKPOINT_PATH=/path/to/checkpoint
TRAIN_CONFIG_PATH=/path/to/config.yml
TASK_SUITE_NAME=libero_spatial
TASK_INDICES=0,1,2
NUM_TRIALS_PER_TASK=50
CUDA_ID=0
SMOKE=1
MAX_INFER_TIMES=52
```

`MAX_INFER_TIMES` 可以不传；默认会按 suite 使用与 LIBERO 评测对齐的 action chunk 数：spatial 22、object 28、goal 30、libero_10 52、libero_90 40。

也可以直接调用 Python 入口：

```bash
python scripts/infer_libero.py \
  --checkpoint-path /path/to/checkpoint \
  --task-suite-name libero_spatial \
  --num-trials-per-task 50 \
  --driver-mode in_process
```

## Open-Loop WebSocket 评测

```bash
python scripts/draw_openloop_plot.py \
  --uri ws://127.0.0.1:43821 \
  --dataset-root /path/to/lerobot_dataset \
  --train-config /path/to/config.yml \
  --episode-indices 0,1,2
```

## 社区

欢迎扫码加入社区讨论群。

<img src="assets/QRcode_community.jpg" alt="QR Code" width="400">

## 引用

如果 WALL-OSS 对你的研究或项目有帮助，请引用：

```bibtex
@article{zhai2025igniting,
  title   = {Igniting VLMs Toward the Embodied Space},
  author  = {Zhai, Andy and Liu, Brae and Fang, Bruno and Cai, Chalse and Ma, Ellie and Yin, Ethan and Wang, Hao and Zhou, Hugo and Wang, James and Shi, Lights and Liang, Lucy and Wang, Make and Wang, Qian and Gan, Roy and Yu, Ryan and Li, Shalfun and Liu, Starrick and Chen, Sylas and Chen, Vincent and Xu, Zach},
  journal = {arXiv preprint arXiv:2509.11766},
  year    = {2025}
}
```
