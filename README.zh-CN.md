# Wall-X

Wall-X 开源仓库提供 WALL 系列开源具身基础模型的训练与推理代码，当前公开范围包含 LeRobot 数据链路、Qwen2.5 和 Qwen3.5 双头模型、Wall-OSS-0.5 训练配置、最小 fake inference、LIBERO 仿真评测、open-loop WebSocket 评测，以及安装时编译的导出 CUDA 算子源码。

## 安装速查

请准备独立的 Python 3.10 环境和 CUDA 12.8 工具链，在仓库根目录执行安装脚本。

| 使用场景 | 安装方式 | 依赖清单 |
| --- | --- | --- |
| 新用户使用 WALL-OSS-1.0 | `bash scripts/install_gpu.sh oss10` | [requirements-oss10.txt](requirements-oss10.txt) |
| 复现 Wall-OSS-0.5 | [单独安装 0.5](#安装-wall-oss-05) | [requirements.txt](requirements.txt) |

## 无真机快速上手

在 WALL-OSS-1.0 的 GPU 环境中运行以下 10 行代码。首次运行会下载权重，已有本地副本时可把仓库名换为下载目录。示例使用合成 RGB 图像和双臂状态，不启动服务、不发送真机指令。输出包括 31 步有效预测、双臂动作键名、各自的 XYZ 形状 `(31, 3)` 和首次预测耗时（秒，不含加载时间）。

~~~python
import time
import numpy as np
from wall_x import WallOSSPolicy
policy = WallOSSPolicy.from_pretrained("x-square-robot/wall-oss-1.0-nano")
images = {k: np.zeros((480, 640, 3), np.uint8) for k in ("front", "left_wrist", "right_wrist")}
arm = dict(position=[0.30, 0.12, 0.22], rotation_rpy=[0.1, 0.2, 0.0], gripper=0.45)
state = dict(left_ee=arm, right_ee=dict(arm, position=[0.30, -0.12, 0.22]))
start = time.perf_counter()
out = policy.predict("Pick up the ball.", images, state)
print(out.valid_rows, {k: np.shape(v["position"]) for k, v in out.actions.items()}, time.perf_counter() - start)
~~~

## 最新动态

- 1.3.0 引入 WALL-OSS-1.0 双头模型，支持 teletwin_desktop 双臂与 quanta_x1_pro 全身同步推理、LeRobot 微调和开环评测。它取代了临时的 Qwen3.5 单头模型，后续仅维护 Wall-OSS-0.5 和 WALL-OSS-1.0。已有 Qwen3.5 单头权重请使用旧 main 提交 `2c74289`。建议为该提交创建 `legacy-qwen35-single-head` 标签，便于复现。

- 2026 年 6 月：Wall-X 1.1.0 更新 Wall-OSS-0.5 训练与推理栈，包含公开 serving/evaluation runtime、DMuon 训练支持，以及安装期 CUDA 算子编译。
- 2026 年 5 月：发布 [WALL-WM: Carving World Action Modeling at the Event Joints](https://arxiv.org/pdf/2606.01955)。
- 2026 年 5 月：发布 [Wall-OSS-0.5: A Deployment-Ready VLA with Gradient-Bridged Pretraining](https://arxiv.org/pdf/2605.30877v2)。
- 2025 年 9 月：发布 [WALL-OSS: Igniting VLMs toward the Embodied Space](https://arxiv.org/pdf/2509.11766)。

## 模型

| 权重 | 安装目标 | 使用指南 |
| --- | --- | --- |
| [Wall-OSS-0.5](https://huggingface.co/x-square-robot/wall-oss-0.5)（Qwen2.5-VL） | `oss05` | [训练与部署](workspace/README.md) |
| [WALL-OSS-1.0](https://huggingface.co/x-square-robot/wall-oss-1.0-nano)（Qwen3.5-2B 双头） | `oss10` | [模型卡](docs/MODEL_CARD_WALL_OSS_1_0.md) · [下载与自检](docs/WALL_OSS_1_0.md#assets) · [合成数据全流程](docs/WALL_OSS_1_0.md#synthetic-walkthrough) |

WALL-OSS-1.0 多本体包的协议标识为 `model_id=wall-oss-1.0`。可传入 HF 下载根目录或 `model/` 子目录。校验时只允许 `model/` 中存在清单指定的真实文件，请将报告及缓存保存在外部。

两版模型共用 `bash scripts/run_serving.sh --checkpoint-path DIR`，通过权重配置自动识别。Wall-OSS-0.5 默认返回原始动作，WALL-OSS-1.0 返回序列化的 R 头双臂指令，quanta_x1_pro 还包含 S 头的身体预测。

默认监听 `127.0.0.1:32195`，可访问 `/healthz` 检查服务。跨机连接请用 `--host` 指定内网地址。服务不提供客户端认证，请使用可信网络或带认证的隧道。WALL-OSS-1.0 单条请求上限为 12 MiB，Form 2 参数错误会返回 MessagePack 错误码和请求编号，修正后可复用连接。Wall-OSS-0.5 仍限制为 32 MiB，收到文本错误后需重新连接。默认使用参考图像预处理流程。

Wall-OSS-0.5 默认禁止执行 FAST 动作分词器的自定义代码。如需使用，请先审查代码，再仅为可信进程设置 `WALLX_TRUST_REMOTE_CODE=1`。权重中的 YAML 无法开启此权限。

## 环境安装

下方命令默认使用已验证的环境。其他工具链可参考[安装参数](docs/CLUSTER.md#installation-overrides)。
WALL-OSS-1.0 从模型目录读取版本信息和归一化统计量。加载前请从可信渠道核对清单摘要。
可用已导出的微调包开始下一轮训练，导出时会自动读取本轮训练的基座路径，路径变化后再显式传入 `--base`。
新训练和开环回放的默认种子为 42，窗口分布可通过 [sampling 配置](docs/WALL_OSS_1_0.md#sampling-options) 调整。
服务默认使用 `--num-inference-timesteps 10`，修改步数后需重新评估推理效果。

请按[安装指南](README.md#environment-setup)为两个模型分别创建 Python 3.10 环境。安装前准备好 CUDA 12.8 工具链，在仓库根目录运行对应命令。脚本会安装训练和推理依赖，并检查 CUDA 扩展。

### 安装 Wall-OSS-0.5

~~~bash
conda create -y -n wallx-oss05 python=3.10 pip=24.3.1
conda activate wallx-oss05
bash scripts/install_gpu.sh oss05
~~~

### 安装 WALL-OSS-1.0

~~~bash
conda create -y -n wallx-oss10 python=3.10 pip=24.3.1
conda activate wallx-oss10
bash scripts/install_gpu.sh oss10
~~~

使用 Wall-OSS-0.5 前切回 wallx-oss05 环境。双头模型请参考 [WALL-OSS-1.0 指南](docs/WALL_OSS_1_0.md)。

## WALL-OSS-1.0 快速验证

在 wallx-oss10 环境中运行以下命令。默认机型为 `teletwin_desktop`，全身推理请将 `ROBOT` 改为 `quanta_x1_pro`。用相同的 `ROBOT` 参数在另一个终端运行 `python scripts/wall_oss10_client_example.py --robot-type "$ROBOT" --history 2`。该示例只打印预测结果，默认返回 31 行有效指令。使用 `--response-profile standard` 时返回 32 行，末行重复。官方同步客户端未提供历史时请指定 `--no-history`。

推理默认使用参考路径 `none`。服务可加 `--accelerate cached`，SDK 可在 `WallOSSPolicy.from_pretrained` 中传 `accelerate="cached"`。在 [A800 实测](docs/WALL_OSS_1_0.md#inference-measurements)中，双臂和全身的热请求 P50 分别从 895/912 ms 降至 276/280 ms，固定布局使用 `cuda_graph` 后为 170/164 ms。

~~~bash
export MODEL="$HOME/wall-oss-1.0" ROBOT=teletwin_desktop
hf download x-square-robot/wall-oss-1.0-nano --local-dir "$MODEL"
python -m wall_x.inference.oss10.bundle "$MODEL"
bash scripts/run_serving.sh --checkpoint-path "$MODEL" --robot-type "$ROBOT" \
  --selfcheck "$MODEL/fixtures/$ROBOT" --host 127.0.0.1 --port 32195
~~~

[原生 RTC](docs/WALL_OSS_1_0.md#real-time-chunking) 默认关闭。服务端可加
`--enable-rtc --max-inference-delay 4`，客户端需固定会话并回传已承诺执行的动作段。
本次 A800 实测中，CUDA Graph 仍超过 4 步窗口。6 步窗口在本机测试中有余量，部署前需计入网络和控制端耗时。

## Python SDK

在对应模型的环境中可直接调用推理引擎。准备三路同步 RGB 图像字典 `images`（`front`、`left_wrist`、`right_wrist`）和 Form 2 格式的 `state`，也可以用本地模型目录替换下方仓库名离线加载。

~~~python
from wall_x import WallOSSPolicy

policy = WallOSSPolicy.from_pretrained(
    "x-square-robot/wall-oss-1.0-nano", robot_type="teletwin_desktop"
)
out = policy.predict("Pick up the ball.", images, state)
print(out.valid_rows, out.actions["left_ee"]["position"][0])
~~~

[完整示例](docs/WALL_OSS_1_0.md#python-sdk)说明了状态单位、历史输入和 Wall-OSS-0.5 的返回格式。

### WALL-OSS-1.0 推理本体

v1.3.0 多本体包包含 **8 种推理配置、6 组归一化统计**。TeleTwin 与 Quanta X1 Pro 在夹爪类型相同时共用统计。Quanta X1 的 G、H 各有一组，AgileX 与 YAM 各有一组。

| Form 2 本体标识 | 观测 | 夹爪 |
| --- | --- | --- |
| `teletwin_desktop/gripper-g`, `teletwin_desktop/gripper-h` | 双臂 | G 或 H（弧度） |
| `quanta_x1_pro/gripper-g`, `quanta_x1_pro/gripper-h` | 双臂，可选全身 | G 或 H（弧度） |
| `quanta_x1/gripper-g`, `quanta_x1/gripper-h` | 双臂 | G 或 H（弧度） |
| `desktop_agilex/gripper` | 双臂 | 归一化 0–1 |
| `desktop_yam/gripper` | 双臂，抓取坐标系 | 归一化 0–1 |

G 夹爪输入范围为 0–1.526 rad。H 夹爪标称行程为 0–4.6 rad，5.5 rad 仅为校验上界。请遵循设备标定限位。通过 `embodiment=` 选择本体，并核对[握手信息与坐标系约定](docs/WALL_OSS_1_0.md#embodiment-selection)。

[LIBERO 单臂微调与闭环评测](docs/LIBERO_OSS10.md) 使用单独导出的 `libero_panda/gripper` 模型。基准成绩待完整训练与评测结束后补充。

## 使用 LeRobot 训练

WALL-OSS-1.0 正常训练结束后默认导出 `<output_dir>/final/`，可直接用于推理和评测。
续训请使用完整的 `step_XXXXXX` 目录。若要导出其他步数，执行
`python -m wall_x.trainer.oss10.export --step /path/to/run/step_002000`，
产物默认写入 `/path/to/run/inference/step_002000/`。可在训练 YAML 顶层设置
`auto_export_final`、`export_every_save` 和 `keep_last_checkpoints`，
详见[保存、导出与清理策略](docs/WALL_OSS_1_0.md#export-and-verification)。

若双臂 LeRobot 数据已按 20 Hz 同步，且使用[默认列名与单位](docs/WALL_OSS_1_0.md#automatic-dataset-preparation)，将下面的内容保存为 `train.yml`，即可单卡启动。全局 rank 0 自动生成或复用 `<output_dir>/data_cache`。使用 Hugging Face 数据集时，可将 `root` 替换为 `repo_id: 组织名/数据集名`。

~~~yaml
checkpoint_path: /path/to/wall-oss-1.0
output_dir: /path/to/new-run
dataset:
  root: /path/to/lerobot
num_training_steps: 1000
~~~

~~~bash
python -m wall_x.trainer.oss10.train --config train.yml
~~~

WALL-OSS-1.0 大数据集可从每卡 `micro_batch_size: 4`、梯度累积 1 步、4 个加载进程和开启梯度检查点开始。小数据集建议保留每卡 1 条样本的默认值。[单卡 A800 共享环境测试](docs/WALL_OSS_1_0.md#batching-and-throughput)启用了 CPU 卸载，吞吐从 0.154 提升至 0.365 样本/秒。请在目标集群上复测。

[多机启动](docs/CLUSTER.md#multi-node-wall-oss-10)时，每台机器执行一次下方命令。将主机名替换为节点 0 的可达地址，第二台机器设置 `NODE_RANK=1`。所有节点共用同一配置、缓存和输出目录。

~~~bash
NNODES=2 NODE_RANK=0 NPROC_PER_NODE=4 MASTER_ADDR=train-0.example.org MASTER_PORT=29501 \
  bash scripts/run_training_oss10.sh --config /shared/train.yml
~~~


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

WALL-OSS-1.0 请参阅 [LIBERO Panda 单臂微调、导出与闭环评测](docs/LIBERO_OSS10.md)。

Wall-OSS-0.5 沿用原有评测脚本。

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
  --uri ws://127.0.0.1:32195 \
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
