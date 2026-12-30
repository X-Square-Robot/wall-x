import os
from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent
OPS_DIR = Path("wall_x") / "model" / "core" / "ops"
CSRC_DIR = OPS_DIR / "csrc"

PUBLIC_SCRIPTS = [
    "scripts/eval_libero_oss10.py",
    "scripts/wall_oss10_client_example.py",
    "scripts/make_synthetic_lerobot_example.py",
    "scripts/check_mot2612_numerics.py",
    "scripts/check_mot2612_export.py",
    "scripts/run_training_mot2612.sh",
    "scripts/compute_norm_stats.py",
    "scripts/draw_openloop_plot.py",
    "scripts/fake_inference.py",
    "scripts/infer_libero.py",
    "scripts/merge_sharded_weights.py",
    "scripts/merge_tokenizer.py",
    "scripts/run_libero.sh",
    "scripts/run_serving.sh",
]


def read_readme() -> str:
    readme = ROOT / "README.md"
    return readme.read_text(encoding="utf-8") if readme.exists() else ""


def build_ext_modules():
    from torch.utils.cpp_extension import CUDAExtension

    binding = CSRC_DIR / "binding.cu"
    if not (ROOT / binding).exists():
        raise RuntimeError(
            "CUDA operator sources are missing. The OSS export must include "
            "wall_x/model/core/ops/csrc/binding.cu."
        )

    cuda_sources = [binding] + sorted(
        path for path in (ROOT / CSRC_DIR).rglob("*.cu") if path.name != "binding.cu"
    )
    cuda_sources = [
        path if path == binding else path.relative_to(ROOT) for path in cuda_sources
    ]

    return [
        CUDAExtension(
            name="wall_x.model.core.ops._cuda_ext_bin",
            sources=[str(path) for path in cuda_sources],
            include_dirs=[str(CSRC_DIR), str(CSRC_DIR / "common")],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "--use_fast_math", "-std=c++17"],
            },
        )
    ]


# Preserve the upstream default. The Qwen3.5 PyTorch/FLA path can opt out of
# unrelated CUDA extensions, including when building on a CPU-only host.
build_cuda = os.environ.get("WALLX_BUILD_CUDA", "1")
if build_cuda not in {"0", "1"}:
    raise ValueError("WALLX_BUILD_CUDA must be 0 or 1")
extensions, commands = [], {}
if build_cuda == "1":
    from torch.utils.cpp_extension import BuildExtension

    extensions = build_ext_modules()
    commands = {"build_ext": BuildExtension.with_options(use_ninja=True)}

release_data = [
    (
        "share/wall_x/workspace/example/lerobot",
        [
            "workspace/example/lerobot/wall_oss05_dualarm_smoke.yml",
            "workspace/example/lerobot/qwen2_5_lerobot_template.yml",
        ],
    ),
    (
        "share/wall_x/workspace/models_config",
        ["workspace/models_config/qwen2_5_moe_flash.json"],
    ),
    (
        "share/wall_x/workspace/example",
        [
            "workspace/example/mot2612_teletwin_desktop_lerobot.yml",
            "workspace/example/mot2612_quanta_x1_pro_lerobot.yml",
            "workspace/example/mot2612_libero_panda_lerobot.yml",
        ],
    ),
    (
        "share/wall_x/docs",
        [
            "docs/LIBERO_OSS10.md",
            "docs/MOT2612.md",
            "docs/CLUSTER.md",
            "docs/MODEL_CARD_WALL_OSS_1_0.md",
        ],
    ),
    ("share/wall_x/scripts", ["scripts/README.md"]),
    ("share/wall_x/workspace", ["workspace/README.md"]),
    (
        "share/wall_x/workspace/rtx5090",
        ["workspace/rtx5090/README.md", "workspace/rtx5090/DEPLOY.md"],
    ),
    (
        "share/wall_x",
        [
            "README.md",
            "README.zh-CN.md",
            "requirements.txt",
            "requirements-oss05-training.txt",
            "requirements-mot2612.txt",
            "requirements-mot2612-training.txt",
            "requirements-mot2612-wandb.txt",
            "THIRD_PARTY_NOTICES.md",
        ],
    ),
]

setup(
    name="wall_x",
    version="1.2.0",
    description="Training and inference code for WALL open-source embodied models.",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    author="X-Square Robot",
    url="https://github.com/X-Square-Robot/wall-x",
    python_requires=">=3.10",
    packages=find_packages(exclude=("tests", "tests.*")),
    package_data={
        "wall_x.embodiments": ["profiles/*.yaml"],
        "wall_x.inference.dual_head": ["fla_configs/*.json"],
    },
    scripts=PUBLIC_SCRIPTS,
    data_files=release_data,
    ext_modules=extensions,
    cmdclass=commands,
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
