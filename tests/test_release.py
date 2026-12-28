"""Verify both distributions without importing the model or a GPU dependency."""

import os
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest


def test_distribution_contains_public_assets_only():
    dist = os.environ.get("WALLX_RELEASE_DIST")
    if not dist:
        pytest.skip("Set WALLX_RELEASE_DIST to a built sdist/wheel directory")
    dist = Path(dist)
    (sdist,) = dist.glob("*.tar.gz")
    (wheel,) = dist.glob("*.whl")
    with tarfile.open(sdist) as archive:
        source_names = archive.getnames()
        assert any(n.endswith("/scripts/install_gpu.sh") for n in source_names)
        assert any(n.endswith("/scripts/fetch_causal_wheel.py") for n in source_names)
    with zipfile.ZipFile(wheel) as archive:
        wheel_names = archive.namelist()
        (metadata,) = (n for n in wheel_names if n.endswith(".dist-info/METADATA"))
        assert b"Version: 1.2.0" in archive.read(metadata).splitlines()
    for names in (source_names, wheel_names):
        assert not any("tr072" in n.lower() or "180k" in n.lower() for n in names)
        for suffix in (
            "wall_x/model/qact/qwen2_5/modeling_qwen2_5_vl.py",
            "wall_x/model/qact/qwen3_5/runtime/action/layout.py",
            "wall_x/inference/routing.py",
            "wall_x/inference/mot2612/bundle.py",
            "wall_x/trainer/mot2612/release.py",
            "wall_x/inference/mot2612/engine.py",
            "wall_x/inference/mot2612/form2.py",
            "wall_x/inference/mot2612/openloop.py",
            "check_mot2612_numerics.py",
            "docs/MOT2612.md",
            "docs/CLUSTER.md",
            "wall_x/trainer/export_oss05.py",
            "wall_x/inference/dual_head/engine.py",
            "wall_x/inference/dual_head/fla_configs/l2norm_fwd_kernel.json",
            "wall_x/trainer/mot2612/train.py",
            "wall_x/trainer/mot2612/samples.py",
            "wall_x/trainer/mot2612/export.py",
            "workspace/example/mot2612_lerobot.yml",
            "workspace/example/mot2612_ex001_lerobot.yml",
            "wall_x/trainer/mot2612/launch.py",
            "wall_x/trainer/fsdp_trainer/train_fsdp.py",
            "wall_x/trainer/scheduler/scheduler.py",
            "workspace/example/lerobot/wall_oss05_dualarm_smoke.yml",
            "requirements-mot2612-training.txt",
            "requirements-mot2612-wandb.txt",
            "wall_x/trainer/mot2612/tracking.py",
            "requirements-oss05-training.txt",
            "wall_x/inference/dual_head/fla_configs/chunk_fwd_kernel_o.json",
            "requirements-mot2612.txt",
            "THIRD_PARTY_NOTICES.md",
            "run_serving.sh",
            "run_training_mot2612.sh",
            "check_mot2612_export.py",
            "draw_openloop_plot.py",
        ):
            assert any(n.endswith(suffix) for n in names), suffix
        assert not any(
            "inference/qwen35/" in n
            or "docs/qwen35/" in n
            or n.endswith(("qwen35_posttrain.yml", "run_qwen35_training.sh"))
            for n in names
        )
        assert not any(
            n.endswith((".local.yml", ".safetensors", ".pth", ".mp4")) for n in names
        )


def test_release_tree_has_no_machine_specific_paths():
    import re

    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        pytest.skip("Only run the tracked-file scan in a checkout")
    names = (
        subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
        .decode()
        .split("\0")
    )
    forbidden = re.compile(
        rb"/mnt/(?:cpfs|nas)/|/[U]sers/[^/ \n]+/|XRZM\d{2}[A-Z]{2}\d{10}|\.plat\.x2robot\.com|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"
    )
    for name in names:
        path = root / name
        if name and path.suffix.lower() in {
            ".py",
            ".sh",
            ".md",
            ".txt",
            ".yml",
            ".yaml",
            ".json",
            ".example",
            ".toml",
            ".cu",
            ".cuh",
        }:
            assert not forbidden.search(path.read_bytes()), name


def test_causal_download_is_verified(tmp_path, monkeypatch):
    import hashlib
    import io
    import runpy

    helper = Path(__file__).resolve().parents[1] / "scripts/fetch_causal_wheel.py"
    fetch = runpy.run_path(str(helper))["fetch"]
    monkeypatch.setitem(
        fetch.__globals__, "urlopen", lambda *args, **kwargs: io.BytesIO(b"wheel")
    )
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(tmp_path)
    assert not list(tmp_path.iterdir())
    monkeypatch.setitem(
        fetch.__globals__, "SHA256", hashlib.sha256(b"wheel").hexdigest()
    )
    target = fetch(tmp_path)
    assert target.read_bytes() == b"wheel"
    assert "+" not in target.name


def test_wandb_is_an_optional_training_dependency():
    root = Path(__file__).resolve().parents[1]
    for name in ("requirements-mot2612.txt", "requirements-mot2612-training.txt"):
        assert "wandb" not in (root / name).read_text().lower()
    optional = root / "requirements-mot2612-wandb.txt"
    assert optional.read_text().strip() == "wandb==0.24.2"


def test_oss10_and_mot2612_use_same_installer(tmp_path):
    # Stub both tools so the CPU test never installs packages or requires CUDA.
    script = Path(__file__).resolve().parents[1] / "scripts/install_gpu.sh"
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, body in {
        "nvcc": "echo 'release 12.8,'",
        "python": 'echo "$WALLX_BUILD_CUDA $*"',
    }.items():
        tool = tools / name
        tool.write_text(f"#!/bin/sh\n{body}\n")
        tool.chmod(0o755)
    env = {
        "PATH": f"{tools}:/usr/bin:/bin",
        "CUDA_HOME": str(tmp_path),
        "TORCH_CUDA_ARCH_LIST": "8.0",
        "PIP_NO_INDEX": "1",
    }

    def commands(target):
        return subprocess.check_output(
            ["bash", str(script), target], text=True, env=env
        )

    public = commands("oss10")
    assert (
        "0 -m pip install --no-build-isolation -r requirements-mot2612-training.txt"
        in public
    )
    assert public == commands("mot2612").replace("mot2612\n", "oss10\n")
    assert (
        "1 -m pip install --no-build-isolation -r requirements-oss05-training.txt"
        in commands("oss05")
    )
