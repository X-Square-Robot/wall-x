"""Verify both distributions without importing the model or a GPU dependency."""

import os
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

_FORBIDDEN = re.compile(
    rb"weights_only\s*=\s*false\b|"
    rb"2610-"
    rb"dualhead-v2|"
    rb"x2robot_"
    rb"dataset_v2|"
    rb"mot"
    rb"2612|"
    rb"2612-"
    rb"mot|"
    rb"tr0"
    rb"72|gitlab\.x2robot\.com|\.plat\.x2robot\.com"
    rb"|/mnt/(?:cpfs|nas)/|/[U]sers/[^/ \n]+/|XRZM\d{2}[A-Z]{2}\d{10}"
    rb"|-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
    rb"""|\btrust_remote_code["']?\s*[:=]\s*true\b""",
    re.IGNORECASE,
)


def _check_public_file(name, data):
    # Do not include a potentially sensitive match in CI output.
    if (
        name.startswith("wall_x/")
        and name.endswith(".py")
        and re.search(rb"(?i)(?<![a-f0-9])[a-f0-9]{64}(?![a-f0-9])", data)
    ):
        pytest.fail(f"Embedded SHA-256 in {name}", pytrace=False)
    if _FORBIDDEN.search(name.encode()) or _FORBIDDEN.search(data):
        pytest.fail(f"Disallowed release content in {name}", pytrace=False)


@pytest.mark.parametrize(
    "example",
    [
        b"weights_only=" b"False",
        b"2610-" b"dualhead-v2",
        b"x2robot_" b"dataset_v2",
        b"MoT" b"2612",
        b"2612-" b"mot",
        b"TR0" b"72",
        b"gitlab." b"x2robot.com",
        b"/mnt/" b"nas/private",
        b"/mnt/" b"cpfs/private",
        b"-----BEGIN " b"OPENSSH PRIVATE KEY-----",
        b"trust_remote_code=" b"True",
        b'"trust_remote_code": ' b"true",
    ],
)
def test_release_scan_rejects_private_or_unsafe_content(example):
    with pytest.raises(pytest.fail.Exception):
        _check_public_file("example", example)


def test_distribution_contains_public_assets_only(tmp_path):
    dist = os.environ.get("WALLX_RELEASE_DIST")
    if not dist:
        pytest.skip("Set WALLX_RELEASE_DIST to a built sdist/wheel directory")
    dist = Path(dist)
    (sdist,) = dist.glob("*.tar.gz")
    (wheel,) = dist.glob("*.whl")
    with tarfile.open(sdist) as archive:
        source_names = archive.getnames()
        for member in archive.getmembers():
            if member.isfile():
                _check_public_file(member.name, archive.extractfile(member).read())
            else:
                _check_public_file(member.name, member.linkname.encode())
        assert any(n.endswith("/scripts/install_gpu.sh") for n in source_names)
        assert any(n.endswith("/scripts/fetch_causal_wheel.py") for n in source_names)
    with zipfile.ZipFile(wheel) as archive:
        wheel_names = archive.namelist()
        for member in archive.infolist():
            _check_public_file(member.filename, archive.read(member))
        for script in (
            "wall_oss10_client_example.py",
            "make_synthetic_lerobot_example.py",
        ):
            (entry,) = (
                name for name in wheel_names if name.endswith(".data/scripts/" + script)
            )
            tool = tmp_path / script
            tool.write_bytes(archive.read(entry))
            help_text = subprocess.check_output(
                [sys.executable, "-I", "-S", str(tool), "--help"],
                cwd=tmp_path,
                text=True,
            )
            assert "--robot-type" in help_text
            assert "teletwin_desktop" in help_text and "quanta_x1_pro" in help_text
            assert not re.search(r"\b(desktop|ex001)\b", help_text, re.I)
        (metadata,) = (n for n in wheel_names if n.endswith(".dist-info/METADATA"))
        assert b"Version: 1.3.0" in archive.read(metadata).splitlines()
    for names in (source_names, wheel_names):
        assert not any("180k" in n.lower() for n in names)
        for suffix in (
            "wall_x/model/qact/qwen2_5/modeling_qwen2_5_vl.py",
            "wall_x/model/qact/qwen3_5/runtime/action/layout.py",
            "wall_x/robot_types.py",
            "wall_x/api/policy.py",
            "wall_x/embodiments/profiles/teletwin_desktop.yaml",
            "wall_x/embodiments/profiles/quanta_x1_pro.yaml",
            "wall_x/inference/routing.py",
            "wall_x/inference/oss10/bundle.py",
            "wall_x/inference/oss10/engine.py",
            "wall_x/inference/oss10/form2.py",
            "wall_x/inference/oss10/openloop.py",
            "check_oss10_numerics.py",
            "docs/WALL_OSS_1_0.md",
            "docs/LIBERO_OSS10.md",
            "wall_x/embodiments/profiles/desktop_agilex.yaml",
            "wall_x/embodiments/profiles/desktop_yam.yaml",
            "wall_x/embodiments/profiles/libero_panda.yaml",
            "wall_x/embodiments/profiles/quanta_x1.yaml",
            "wall_x/embodiments/profiles/quanta_x1_h.yaml",
            "wall_x/embodiments/profiles/quanta_x1_pro_h.yaml",
            "wall_x/embodiments/profiles/teletwin_desktop_h.yaml",
            "wall_x/inference/oss10/panda.py",
            "wall_x/trainer/oss10/panda.py",
            "workspace/example/oss10_libero_panda_lerobot.yml",
            "eval_libero_oss10.py",
            "docs/MODEL_CARD_WALL_OSS_1_0.md",
            "wall_oss10_client_example.py",
            "make_synthetic_lerobot_example.py",
            "scripts/README.md",
            "workspace/README.md",
            "workspace/rtx5090/DEPLOY.md",
            "workspace/rtx5090/README.md",
            "README.zh-CN.md",
            "docs/CLUSTER.md",
            "wall_x/trainer/export_oss05.py",
            "wall_x/inference/dual_head/engine.py",
            "wall_x/inference/dual_head/fla_configs/l2norm_fwd_kernel.json",
            "wall_x/trainer/oss10/train.py",
            "wall_x/trainer/oss10/samples.py",
            "wall_x/trainer/oss10/export.py",
            "workspace/example/oss10_teletwin_desktop_lerobot.yml",
            "workspace/example/oss10_quanta_x1_pro_lerobot.yml",
            "wall_x/trainer/oss10/launch.py",
            "wall_x/trainer/fsdp_trainer/train_fsdp.py",
            "wall_x/trainer/scheduler/scheduler.py",
            "workspace/example/lerobot/wall_oss05_dualarm_smoke.yml",
            "requirements-oss10-training.txt",
            "requirements-oss10-wandb.txt",
            "wall_x/trainer/oss10/tracking.py",
            "requirements-oss05-training.txt",
            "wall_x/inference/dual_head/fla_configs/chunk_fwd_kernel_o.json",
            "requirements-oss10.txt",
            "THIRD_PARTY_NOTICES.md",
            "run_serving.sh",
            "run_training_oss10.sh",
            "check_oss10_export.py",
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
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        pytest.skip("Only run the tracked-file scan in a checkout")
    names = (
        subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
        .decode()
        .split("\0")
    )
    for name in filter(None, names):
        path = root / name
        data = os.readlink(path).encode() if path.is_symlink() else path.read_bytes()
        _check_public_file(name, data)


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


def test_hub_card_and_entry_points():
    import yaml

    root = Path(__file__).resolve().parents[1]
    card = (root / "docs/MODEL_CARD_WALL_OSS_1_0.md").read_text()
    start, header, body = card.split("---\n", 2)
    assert not start
    assert "robotics" in yaml.safe_load(header)["tags"]
    for doc in (
        body,
        (root / "README.md").read_text(),
        (root / "README.zh-CN.md").read_text(),
    ):
        assert "WALL-OSS-1.0" in doc
        assert "x-square-robot/wall-oss-1.0-nano" in doc
        assert "model_id=wall-oss-1.0" in doc
        for name in ("teletwin_desktop", "quanta_x1_pro", "quanta_x1"):
            for gripper in ("g", "h"):
                assert f"{name}/gripper-{gripper}" in doc
        for name in ("desktop_agilex", "desktop_yam", "libero_panda"):
            assert f"{name}/gripper" in doc
        quickstart = doc.split("~~~python\n", 1)[1].split("~~~", 1)[0]
        assert len(quickstart.splitlines()) == 10
        compile(quickstart, "<quickstart>", "exec")
        assert "teletwin_desktop" in doc and "quanta_x1_pro" in doc
        assert not re.search(r"\b(desktop|ex001)\b", doc, re.I)
    for script in re.findall(r"(?:bash|python) (scripts/[\w.]+)", body):
        assert (root / script).is_file()


def test_wandb_is_an_optional_training_dependency():
    root = Path(__file__).resolve().parents[1]
    for name in ("requirements-oss10.txt", "requirements-oss10-training.txt"):
        assert "wandb" not in (root / name).read_text().lower()
    optional = root / "requirements-oss10-wandb.txt"
    assert optional.read_text().strip() == "wandb==0.24.2"


def test_installer_selects_model_dependencies(tmp_path):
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
        "0 -m pip install --no-build-isolation -r requirements-oss10-training.txt"
        in public
    )
    assert (
        "1 -m pip install --no-build-isolation -r requirements-oss05-training.txt"
        in commands("oss05")
    )


def test_install_overrides_and_source_fallback(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/install_gpu.sh"
    tool = tmp_path / "python"
    tool.write_text(
        """#!/bin/bash
echo "$*"
if [[ "$1" == scripts/fetch_causal_wheel.py ]]; then
  [[ "$2" == --compatible ]] && exit 1
  exit 2
fi
if [[ "$4" == --no-build-isolation && "$5" == -r ]]; then
  cat "$(dirname "$6")"/requirements*.txt
fi
"""
    )
    tool.chmod(0o755)
    env = dict(
        PATH=f"{tmp_path}:/usr/bin:/bin",
        WALLX_SKIP_ENV_CHECK="1",
        TORCH_CUDA_ARCH_LIST="8.0",
        TORCH_INDEX_URL="https://example.org/pytorch",
        TORCH_VERSION="2.9.0",
        TORCHVISION_VERSION="0.24.0",
        TORCHAUDIO_VERSION="2.9.0",
    )
    output = subprocess.check_output(["bash", str(script), "oss10"], env=env, text=True)
    assert "https://example.org/pytorch torch==2.9.0 torchvision==0.24.0" in output
    assert "causal-conv1d==" in output and "torch==2.10.0" not in output
    assert "torchaudio==2.9.0" in subprocess.check_output(
        ["bash", str(script), "oss05"], env=env, text=True
    )
