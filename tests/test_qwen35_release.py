"""Public release contracts; no GPUs, model weights or private datasets required."""

import json
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def command(name, *args, env=None):
    return subprocess.run(
        [sys.executable, str(SCRIPTS / name), *map(str, args)],
        capture_output=True,
        text=True,
        env=env,
    )


def fake_bundle(root):
    root.mkdir()
    for name in (
        "config.yml",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "normalizer_action.pth",
        "normalizer_propri.pth",
    ):
        (root / name).write_text("{}")
    (root / "config.json").write_text('{"model_type": "qwen3_5"}')
    return root


def test_config_generator_resolves_paths_and_keeps_wandb_opt_in(tmp_path):
    checkpoint = fake_bundle(tmp_path / "checkpoint with spaces")
    dataset = tmp_path / "data with spaces"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text("{}")
    output = tmp_path / "train.yml"
    args = (
        "--checkpoint-path",
        checkpoint,
        "--dataset-root",
        dataset,
        "--save-path",
        tmp_path / "output",
        "--output",
        output,
        "--instruction",
        "Pick up the object.",
    )
    result = command("prepare_qwen35_2606_config.py", *args)
    assert result.returncode == 0, result.stderr
    config = yaml.safe_load(output.read_text())
    assert config["model"]["pretrained_path"] == str(checkpoint / "model.safetensors")
    assert config["data"]["lerobot_config"]["sources"] == [{"root": str(dataset)}]
    assert Path(config["data"]["norm_stats_path"]).is_file()
    assert config["logging"]["use_wandb"] is False
    assert config["logging"]["log_entity"] is None
    assert sum(config["task"]["dof_config"].values()) == 26
    before = output.read_bytes()
    duplicate = command("prepare_qwen35_2606_config.py", *args)
    assert duplicate.returncode != 0
    assert output.read_bytes() == before
    output.unlink()
    result = command(
        "prepare_qwen35_2606_config.py",
        *args,
        "--wandb-project",
        "test_project",
        "--wandb-entity",
        "test_entity",
    )
    assert result.returncode == 0, result.stderr
    config = yaml.safe_load(output.read_text())
    assert config["logging"]["use_wandb"] is True
    assert config["logging"]["log_project"] == "test_project"


def test_missing_inputs_do_not_create_config(tmp_path):
    result = command(
        "prepare_qwen35_2606_config.py",
        "--checkpoint-path",
        tmp_path / "absent",
        "--dataset-root",
        tmp_path,
        "--save-path",
        tmp_path / "out",
        "--output",
        tmp_path / "train.yml",
        "--instruction",
        "Pick.",
    )
    assert result.returncode != 0
    assert not (tmp_path / "train.yml").exists()


def launcher_env():
    env = dict(os.environ)
    for key in (
        "NNODES",
        "NODE_RANK",
        "WORLD_SIZE",
        "RANK",
        "LOCAL_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
        "NPROC_PER_NODE",
    ):
        env.pop(key, None)
    return env


def test_launcher_maps_dlc_nodes_and_preserves_argument_boundaries(tmp_path):
    config = tmp_path / "config with spaces.yml"
    config.write_text("{}")
    capture = tmp_path / "arguments.json"
    fake_python = tmp_path / "python"
    fake_python.write_text(
        f"#!{sys.executable}\nimport json,sys\n"
        f"open({str(capture)!r},'w').write(json.dumps(sys.argv[1:]))\n"
    )
    fake_python.chmod(0o755)
    env = launcher_env()
    env.update(
        WORLD_SIZE="3",
        RANK="2",
        MASTER_ADDR="master.example",
        MASTER_PORT="43889",
        NPROC_PER_NODE="8",
        PYTHON=str(fake_python),
    )
    result = subprocess.run(
        [
            "bash",
            str(SCRIPTS / "run_qwen35_training.sh"),
            "--dlc",
            "--config",
            str(config),
            "--",
            "--wandb_offline",
            "true",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    args = json.loads(capture.read_text())
    assert "--nnodes=3" in args and "--nproc_per_node=8" in args
    assert "--node_rank=2" in args
    assert args[args.index("--config") + 1] == str(config)
    assert args[-2:] == ["--wandb_offline", "true"]


@pytest.mark.parametrize(
    "updates",
    [
        {},
        {
            "WORLD_SIZE": "3",
            "RANK": "3",
            "MASTER_ADDR": "master",
            "MASTER_PORT": "43889",
        },
        {
            "WORLD_SIZE": "3",
            "RANK": "1",
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": "43889",
        },
        {
            "WORLD_SIZE": "3",
            "RANK": "1",
            "MASTER_ADDR": "master",
            "MASTER_PORT": "99999",
        },
    ],
)
def test_launcher_rejects_incomplete_or_invalid_dlc_environment(tmp_path, updates):
    config = tmp_path / "config.yml"
    config.write_text("{}")
    env = launcher_env()
    env.update(updates)
    result = subprocess.run(
        [
            "bash",
            str(SCRIPTS / "run_qwen35_training.sh"),
            "--dlc",
            "--config",
            str(config),
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0


def test_single_node_dry_run_does_not_launch_python(tmp_path):
    config = tmp_path / "config.yml"
    config.write_text("{}")
    env = launcher_env()
    env.update(PYTHON="/not/a/python", NPROC_PER_NODE="1")
    result = subprocess.run(
        [
            "bash",
            str(SCRIPTS / "run_qwen35_training.sh"),
            "--config",
            str(config),
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--nnodes=1" in result.stdout


def test_bundle_hash_roundtrip_detects_corruption_and_missing_assets(tmp_path):
    root = fake_bundle(tmp_path / "model")
    manifest = tmp_path / "manifest.json"
    result = command(
        "check_qwen35_release.py",
        "--checkpoint-path",
        root,
        "--write-manifest",
        manifest,
        "--code-revision",
        "test",
    )
    assert result.returncode == 0, result.stderr
    verify = ("--checkpoint-path", root, "--verify-manifest", manifest)
    assert command("check_qwen35_release.py", *verify).returncode == 0
    (root / "model.safetensors").write_text("changed")
    result = command("check_qwen35_release.py", *verify)
    assert result.returncode != 0 and "Checksum mismatch" in result.stderr
    (root / "normalizer_action.pth").unlink()
    assert command("check_qwen35_release.py", "--checkpoint-path", root).returncode != 0


def test_public_bundle_rejects_symlinks_and_private_metadata(tmp_path):
    root = fake_bundle(tmp_path / "model")
    (root / "README.md").write_text("Model card")
    (root / "LICENSE").write_text("Model license")
    result = command("check_qwen35_release.py", "--checkpoint-path", root, "--public")
    assert result.returncode == 0, result.stderr
    (root / "config.yml").write_text("path: /mnt/cpfs/private/example\n")
    result = command("check_qwen35_release.py", "--checkpoint-path", root, "--public")
    assert result.returncode != 0 and "internal path" in result.stderr
    (root / "config.yml").write_text("{}")
    (root / "model.safetensors").unlink()
    (root / "model.safetensors").symlink_to(root / "config.json")
    result = command("check_qwen35_release.py", "--checkpoint-path", root, "--public")
    assert result.returncode != 0 and "symlinks" in result.stderr


def test_manifest_cannot_reference_paths_outside_bundle(tmp_path):
    root = fake_bundle(tmp_path / "model")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {"schema_version": 1, "files": {"../outside": {"bytes": 1, "sha256": "x"}}}
        )
    )
    result = command(
        "check_qwen35_release.py",
        "--checkpoint-path",
        root,
        "--verify-manifest",
        manifest,
    )
    assert result.returncode != 0 and "inventory" in result.stderr


def test_distribution_contains_public_assets_only():
    dist = os.environ.get("WALLX_RELEASE_DIST")
    if not dist:
        pytest.skip("Set WALLX_RELEASE_DIST to a built sdist/wheel directory")
    dist = Path(dist)
    sdists, wheels = list(dist.glob("*.tar.gz")), list(dist.glob("*.whl"))
    assert len(sdists) == len(wheels) == 1
    with tarfile.open(sdists[0]) as archive:
        source_names = archive.getnames()
    with zipfile.ZipFile(wheels[0]) as archive:
        wheel_names = archive.namelist()
    for names in (source_names, wheel_names):
        for suffix in (
            "train_configs/qwen35_2606_posttrain.yml",
            "train_configs/assets/2606_ex_normal.json",
            "docs/qwen35_2606/ENVIRONMENT.md",
            "docs/qwen35_2606/RELEASE.md",
            "requirements-qwen35-training.txt",
            "THIRD_PARTY_NOTICES.md",
            "run_qwen35_training.sh",
            "prepare_qwen35_2606_config.py",
            "check_qwen35_release.py",
        ):
            assert any(n.endswith(suffix) for n in names), suffix
        assert not any("place_balls_tube_2606_" in n for n in names)
        assert not any(n.endswith((".safetensors", ".pth", ".mp4")) for n in names)
