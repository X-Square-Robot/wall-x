"""Distribution boundaries for WALL-OSS-1.0 packages."""

import hashlib

import pytest
import torch
from safetensors.torch import save_file

from wall_x.inference.oss10 import bundle, openloop
from wall_x.inference.oss10.engine import OSS10Engine


def test_public_package(tmp_path, monkeypatch):
    root = tmp_path / "model"
    root.mkdir()
    weights = root / "model.safetensors"
    config = root / "config.yml"
    config.write_bytes(b"config")
    save_file({"tensor": torch.zeros(2)}, weights)

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    files = {p.name: digest(p) for p in (config, weights)}
    manifest = dict(format=2, model_id=bundle.MODEL_ID, step=17, files=files)
    path = root / "mot.json"
    path.write_bytes(bundle.encoded(manifest))
    pin = digest(path)
    bundle.verify_public(root)
    assert bundle.identity(root) == {
        "model_id": bundle.MODEL_ID,
        "checkpoint_step": 17,
        "manifest_sha256": pin,
    }

    for name in ("README.md", "LICENSE", "SHA256SUMS", ".gitattributes"):
        (tmp_path / name).write_text("hub")
    (tmp_path / ".cache").mkdir()
    (tmp_path / "fixtures/teletwin_desktop").mkdir(parents=True)
    bundle.verify_public(tmp_path)
    assert bundle.identity(tmp_path) == bundle.identity(root)
    config.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        bundle.verify_release(tmp_path)
    config.write_bytes(b"config")
    extra = root / "extra"
    extra.write_bytes(b"extra")
    with pytest.raises(ValueError, match="Unexpected public asset"):
        bundle.verify_public(root)
    with pytest.raises(ValueError, match="Unexpected public asset"):
        bundle.verify_release(tmp_path)
    extra.unlink()
    extra.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Unexpected public asset"):
        bundle.verify_public(root)
    with pytest.raises(ValueError, match="Unexpected public asset"):
        bundle.verify_release(tmp_path)
    extra.unlink()

    moved = tmp_path / "config.yml"
    config.rename(moved)
    config.symlink_to(moved)
    with pytest.raises(ValueError, match="Unexpected public asset"):
        bundle.verify_release(tmp_path)
    config.unlink()
    moved.rename(config)

    manifest["finetune_step"] = True
    path.write_bytes(bundle.encoded(manifest))
    with pytest.raises(ValueError, match="Invalid finetune_step"):
        bundle.read_manifest(root)

    manifest["finetune_step"] = 1
    for width in (2, 3):
        save_file({"tensor": torch.ones(width)}, weights)
        files[weights.name] = digest(weights)
        path.write_bytes(bundle.encoded(manifest))
        bundle.verify_public(root)
        assert bundle.identity(root)["manifest_sha256"] == digest(path) != pin

    files[config.name] = "0" * 64
    path.write_bytes(bundle.encoded(manifest))
    with pytest.raises(ValueError, match="checksum"):
        bundle.verify_public(root)


def test_reject_original_as_public(tmp_path, monkeypatch):
    (tmp_path / "mot.json").write_text('{"format":1}')
    with pytest.raises(ValueError, match="format 2"):
        bundle.verify_public(tmp_path)


@pytest.mark.parametrize("robot", ["desktop", "ex001"])
def test_handshake_for_public_base(robot, monkeypatch):
    engine = OSS10Engine.__new__(OSS10Engine)
    engine.robot_type = robot
    meta = engine.metadata
    meta["manifest_sha256"] = "e" * 64
    openloop.check_server(meta, robot_type=robot)
    tuned = dict(meta, finetune_step=1)
    openloop.check_server(tuned, robot_type=robot)
    monkeypatch.setattr(openloop, "identity", lambda _: {})
    with pytest.raises(ValueError, match="finetune_step"):
        openloop.check_server(tuned, package="base", robot_type=robot)
    monkeypatch.setattr(openloop, "identity", lambda _: {"finetune_step": 1})
    openloop.check_server(tuned, package="tuned", robot_type=robot)


@pytest.mark.parametrize(
    "name", ["../bad", "/abs", "stats/../bad", "stats//bad", "mot.json", "C:/bad"]
)
def test_release_path_escape(tmp_path, name):
    manifest = dict(
        format=2,
        model_id="custom",
        step=0,
        files={"model.safetensors": "a" * 64, name: "b" * 64},
    )
    (tmp_path / "mot.json").write_bytes(bundle.encoded(manifest))
    with pytest.raises(ValueError, match="path"):
        bundle.read_manifest(tmp_path)


def test_reexport_requires_direct_parent(tmp_path, monkeypatch):
    from wall_x.trainer.oss10 import export as exporter

    root = tmp_path / "parent"
    root.mkdir()
    state = {"weight": torch.ones(1)}
    save_file(state, root / "model.safetensors")
    manifest = dict(
        format=2,
        model_id="variant",
        step=7,
        finetune_step=4,
        files=exporter.asset_hashes(root),
    )
    (root / "mot.json").write_bytes(bundle.encoded(manifest))
    cfg = {"base_manifest_sha256": "0" * 64}
    trainer = dict(step=2, contract=dict(config=cfg))
    monkeypatch.setattr(
        exporter, "verified_training_step", lambda *a: (trainer, None, None)
    )
    monkeypatch.setattr(exporter, "load_normalizer", lambda path: None)
    monkeypatch.setattr(exporter, "snapshot", lambda n: {})
    monkeypatch.setattr(exporter, "read_model", lambda *a: state)
    monkeypatch.setattr(exporter, "canonicalize", lambda s, b: s)
    monkeypatch.setattr(
        exporter,
        "write_desktop_weights",
        lambda s, p, k: save_file(s, p / "model.safetensors"),
    )
    child = tmp_path / "child"
    with pytest.raises(ValueError, match="expected release"):
        exporter.export(root, tmp_path, child)
    cfg["base_manifest_sha256"] = bundle.identity(root)["manifest_sha256"]
    exporter.export(root, tmp_path, child)
    bundle.verify_release(child)
    assert bundle.identity(child)["finetune_step"] == 2
    assert bundle.identity(child)["checkpoint_step"] == 7
    assert bundle.identity(child)["trained_max_inference_delay"] == 0
    trainer["trained_max_inference_delay"] = 3
    exporter.export(root, tmp_path, tmp_path / "with_rtc")
    assert bundle.identity(tmp_path / "with_rtc")["trained_max_inference_delay"] == 3


def test_custom_stat_paths_and_snapshot(tmp_path, monkeypatch):
    import numpy as np
    import yaml

    from wall_x.trainer.dual_head import normalization as norm
    from wall_x.trainer.oss10.export import asset_hashes

    root = tmp_path / "stats"
    root.mkdir()
    for name in ("custom", "master", "history", "tail"):
        (root / (name + ".json")).write_text("{}")
    save_file({"weight": torch.zeros(1)}, tmp_path / "model.safetensors")
    recipe = dict(
        stats_file="stats/custom.json", smooth_passes=3, norm_floor={"pos": 0.03}
    )
    data = dict(
        dataset=dict(processors=dict(action=dict(params=dict(cerebellum=recipe))))
    )
    (tmp_path / "data_config.yml").write_text(yaml.safe_dump(data))
    (tmp_path / "mot.json").write_bytes(
        bundle.encoded(
            dict(format=2, model_id="custom", step=43, files=asset_hashes(tmp_path))
        )
    )

    class Stats:
        full = np.arange(-4, 33)
        S_lo = M_lo = G_lo = np.zeros(20)
        S_span = M_span = G_span = np.ones(20)

        def state_dict(self):
            return {"S_lo": self.S_lo}

    class Sampler:
        def __init__(self, config):
            assert config["smooth_passes"] == 3 and config["norm_floor"]["pos"] == 0.03
            assert config["stats_file"] == str(root / "custom.json")

        def normalizer_for(self, *args):
            return Stats()

    monkeypatch.setattr(norm, "MasterStatsNormalizer", Stats)
    monkeypatch.setattr(norm, "PhysicalDynamicsSampler", Sampler)
    result = norm.snapshot(norm.load_normalizer(tmp_path))
    assert result["sha256"]["stats/custom.json"] == bundle.sha256(root / "custom.json")
    assert result["state"]["S_lo"] == [0] * 20


def test_root_hub_metadata_allowed_without_weakening_checks(tmp_path):
    """Hub repositories may store mot.json at the repo root alongside README/.gitattributes."""
    from safetensors.torch import save_file

    weights = tmp_path / "model.safetensors"
    save_file({"weight": torch.zeros(1)}, str(weights))
    config = tmp_path / "config.yml"
    config.write_bytes(b"config")
    manifest = {
        "format": 2,
        "model_id": bundle.MODEL_ID,
        "step": 100000,
        "files": {
            "config.yml": bundle.sha256(config),
            "model.safetensors": bundle.sha256(weights),
        },
    }
    (tmp_path / "mot.json").write_bytes(bundle.encoded(manifest))
    (tmp_path / "README.md").write_text("# WALL-OSS-1.0-Nano\n")
    (tmp_path / ".gitattributes").write_text("*.safetensors filter=lfs\n")
    (tmp_path / "LICENSE").write_text("Apache-2.0\n")
    (tmp_path / "SHA256SUMS").write_text("dummy\n")
    cache = tmp_path / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)
    (cache / "model.safetensors.metadata").write_text("ok")

    bundle.verify_release(tmp_path)
    assert bundle.identity(tmp_path)["model_id"] == bundle.MODEL_ID

    # Symlinked metadata and unknown files must still fail strictly.
    outside = tmp_path.parent / "outside_readme.md"
    outside.write_text("outside")
    (tmp_path / "README.md").unlink()
    (tmp_path / "README.md").symlink_to(outside)
    with pytest.raises(ValueError, match="Unexpected public asset"):
        bundle.verify_release(tmp_path)
    (tmp_path / "README.md").unlink()
    (tmp_path / "README.md").write_text("# WALL-OSS-1.0-Nano\n")

    stray = tmp_path / "extra.py"
    stray.write_text("print(1)")
    with pytest.raises(ValueError, match="Unexpected public asset"):
        bundle.verify_release(tmp_path)
