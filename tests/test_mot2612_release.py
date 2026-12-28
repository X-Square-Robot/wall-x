"""Distribution boundaries for the two supported MoT embodiments."""

import hashlib

import pytest
import torch
from safetensors.torch import save_file

from wall_x.inference.mot2612 import bundle, openloop
from wall_x.inference.mot2612.engine import MoT2612Engine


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
    manifest = dict(format=2, model_id=bundle.MODEL_ID, step=bundle.STEP, files=files)
    path = root / "mot.json"
    path.write_bytes(bundle.encoded(manifest))
    pin = digest(path)
    monkeypatch.setattr(bundle, "PUBLIC_MANIFEST_SHA256", pin)
    monkeypatch.setattr(bundle, "PUBLIC_WEIGHTS_SHA256", digest(weights))
    monkeypatch.setattr(bundle, "PUBLIC_SCHEMA_SHA256", bundle.schema_digest(weights))
    bundle.verify_public(root)
    assert bundle.identity(root) == {"manifest_sha256": pin}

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
    with pytest.raises(ValueError, match="Invalid fine-tuning manifest"):
        bundle.read_manifest(root)

    manifest["finetune_step"] = 1
    for width in (2, 3):
        save_file({"tensor": torch.ones(width)}, weights)
        files[weights.name] = digest(weights)
        path.write_bytes(bundle.encoded(manifest))
        if width == 2:
            bundle.verify_public(root)
            assert bundle.identity(root)["manifest_sha256"] == digest(path) != pin
        else:
            with pytest.raises(ValueError, match="weight schema"):
                bundle.verify_public(root)

    files[config.name] = "0" * 64
    path.write_bytes(bundle.encoded(manifest))
    with pytest.raises(ValueError, match="Unrecognized"):
        bundle.verify_public(root)


def test_reject_original_as_public(tmp_path, monkeypatch):
    monkeypatch.setattr(bundle, "read_manifest", lambda root: {"format": 1})
    with pytest.raises(ValueError, match="Original assets"):
        bundle.verify_public(tmp_path)


@pytest.mark.parametrize("robot", ["desktop", "ex001"])
def test_handshake_for_public_base(robot):
    engine = MoT2612Engine.__new__(MoT2612Engine)
    engine.robot_type = robot
    meta = engine.metadata
    meta["manifest_sha256"] = bundle.PUBLIC_MANIFEST_SHA256
    openloop.check_server(meta, robot_type=robot)
    with pytest.raises(ValueError, match="finetune_step"):
        openloop.check_server(dict(meta, finetune_step=1), robot_type=robot)
