"""Checkpoint publication, retention and reuse without a CUDA model."""

import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file

from wall_x.inference.oss10 import bundle
from wall_x.trainer.dual_head.checkpointing import _resume_contract, training_config
from wall_x.trainer.dual_head.data import fingerprint
from wall_x.trainer.dual_head.export import EMBED, HEAD, NORMALIZERS, PREFIX
from wall_x.trainer.dual_head.lerobot import normalize_config
from wall_x.trainer.oss10 import artifacts, export, train


@pytest.mark.parametrize("key", ["auto_export_final", "export_every_save"])
def test_save_switches(key):
    for value in [None, 0, 1, "true", []]:
        with pytest.raises(ValueError, match=key):
            normalize_config({key: value})
    for value in [True, False]:
        assert normalize_config({key: value})[key] is value


def test_retention_and_legacy_contract():
    key = "keep_last_checkpoints"
    for value in [True, False, 0, -1, 1.0, "2"]:
        with pytest.raises(ValueError, match=key):
            normalize_config({key: value})
    old = dict(config=dict(seed=4, checkpoint_path="/model"), data_fingerprint="data")
    for value in [None, 1, 2]:
        cfg = normalize_config(
            dict(
                old["config"],
                auto_export_final=False,
                export_every_save=True,
                keep_last_checkpoints=value,
            )
        )
        assert cfg[key] == value
        assert training_config(cfg) == old["config"]
        assert _resume_contract(old) == _resume_contract(dict(old, config=cfg))
        assert _resume_contract(old) != _resume_contract(
            dict(old, config=dict(cfg, seed=9))
        )


def tiny_run(tmp_path, monkeypatch, panda, extra_scopes=()):
    """Real model-only DCP, tensor serialization and bundle verification."""
    run = tmp_path / "run"
    root = run / "libero_base" if panda else tmp_path / "hub"
    base = root if panda else root / "model"
    base.mkdir(parents=True)
    run.mkdir(exist_ok=True)
    weights = {EMBED: torch.ones(2, 3)}
    state = {EMBED: weights[EMBED], HEAD: weights[EMBED].clone()}
    scope = ("libero_panda", "gripper") if panda else ("ex_normal", "gripper-G")
    for name in NORMALIZERS:
        key = "min." + "/".join(scope)
        normalizer = {
            key: torch.ones(1),
            "_normalizer_metadata": torch.tensor([1], dtype=torch.uint8),
        }
        for i, label in enumerate(extra_scopes):
            field = "min." + label
            normalizer[field] = torch.tensor([float(i)])
            weights[PREFIX + name + "." + field] = normalizer[field]
        torch.save(normalizer, base / (name + ".pth"))
        state.update({PREFIX + name + "." + k: v for k, v in normalizer.items()})
        weights[PREFIX + name + "." + key] = normalizer[key]
    save_file(weights, base / "model.safetensors")
    meta = dict(format=2, model_id="small", step=7, files=export.asset_hashes(base))
    if panda:
        meta["embodiment"] = "libero_panda/gripper"
    (base / "mot.json").write_bytes(bundle.encoded(meta))
    norm = SimpleNamespace(asset_scope=scope, state_dict=lambda: {"scale": 1})
    monkeypatch.setattr(export, "load_normalizer", lambda *args: norm)
    stats = export.snapshot(norm)
    stats_file = run / "pd_stats.json"
    stats_file.write_text(json.dumps(stats))
    sig = dict(
        normalizer_sha256=fingerprint(stats), model_dt_sec=0.05 if panda else 0.0337
    )
    episodes = [{"ctrl_id": 0}]
    (run / "data_manifest.json").write_text(
        json.dumps(
            dict(
                signature=sig,
                fingerprint=fingerprint(sig),
                episodes=episodes,
                episodes_sha256=fingerprint(episodes),
            )
        )
    )
    contract = dict(
        config=dict(
            checkpoint_path=str(root),
            base_manifest_sha256=bundle.sha256(base / "mot.json"),
        ),
        data_fingerprint=fingerprint(sig),
        stats_sha256=bundle.sha256(stats_file),
    )

    def save(index):
        step = run / f"step_{index:06d}"
        step.mkdir()
        dcp.save({"model": state}, checkpoint_id=step / "distributed", no_dist=True)
        (step / "trainer.json").write_text(
            json.dumps(dict(step=index, contract=contract))
        )
        (step / "_SUCCESS").touch()
        return step

    return run, root, save


@pytest.mark.parametrize("panda", [True, False])
def test_cli_defaults_and_relocation(tmp_path, monkeypatch, panda):
    run, base, save = tiny_run(tmp_path, monkeypatch, panda)
    step = save(42)
    out = run / "inference" / step.name
    monkeypatch.setattr(sys, "argv", ["export", "--step", str(step)])
    export.main()
    bundle.verify_public(out)
    assert bundle.identity(out)["finetune_step"] == 42
    with pytest.raises(FileExistsError):
        export.main()
    moved = base.rename(tmp_path / "moved")
    with pytest.raises(ValueError, match="--base"):
        export.export(step=step, overwrite=True)
    monkeypatch.setattr(
        sys,
        "argv",
        ["export", "--step", str(step), "--checkpoint-path", str(moved), "--overwrite"],
    )
    export.main()
    bundle.verify_public(out)


def test_rollback_and_symlink(tmp_path, monkeypatch):
    run, base, save = tiny_run(tmp_path, monkeypatch, False)
    first, second = save(1), save(2)
    out = run / "final"
    export.export(base, first, out)
    link = run / "link"
    link.symlink_to(out, target_is_directory=True)
    with pytest.raises(FileExistsError):
        export.export(base, second, link, overwrite=True)
    with monkeypatch.context() as patch:

        def reject(path):
            raise ValueError("verification failed")

        patch.setattr(export, "verify_public", reject)
        with pytest.raises(ValueError, match="verification failed"):
            export.export(base, second, out, overwrite=True)
    assert bundle.identity(out)["finetune_step"] == 1
    original = Path.rename

    def fail_once(self, target):
        if self.name == "model" and target == out:
            raise OSError("publish failed")
        return original(self, target)

    monkeypatch.setattr(export, "_exchange", lambda *args: False)
    monkeypatch.setattr(Path, "rename", fail_once)
    with pytest.raises(OSError, match="publish failed"):
        export.export(base, second, out, overwrite=True)
    bundle.verify_public(out)
    assert bundle.identity(out)["finetune_step"] == 1
    assert not list(run.glob(".mot-export-*"))


def test_keep_numeric_steps_only(tmp_path):
    keep = [
        "inference",
        "libero_base",
        "final",
        "data_cache",
        "step_00001",
        "step_999999.tmp",
        "step_-12345",
        "step_000000\n",
        "step_000003",
        "step_1000000",
    ]
    for name in keep + ["step_000002", "step_999999"]:
        (tmp_path / name).mkdir()
    link = tmp_path / "step_000001"
    link.symlink_to(tmp_path / "data_cache", target_is_directory=True)
    (tmp_path / "step_000004").touch()
    artifacts._prune(tmp_path / "step_000003", 1)
    assert all((tmp_path / k).is_dir() for k in keep)
    assert link.is_symlink() and (tmp_path / "step_000004").is_file()
    assert not (tmp_path / "step_999999").exists()
    assert not (tmp_path / "step_000002").exists()


def test_save_lifecycle(tmp_path, monkeypatch, caplog):
    run, base, save = tiny_run(tmp_path, monkeypatch, True)
    cfg = dict(
        checkpoint_path=str(base),
        data_cache="prepared",
        export_every_save=True,
        keep_last_checkpoints=1,
    )
    events = []
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(sys, "argv", ["train", "--config", "recipe.yml"])
    monkeypatch.setattr(train, "read_config", lambda *a: cfg)
    monkeypatch.setattr(train.torch.cuda, "set_device", lambda *a: None)
    monkeypatch.setattr(
        train.torch.cuda, "empty_cache", lambda: events.append("released")
    )
    monkeypatch.setattr(train.dist, "init_process_group", lambda *a, **k: None)
    monkeypatch.setattr(
        train.dist, "destroy_process_group", lambda *a: events.append("destroy")
    )
    monkeypatch.setattr(train.dist, "new_group", lambda **k: "cpu")
    monkeypatch.setattr(train.dist, "broadcast_object_list", lambda *a, **k: None)
    monkeypatch.setattr(train.dist, "barrier", lambda **k: events.append("barrier"))
    monkeypatch.setattr(
        train,
        "export_final",
        lambda p: (events.append("final"), artifacts.export_final(p)),
    )
    monkeypatch.setenv("RANK", "0")

    def simulate(cfg, args, rank, local_rank, stack):
        group = artifacts.save_group(cfg, stack)
        for index in (1, 2):
            step = save(index)
            artifacts.after_save(cfg, step, rank, group)
        return step

    monkeypatch.setattr(train, "run", simulate)
    train.main()
    assert events == ["barrier", "barrier", "destroy", "destroy", "released", "final"]
    assert (
        not (run / "step_000001").exists() and (run / "step_000002/_SUCCESS").exists()
    )
    for package, index in [
        ("inference/step_000001", 1),
        ("inference/step_000002", 2),
        ("final", 2),
    ]:
        bundle.verify_public(run / package)
        assert bundle.identity(run / package)["finetune_step"] == index
    assert "FINAL_EXPORT_OK" in caplog.text and "PRUNE_CHECKPOINT" in caplog.text
    assert caplog.text.count(" EXPORT_OK ") == 2


def test_failed_export_does_not_prune(tmp_path, monkeypatch):
    cfg = dict(export_every_save=True, keep_last_checkpoints=1)
    old = tmp_path / "step_000001"
    old.mkdir()
    step = tmp_path / "step_000002"
    step.mkdir()
    (step / "_SUCCESS").touch()
    monkeypatch.setattr(artifacts.dist, "broadcast_object_list", lambda *a, **kw: None)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(artifacts, "export", fail)
    with pytest.raises(RuntimeError, match="disk full"):
        artifacts.after_save(cfg, step, 0, "group")
    assert old.exists() and step.exists()


def test_full_normalizers_survive_two_exports(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    extra = (
        "ex_normal/gripper-H",
        "x1/gripper-G",
        "x1/gripper-H",
        "agilex/gripper",
        "yam/gripper",
    )
    run, base, save = tiny_run(tmp_path, monkeypatch, False, extra)
    root = base / "model"
    expected = load_file(root / "model.safetensors")
    for i in (1, 2):
        step = save(i)
        record = step / "trainer.json"
        trainer = json.loads(record.read_text())
        trainer["contract"]["config"].update(
            checkpoint_path=str(root),
            base_manifest_sha256=bundle.sha256(root / "mot.json"),
        )
        record.write_text(json.dumps(trainer))
        export.export(step=step)
        root = run / "inference" / step.name
        bundle.verify_public(root)
        actual = load_file(root / "model.safetensors")
        assert actual.keys() == expected.keys()
        for name in NORMALIZERS:
            ref = torch.load(root / (name + ".pth"), weights_only=True)
            assert len(ref) == 7
            for key, value in ref.items():
                if key != "_normalizer_metadata":
                    assert torch.equal(value, actual[PREFIX + name + "." + key])


def test_direct_export_refuses_unrelated_directories(tmp_path):
    keep = tmp_path / "keep"
    keep.mkdir()
    link = tmp_path / "link"
    link.symlink_to(keep, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic"):
        export.export(step=tmp_path, out=link / "pkg", overwrite=True)
    with pytest.raises(FileExistsError, match="non-package"):
        export.export(step=tmp_path, out=keep, overwrite=True)
    (keep / "mot.json").symlink_to(__file__)
    with pytest.raises(FileExistsError):
        export.export(step=tmp_path, out=keep, overwrite=True)
    assert keep.exists()


def test_retry_only_incomplete_real_directory(tmp_path):
    from wall_x.trainer.dual_head.checkpointing import _prepare_step

    step = tmp_path / "step_000001"
    _prepare_step(step)
    (step / "distributed").mkdir()
    (step / "distributed/stale").touch()
    _prepare_step(step)
    assert not list(step.iterdir())
    (step / "_SUCCESS").touch()
    with pytest.raises(FileExistsError):
        _prepare_step(step)
    link = tmp_path / "step_000002"
    link.symlink_to(step, target_is_directory=True)
    with pytest.raises(FileExistsError):
        _prepare_step(link)
    assert (step / "_SUCCESS").exists()
