"""Small CPU round trips for the dual-head DCP contract."""

import json

import pytest
import torch
import torch.distributed.checkpoint as dcp

from wall_x.inference.dual_head.bundle import (
    NORMALIZERS,
    sha256,
)
from wall_x.trainer.dual_head.export import (
    EMBED,
    HEAD,
    PREFIX,
    canonicalize,
    read_model,
    verified_training_step,
)


@pytest.fixture
def miniature(tmp_path):
    embed = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    state = {EMBED: embed, HEAD: embed.clone()}
    for name in NORMALIZERS:
        ref = {
            "min.arm": torch.ones(2),
            "_normalizer_metadata": torch.tensor([1], dtype=torch.uint8),
        }
        torch.save(ref, tmp_path / (name + ".pth"))
        state.update({PREFIX + name + "." + k: v for k, v in ref.items()})
    return state


def test_model_only_dcp(tmp_path, miniature):
    dcp.save(
        {"model": miniature, "optimizer": {"state": torch.ones(2)}},
        checkpoint_id=tmp_path / "distributed",
        no_dist=True,
    )
    shapes = {
        k: tuple(v.shape)
        for k, v in miniature.items()
        if k != HEAD and not k.endswith("_normalizer_metadata")
    }
    restored = read_model(tmp_path, shapes)
    result = canonicalize(restored, tmp_path)
    assert set(result) == set(shapes)
    assert all(torch.equal(result[k], miniature[k]) for k in result)
    with pytest.raises(ValueError, match="key mismatch"):
        read_model(tmp_path, {**shapes, "missing": (1,)})
    with pytest.raises(ValueError, match="shape or dtype"):
        read_model(tmp_path, {**shapes, EMBED: (1, 1)})


@pytest.mark.parametrize(
    "bad_key",
    [
        HEAD,
        PREFIX + "normalizer_action.min.arm",
        PREFIX + "normalizer_propri._normalizer_metadata",
    ],
)
def test_never_silently_drop_changes(tmp_path, miniature, bad_key):
    miniature[bad_key] += 1
    with pytest.raises(ValueError, match="lm_head|Normalizer"):
        canonicalize(miniature, tmp_path)


@pytest.mark.parametrize("flag", ["--base", "--checkpoint-path"])
def test_export_resolves_hub_before_loading_dcp(tmp_path, monkeypatch, flag):
    from wall_x.trainer.mot2612 import export

    model = tmp_path / "model"
    model.mkdir()
    (model / "mot.json").touch()
    (tmp_path / "README.md").touch()
    monkeypatch.setattr(
        "sys.argv",
        [
            "export",
            flag,
            str(tmp_path),
            "--step",
            "step",
            "--out",
            str(tmp_path / "out"),
        ],
    )
    monkeypatch.setattr(export, "read_manifest", lambda path: {"format": 2})

    def verify(path):
        assert path == model
        raise ValueError("base verification failed")

    monkeypatch.setattr(export, "verify_release", verify)
    with pytest.raises(ValueError, match="base verification failed"):
        export.main()
    assert not (tmp_path / "out").exists()


def test_incomplete_and_overwrite(tmp_path):
    with pytest.raises(ValueError, match="Incomplete"):
        verified_training_step(tmp_path, {})
    with pytest.raises(FileExistsError):
        from wall_x.trainer.mot2612.export import export

        export(tmp_path, tmp_path, tmp_path)


def test_verified_training_step_bound_to_run(tmp_path):
    from wall_x.trainer.dual_head.data import fingerprint

    step = tmp_path / "step_000001"
    step.mkdir()
    (step / "_SUCCESS").touch()
    stats = tmp_path / "pd_stats.json"
    norm = dict(state={"scale": 1}, embodiment="ex_normal", end_effector="gripper-G")
    legacy = dict(norm, sha256={"legacy": "old"})
    stats.write_text(json.dumps(legacy))
    sig = dict(
        normalizer_sha256=fingerprint(legacy),
        model_dt_sec=0.0337,
        conditioning={"gripper_policy": "disabled"},
    )
    episodes = [{"ctrl_id": 0}]
    contract = dict(
        config={"prompt_robot_id": "14574"},
        data_fingerprint=fingerprint(sig),
        stats_sha256=sha256(stats),
    )
    (step / "trainer.json").write_text(json.dumps(dict(step=1, contract=contract)))
    data = tmp_path / "data_manifest.json"

    def save():
        data.write_text(
            json.dumps(
                dict(
                    signature=sig,
                    fingerprint=fingerprint(sig),
                    episodes=episodes,
                    episodes_sha256=fingerprint(episodes),
                )
            )
        )

    save()
    assert verified_training_step(step, norm)[1] == episodes
    with pytest.raises(ValueError, match="normalizer"):
        verified_training_step(step, {"invalid": True})
    sig["model_dt_sec"] = 0.05
    save()
    with pytest.raises(ValueError, match="manifest"):
        verified_training_step(step, norm)


def test_only_desktop_scopes_survive():
    from wall_x.inference.dual_head.bundle import SCOPES
    from wall_x.trainer.dual_head.export import desktop_normalizer, desktop_shapes

    meta = {"scopes": dict.fromkeys((*SCOPES, "other"), {}), "skipped": ["other"]}
    shared = torch.arange(100, dtype=torch.float32)
    ref = {f"min.{s}": shared[i : i + 2] for i, s in enumerate(meta["scopes"])}
    shapes = {PREFIX + NORMALIZERS[0] + "." + k: tuple(v.shape) for k, v in ref.items()}
    kept = desktop_shapes({**shapes, EMBED: (4, 2)})
    assert set(kept) == {
        EMBED,
        *(PREFIX + NORMALIZERS[0] + ".min." + s for s in SCOPES),
    }
    key = "_normalizer_metadata"
    ref[key] = torch.tensor(list(json.dumps(meta).encode()), dtype=torch.uint8)
    compact = desktop_normalizer(ref)
    assert json.loads(bytes(compact.pop(key).tolist())) == {
        "scopes": dict.fromkeys(SCOPES, {}),
        "skipped": [],
    }
    assert set(compact) == {"min." + s for s in SCOPES}
    for k, v in compact.items():
        assert torch.equal(v, ref[k])
        assert v.untyped_storage().nbytes() == v.numel() * v.element_size()


def test_resume_keeps_legacy_snapshot_only_for_matching_scales(tmp_path):
    from wall_x.trainer.dual_head.prepare import resume_statistics

    step = tmp_path / "step_000001"
    step.mkdir()
    norm = dict(state={"scale": 1}, embodiment="ex_normal", end_effector="gripper-G")
    legacy = dict(norm, version="legacy", sha256={"old": "stored"})
    path = tmp_path / "pd_stats.json"
    path.write_text(json.dumps(legacy))
    (step / "trainer.json").write_text(
        json.dumps({"contract": {"stats_sha256": sha256(path)}})
    )
    assert resume_statistics(step, norm) == legacy
    with pytest.raises(ValueError, match="resume statistics"):
        resume_statistics(step, dict(norm, state={"scale": 2}))
    path.write_text(json.dumps(norm))
    with pytest.raises(ValueError, match="resume statistics"):
        resume_statistics(step, norm)
