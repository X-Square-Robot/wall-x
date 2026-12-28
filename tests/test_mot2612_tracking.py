import json
import random
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from wall_x.trainer.mot2612.tracking import log_step, options, start_run


@pytest.fixture
def cfg(tmp_path):
    return {
        "wandb": dict(enabled=True, entity="team", project="project", name="test"),
        "output_dir": str(tmp_path),
        "gradient_accumulation_steps": 4,
    }


@pytest.fixture
def sdk(monkeypatch):
    sdk = MagicMock()
    sdk.setup.return_value.settings = SimpleNamespace(
        mode="online", base_url="https://example.org/"
    )
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    return sdk


def test_no_sdk_on_peers_or_when_disabled(monkeypatch, cfg):
    monkeypatch.setitem(sys.modules, "wandb", None)
    with ExitStack() as stack, patch("torch.random.fork_rng") as guard:
        assert start_run(cfg, None, 1, 8, stack) == (None, None)
        assert start_run({}, None, 0, 8, stack) == (None, None)
        disabled = {"wandb": {"enabled": False}}
        assert start_run(disabled, None, 0, 8, stack) == (None, None)
        log_step(None, 1)
        guard.assert_not_called()


def test_enabled_without_sdk_gives_install_command(monkeypatch, cfg):
    monkeypatch.setitem(sys.modules, "wandb", None)
    with (
        ExitStack() as stack,
        pytest.raises(
            RuntimeError, match="pip install -r requirements-mot2612-wandb.txt"
        ),
    ):
        start_run(cfg, None, 0, 8, stack)


def test_sdk_startup_preserves_rng_even_on_failure(cfg, sdk):
    def fail_setup():
        random.random()
        np.random.random()
        torch.rand(1)
        raise RuntimeError("startup failed")

    sdk.setup.side_effect = fail_setup
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.get_rng_state()
    with ExitStack() as stack, pytest.raises(RuntimeError, match="startup failed"):
        start_run(cfg, None, 0, 8, stack)
    assert random.getstate() == python_rng
    np.testing.assert_equal(np.random.get_state(), numpy_rng)
    assert torch.equal(torch.get_rng_state(), torch_rng)


def test_reject_unsafe_or_invalid_options(cfg):
    for extra in ({"enabled": "false"}, {"api_key": "placeholder"}, {"entity": ""}):
        with pytest.raises(ValueError):
            options({"wandb": {**cfg["wandb"], **extra}})


def test_resume_from_checkpoint_only(cfg, tmp_path, sdk):
    context = sdk.init.return_value
    run = context.__enter__.return_value
    run.id = "abc123"

    with patch("secrets.token_hex", return_value=run.id), ExitStack() as stack:
        _, identity = start_run(cfg, None, 0, 8, stack)
    context.__exit__.assert_called_once()
    args = sdk.init.call_args.kwargs
    assert args["resume"] == "never"
    assert args["config"]["global_batch_size"] == 32
    assert "output_dir" not in args["config"]
    sidecar = tmp_path / "wandb_run.json"
    assert json.loads(sidecar.read_text()) == identity
    sidecar.unlink()
    (tmp_path / "trainer.json").write_text(json.dumps({"wandb_run": identity}))
    run.resumed = True
    with ExitStack() as stack:
        assert start_run(cfg, tmp_path, 0, 8, stack)[1] == identity
    assert sdk.init.call_args.kwargs["resume"] == "must"
    assert sdk.init.call_args.kwargs["id"] == args["id"]


@pytest.mark.parametrize(
    "change",
    [
        {"base_url": "https://other.org"},
        {"project": "other"},
        {"entity": "other"},
        {"id": None},
    ],
)
def test_refuse_wrong_run(cfg, tmp_path, sdk, change):
    info = dict(
        base_url="https://example.org", entity="team", project="project", id="abc"
    )
    (tmp_path / "trainer.json").write_text(
        json.dumps({"wandb_run": {**info, **change}})
    )
    with pytest.raises(ValueError, match="checkpoint"), ExitStack() as stack:
        start_run(cfg, tmp_path, 0, 8, stack)
    sdk.init.assert_not_called()


def test_log_step_combines_metrics_and_skips_replay():
    run = MagicMock(step=3)
    log_step(run, 2)
    run.log.assert_not_called()
    train = dict(
        loss=0.2,
        lr=1e-5,
        seconds=1,
        peak_allocated_gib=12,
        S_head_update_l2=1,
        R_head_update_l2=2,
        gradient_norms={"vlm": 3},
        source_counts=[9, 23],
    )
    timings = dict(
        t_data=0.3,
        t_fwd=1.0,
        t_bwd=1.0,
        t_step=0.1,
        samples_per_sec=8.0,
        peak_vram_allocated_gib=17.0,
        peak_vram_reserved_gib=20.0,
    )
    train.update(timings)
    train["loss_breakdown"] = {"loss_S": 0.25, "loss_R_position": 0.17}
    validation = dict(validation_loss=0.1, samples=128, loss_breakdown={"loss_R": 0.08})
    log_step(run, 3, train, validation)
    run.log.assert_called_once()
    assert run.log.call_args.kwargs == dict(step=3, commit=True)
    data = run.log.call_args.args[0]
    for key, value in timings.items():
        assert data[f"train/{key}"] == value
    assert data["train/loss_S"] == 0.25
    assert data["train/loss_R_position"] == 0.17
    assert data["validation/loss_R"] == 0.08
    assert data["train/loss"] == 0.2
    assert data["validation/loss"] == 0.1
    assert data["gradients/vlm"] == 3
    assert data["data/source_1_count"] == 23


@pytest.mark.parametrize("run_id,resumed", [("different", True), ("abc", False)])
def test_resume_rejects_wrong_sdk_session(cfg, tmp_path, sdk, run_id, resumed):
    identity = dict(
        id="abc", entity="team", project="project", base_url="https://example.org"
    )
    (tmp_path / "trainer.json").write_text(json.dumps({"wandb_run": identity}))
    run = sdk.init.return_value.__enter__.return_value
    run.id, run.resumed = run_id, resumed
    with ExitStack() as stack, pytest.raises(RuntimeError, match="requested run"):
        start_run(cfg, tmp_path, 0, 8, stack)
    assert not (tmp_path / "wandb_run.json").exists()


def test_resume_rejects_changed_tracking_config(cfg, tmp_path):
    from wall_x.trainer.dual_head.checkpointing import load_checkpoint

    (tmp_path / "_SUCCESS").touch()
    state = {"contract": {"config": cfg}, "world_size": 8}
    (tmp_path / "trainer.json").write_text(json.dumps(state))
    changed = {"config": {**cfg, "wandb": {"enabled": False}}}
    with pytest.raises(ValueError, match="Resume requires"):
        load_checkpoint(None, None, None, tmp_path, changed)
