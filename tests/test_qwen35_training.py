"""Small contracts for the multi-source desktop training bridge."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wall_x.model.qact.qwen3_5.training_data import (
    FlowCollator,
    build_desktop_active_mask,
    split_episodes,
)


def test_episode_split_has_no_leakage_and_is_reproducible():
    train, held = split_episodes(range(1196), 0.95, 10222)
    assert len(train) == 1136 and len(held) == 60
    assert not set(train) & set(held)
    assert sorted(train + held) == list(range(1196))
    assert (train, held) == split_episodes(range(1196), 0.95, 10222)


@pytest.mark.parametrize(
    "episodes,ratio",
    [([], 1.0), ([0], 0.95), ([0, 0], 0.5), ([0, 1], 0.0), ([0, 1], 1.1)],
)
def test_invalid_episode_split_fails(episodes, ratio):
    with pytest.raises(ValueError):
        split_episodes(episodes, ratio, 1)


def test_episode_split_allows_full_training_ratio():
    train, held = split_episodes([0, 1, 2], 1.0, 42)
    assert sorted(train) == [0, 1, 2]
    assert held == []


def test_collator_converts_absolute_actions_and_masks_padding():
    # Isolate target construction; processor/vision parity is checked on real data.
    collator = object.__new__(FlowCollator)
    captured = {}

    def construct(observations, prefixes, postfixes):
        captured["observations"] = observations
        return {
            "input_ids": torch.ones(2, 8, dtype=torch.long),
            "attention_mask": torch.ones(2, 8, dtype=torch.long),
            "dataset_names": ["ex_normal", "ex_normal"],
        }

    collator.flow = SimpleNamespace(
        construct_model_input=construct,
        get_text_for_action=lambda task: (task, ""),
        config=SimpleNamespace(data_config=SimpleNamespace(max_seq_length=780)),
    )
    layout = {
        "master_left_ee_cartesian_pos_relative": 3,
        "master_left_ee_rotation_6D_relative": 6,
        "master_left_gripper": 1,
        "master_right_ee_cartesian_pos_relative": 3,
        "master_right_ee_rotation_6D_relative": 6,
        "master_right_gripper": 1,
        "velocity_decomposed": 3,
        "height": 1,
        "head_actions": 2,
    }
    collator.dof_config = layout
    collator.agent_pos_config = layout
    collator.action_dim = sum(layout.values())
    collator.state_dim = sum(layout.values())
    collator.active_action_mask = build_desktop_active_mask(layout)
    collator.active_state_mask = build_desktop_active_mask(layout)
    collator.camera_keys = {"camera": "face_view"}
    collator.state_key, collator.action_key = "state", "action"
    collator.instruction, collator.horizon, collator.noise = "place", 2, {}
    collator.normalizer_action = SimpleNamespace(normalize_data=lambda x, names: x * 2)
    state = np.zeros(26, np.float32)
    state[0:3] = [1, 2, 3]
    state[3:9] = state[13:19] = [1, 0, 0, 0, 1, 0]
    action = np.tile(state, (2, 1))
    action[:, 0:3] += [0.1, 0.2, 0.3]
    action[:, 9] = 0.7
    action[:, 20:] = np.nan
    sample = {
        "state": torch.from_numpy(state),
        "action": torch.from_numpy(action),
        "action_is_pad": torch.tensor([False, True]),
        "camera": torch.zeros(3, 4, 4),
    }
    batch = collator([sample, sample])
    torch.testing.assert_close(
        batch["action_chunk"][0, 0, :3], torch.tensor([0.2, 0.4, 0.6])
    )
    torch.testing.assert_close(
        batch["action_chunk"][0, 0, 3:9], torch.tensor([2.0, 0, 0, 0, 2.0, 0])
    )
    assert batch["action_chunk"][0, 0, 9].item() == pytest.approx(1.4)
    assert torch.isfinite(batch["action_chunk"]).all()
    assert batch["dof_mask"].shape == (2, 2, 26)
    assert batch["dof_mask"][:, 0, :20].all()
    assert not batch["dof_mask"][:, 1].any()
    assert not batch["dof_mask"][:, :, 20:].any()
    assert (batch["labels"] == -100).all()
    assert ((batch["sample_time"] >= 0) & (batch["sample_time"] < 1)).all()
    assert (
        not captured["observations"][0]["robot_state_action_data"]
        .agent_pos_mask[:, 20:]
        .any()
    )


def test_saved_typed_config_retains_serving_preprocessing(tmp_path):
    import dataclasses
    from pathlib import Path

    import yaml

    from wall_x.config.loader import load_config
    from wall_x.inference.qwen35.infer_config import InferConfig

    config_path = (
        Path(__file__).resolve().parents[1] / "train_configs/qwen35_posttrain.yml"
    )
    cfg = load_config(str(config_path))
    (tmp_path / "config.yml").write_text(
        yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False)
    )
    serving = InferConfig(tmp_path, model_device="cpu", norm_key="ex_normal")
    assert serving.data_config.text_processor_type == "wallx_task_instruction"
    assert serving.data_config.image_factor == 32
    assert serving.data_config.resolution["face_view"] == 224
    assert serving.data_config.use_relative_action
    assert serving.data_config.use_state_string_representation
    assert serving.data_config.padding_side == "right"
    assert serving.action_horizon == 32
    assert list(serving.train_config["dof_config"].items()) == list(
        cfg.task.dof_config.items()
    )


def test_checkpoint_writer_uses_safe_yaml_and_preserves_channel_order(
    tmp_path, monkeypatch
):
    import yaml

    from wall_x.trainer.fsdp_trainer.checkpoint_io import (
        _save_training_checkpoint_metadata,
    )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = {
        "hyperparams": {"optimizer": {"betas": (0.9, 0.95)}},
        "task": {"dof_config": {"master_left": 10, "master_right": 10, "height": 1}},
    }
    normalizer = SimpleNamespace(state_dict=lambda: {})
    _save_training_checkpoint_metadata(
        ckpt_path=str(tmp_path),
        config=config,
        epoch=0,
        global_step=1,
        seed=123,
        world_size=2,
        normalizer_action=normalizer,
        normalizer_propri=normalizer,
        log_fn=lambda *args, **kwargs: None,
    )
    saved = yaml.safe_load((tmp_path / "config.yml").read_text())
    assert saved["hyperparams"]["optimizer"]["betas"] == [0.9, 0.95]
    assert list(saved["task"]["dof_config"]) == [
        "master_left",
        "master_right",
        "height",
    ]


@pytest.mark.parametrize(
    "step,total,expected",
    [
        (0, 30000, False),
        (2000, 30000, True),
        (29998, 30000, False),
        (29999, 30000, True),
        (0, 1, True),
        (3, 0, False),
    ],
)
def test_step_limited_training_saves_final_update(step, total, expected):
    from wall_x.trainer.fsdp_trainer.fsdp_trainer import FSDPTrainer

    trainer = SimpleNamespace(
        global_step=step,
        num_training_steps=total,
        cfg=SimpleNamespace(
            logging=SimpleNamespace(ignore_until_interval=0, save_interval=2000)
        ),
    )
    assert FSDPTrainer._should_save_checkpoint(trainer) == expected


def test_public_posttraining_config_preserves_desktop_training_contract():
    from pathlib import Path

    from wall_x.config.loader import load_config

    cfg = load_config(
        str(Path(__file__).resolve().parents[1] / "train_configs/qwen35_posttrain.yml")
    )
    assert len(cfg.data.lerobot_config["sources"]) == 1
    assert all("episodes" not in s for s in cfg.data.lerobot_config["sources"])
    assert sum(cfg.task.dof_config.values()) == 26
    assert sum(cfg.task.agent_pos_config.values()) == 26
    assert cfg.task.action_horizon_flow == 32
    assert cfg.hyperparams.batch_size_per_gpu == 4
    assert cfg.hyperparams.gradient_accumulation_steps == 2
    assert cfg.hyperparams.scheduler.num_training_steps == 30000
    assert not cfg.hyperparams.optimizer.train_action_expert_only
    assert cfg.model.ar_loss_weight == 0
    assert not cfg.logging.use_wandb
    assert cfg.checkpoint.resume_from is None


@pytest.mark.parametrize("rank,expected_files", [("0", 2), ("1", 0)])
def test_file_logging_is_owned_by_global_rank_zero(
    tmp_path, monkeypatch, rank, expected_files
):
    import sys

    import yaml

    from wall_x.trainer.fsdp_trainer import train_fsdp as entry

    config = tmp_path / "config.yml"
    config.write_text(
        yaml.safe_dump({"checkpoint": {"save_path": str(tmp_path / "out")}})
    )
    monkeypatch.setattr(
        sys, "argv", ["train", "--config", str(config), "--log_to_file"]
    )
    monkeypatch.setenv("RANK", rank)
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    opened = []

    def capture(path, mode):
        opened.append(path)
        return sys.stdout

    def stop_before_cuda():
        raise RuntimeError("stop before CUDA initialization")

    monkeypatch.setattr(entry, "TeeOutput", capture)
    monkeypatch.setattr(torch.cuda, "init", stop_before_cuda)
    with pytest.raises(RuntimeError, match="stop before CUDA initialization"):
        entry.main()
    assert len(opened) == expected_files


def test_checkpoint_writer_handles_path_tuple_and_numpy_scalars(tmp_path):
    import yaml

    from wall_x.trainer.fsdp_trainer.checkpoint_io import _to_yaml_safe

    raw = {
        "path": tmp_path / "model",
        "betas": (0.9, 0.95),
        "scale": np.float32(1.5),
        "steps": np.int64(10),
    }
    dumped = yaml.safe_dump(_to_yaml_safe(raw), sort_keys=False)
    loaded = yaml.safe_load(dumped)
    assert loaded["path"] == str(tmp_path / "model")
    assert loaded["betas"] == [0.9, 0.95]
    assert loaded["scale"] == pytest.approx(1.5)
    assert loaded["steps"] == 10
