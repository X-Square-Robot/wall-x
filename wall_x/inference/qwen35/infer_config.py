"""Checkpoint-local configuration for the 2606 single-head Flow model."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from .dataset_v2 import (
    build_inference_data_config,
    normalize_dataset_config_for_inference,
    validate_inference_data_semantics,
)


def resolve_prompt_dataset_family(norm_key):
    return norm_key


def resolve_embodiment_type(robot_type, norm_key):
    return None


def is_qwen35_checkpoint(path):
    if not path:
        return False
    config = Path(path) / "config.json"
    if not config.is_file():
        return False
    return json.loads(config.read_text()).get("model_type") == "qwen3_5"


class InferConfig:
    """Read the saved inference contract without importing training backends."""

    def __init__(
        self,
        checkpoint_path,
        train_config_path=None,
        robot_type="desktop",
        model_device="cuda",
        action_horizon=None,
        norm_key=None,
        num_inference_timesteps=10,
        cam_names=None,
        robot_action_start_ratio=0.0,
        robot_action_end_ratio=1.0,
        robot_action_interpolate_multiplier=1,
        robot_use_joint_angle_control=False,
        turtle_as_desktop=False,
        ex001_as_desktop=False,
        **kwargs,
    ):
        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        root = Path(self.checkpoint_path)
        path = Path(train_config_path) if train_config_path else root / "config.yml"
        saved = yaml.safe_load(path.read_text())
        if not isinstance(saved, dict) or saved.get("model_type") != "qwen3_5":
            raise ValueError("Expected a Qwen3.5 checkpoint training configuration")
        raw = copy.deepcopy(saved)
        task = raw.get("task", {})
        raw.update(task)
        raw["data"] = {**task, **raw.get("_raw_data", {}), **raw.get("data", {})}
        raw["model"]["processor_path"] = str(root)
        raw["processor_path"] = str(root)
        # Flow inference never instantiates the private discrete action codec.
        raw["model"]["action_tokenizer_type"] = None
        processors, source = normalize_dataset_config_for_inference(raw)
        self.data_config = build_inference_data_config(raw, processors, source)
        self.train_config = raw
        self.cfg = SimpleNamespace(
            data=SimpleNamespace(dataset_type=self.data_config.dataset_type)
        )
        self.action_horizon = int(
            action_horizon or raw["data"].get("action_horizon_flow", 32)
        )
        self.action_dim = sum(raw["dof_config"].values())
        if self.action_dim != 26 or sum(raw["agent_pos_config"].values()) != 26:
            raise ValueError(
                "The 2606 desktop inference path requires 26D action and state"
            )
        validate_inference_data_semantics(self.data_config, self.action_horizon)
        self.model_device = model_device
        self.robot_type = robot_type
        self.norm_key = norm_key or (
            "ex_normal" if robot_type == "ex001" else "x2_normal"
        )
        steps = kwargs.get("num_inference_steps")
        self.num_inference_timesteps = (
            num_inference_timesteps if steps is None else steps
        )
        if self.num_inference_timesteps <= 0:
            raise ValueError("num_inference_timesteps must be positive")
        self.cam_names = cam_names or [
            "face_view",
            "left_wrist_view",
            "right_wrist_view",
        ]
        self.robot_id = kwargs.get("robot_id") or "10000"
        self.robot_action_start_ratio = robot_action_start_ratio
        self.robot_action_end_ratio = robot_action_end_ratio
        self.robot_action_interpolate_multiplier = robot_action_interpolate_multiplier
        self.robot_use_joint_angle_control = robot_use_joint_angle_control
        self.turtle_as_desktop = turtle_as_desktop
        self.ex001_as_desktop = ex001_as_desktop
        self.fixed_head_pos = (0.0, -1.0)
        self.fixed_lift = 0.4
        self.fixed_car_pose = (0.0, 0.0, 0.0)
        self.fixed_base_velocity = (0.0, 0.0, 0.0)
        self.robot_host = "127.0.0.1"
        self.robot_port = 0
        self.state_drop = False
        self.smooth_action = False
        self.smooth_gripper = False
        self.default_instruction = kwargs.get("default_instruction")
        self.seed = kwargs.get("seed")
