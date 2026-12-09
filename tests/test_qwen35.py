"""Contract tests for the isolated Qwen3.5 inference port."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wall_x.inference.qwen35.dataset_v2 import inject_dataset_v2_state_strings
from wall_x.inference.qwen35.infer_config import is_qwen35_checkpoint
from wall_x.inference.qwen35.runtime import load_flow_weights


def test_detect_checkpoint_without_importing_model(tmp_path):
    assert not is_qwen35_checkpoint(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    assert is_qwen35_checkpoint(tmp_path)


def test_state_string_keeps_mask_and_quantization():
    result = inject_dataset_v2_state_strings(
        ["state: <|propri|>"],
        np.array([[-1.0, 0.0, 0.999]]),
        np.array([[1, 0, 1]]),
        ["ex_normal"],
        state_bins=256,
        keep_dims_by_dataset={},
    )
    assert result == ["state: 0 255"]


class TinyFlow(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            vla_config=SimpleNamespace(use_state_string_representation=True),
            tie_word_embeddings=False,
        )
        self.projection = torch.nn.Linear(2, 2, bias=False)


def test_load_does_not_silently_accept_missing_action_weights():
    with pytest.raises(RuntimeError, match="projection.weight"):
        load_flow_weights(TinyFlow(), {})


def test_load_rejects_unknown_heads():
    weights = {
        "projection.weight": torch.ones(2, 2),
        "pd_out_R.weight": torch.ones(2, 2),
    }
    with pytest.raises(RuntimeError, match="pd_out_R"):
        load_flow_weights(TinyFlow(), weights)


def test_load_accepts_only_documented_unused_state():
    model = TinyFlow()
    weights = {
        "projection.weight": torch.ones(2, 2),
        "model.action_processor.propri_proj.weight": torch.ones(2, 2),
        "model.action_processor.normalizer_action.min.ex_normal": torch.zeros(2),
    }
    load_flow_weights(model, weights)
    torch.testing.assert_close(model.projection.weight, torch.ones(2, 2))


def test_load_rejects_shape_mismatch():
    with pytest.raises(RuntimeError, match="size mismatch"):
        load_flow_weights(TinyFlow(), {"projection.weight": torch.ones(3, 2)})


def test_qwen25_policy_dispatch_stays_on_upstream_path(monkeypatch, tmp_path):
    from wall_x._vendor.harrix.serving import launch_serving as launch
    from wall_x._vendor.harrix.serving._wallx_infer import infer_config
    from wall_x._vendor.harrix.serving.policy import wall_x_policy

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2_5_vl"}))
    sentinel = object()
    monkeypatch.setattr(
        launch, "_server_model_config_to_infer_kwargs", lambda config: {}
    )
    monkeypatch.setattr(infer_config, "InferConfig", lambda **kwargs: object())
    monkeypatch.setattr(wall_x_policy, "WallXPolicy", lambda **kwargs: sentinel)
    assert (
        launch.get_wallx_policy(
            launch.ServerModelConfig(checkpoint_path=str(tmp_path)), "base64"
        )
        is sentinel
    )


def test_sync_policy_decodes_rgb_without_mutating_request():
    import base64

    import cv2

    from wall_x.inference.qwen35.policy import Policy

    policy = object.__new__(Policy)
    policy.image_passing_mode = "base64"
    policy.config = SimpleNamespace(default_instruction=None)
    policy.robot_preprocessor = SimpleNamespace(
        get_observation=lambda state, views: views
    )
    bgr = np.zeros((4, 4, 3), dtype=np.uint8)
    bgr[:, :, 2] = 255
    ok, encoded = cv2.imencode(".png", bgr)
    assert ok
    wire = base64.b64encode(encoded).decode()
    request = {"views": {"camera_front": wire}, "state": {}, "instruction": "pick"}
    obs, instruction = policy._preprocess_obs(request)
    assert instruction == "pick"
    np.testing.assert_array_equal(obs["camera_front"][0, 0, 0], [255, 0, 0])
    assert request["views"]["camera_front"] == wire


def test_sync_policy_rejects_rtc_before_inference():
    from wall_x.inference.qwen35.policy import Policy

    policy = object.__new__(Policy)
    with pytest.raises(ValueError, match="RTC"):
        policy._preprocess_obs({"rtc": True})


def test_pil_resize_is_independent_of_shared_fast_flags(monkeypatch):
    from wall_x.inference.qwen35.flow import FlowMethods

    monkeypatch.setenv("ENABLE_FAST_PREPROCESS", "true")
    monkeypatch.setenv("ENABLE_GPU_RESIZE", "true")
    flow = FlowMethods()
    marker = object()
    flow._resize_images = lambda observation: marker
    assert flow._resize_camera_images({}) is marker


def test_desktop_serialization_keeps_current_pose_before_predictions():
    from wall_x.inference.qwen35.robot import DesktopRobot

    robot = DesktopRobot()
    robot.config = SimpleNamespace(
        robot_use_joint_angle_control=False,
        robot_action_start_ratio=0.0,
        robot_action_end_ratio=1.0,
        robot_action_interpolate_multiplier=1,
    )
    data = {}
    for arm in ("left", "right"):
        for key, dim in (("ee_cartesian_pos", 3), ("ee_rotation", 3), ("gripper", 1)):
            data[f"state_{arm}_{key}"] = np.full((1, dim), 0.1)
            data[f"action_{arm}_{key}"] = np.full((2, dim), 0.2)
    output = robot.get_serialized_actions(
        {"robot_state_action_data": SimpleNamespace(data=data)}
    )
    for arm in ("follow1_pos", "follow2_pos"):
        values = np.asarray(output[arm])
        assert values.shape == (3, 7)
        np.testing.assert_array_equal(values[0], np.full(7, 0.1))
        np.testing.assert_array_equal(values[1:], np.full((2, 7), 0.2))


def test_sync_policy_unwraps_ndarray_instruction():
    from wall_x.inference.qwen35.policy import Policy

    policy = Policy.__new__(Policy)
    policy.config = SimpleNamespace(default_instruction="")
    policy.image_passing_mode = "raw"
    policy.robot_preprocessor = SimpleNamespace(
        get_observation=lambda state, views: {"state": state, "views": views}
    )
    obs = {
        "state": {"follow1_pos": [0.0] * 7},
        "views": {"camera_front": np.zeros((4, 4, 3), dtype=np.uint8)},
        "instruction": np.array(["Place the balls into the tube."], dtype=object),
    }
    _, instruction = policy._preprocess_obs(obs)
    assert instruction == "Place the balls into the tube."
    assert isinstance(instruction, str)
