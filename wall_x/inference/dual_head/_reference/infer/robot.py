import re
from abc import ABC

import numpy as np

from wall_x._vendor.harrix.serving._wallx_infer.logger import InferLogger
from wall_x._vendor.harrix.serving._wallx_infer.utils import (
    UnifiedTrajectoryProcessor,
)
from wall_x.inference.dual_head._reference.infer.base_dataclass import (
    RobotStateActionData,
)
from wall_x.inference.dual_head._reference.infer.infer_config import InferConfig

robot_action_key_mapping = {
    "follow_left_ee_cartesian_pos": "follow1_pos[:3]",
    "follow_left_ee_rotation": "follow1_pos[3:6]",
    "follow_left_gripper": "follow1_pos[6:7]",
    "follow_right_ee_cartesian_pos": "follow2_pos[:3]",
    "follow_right_ee_rotation": "follow2_pos[3:6]",
    "follow_right_gripper": "follow2_pos[6:7]",
    "head_actions": "head_pos",
    "head_rotation": "head_pos",
    "height": "lift",
    "velocity_decomposed": "velocity_decomposed",
    "velocity_decomposed_odom": "velocity_decomposed_odom",
    "follow_left_arm_joint_cur": "follow1_joints_cur",
    "follow_right_arm_joint_cur": "follow2_joints_cur",
    "follow_left_gripper_cur": "follow1_joints_cur[-1:]",
    "follow_right_gripper_cur": "follow2_joints_cur[-1:]",
    "follow_left_arm_joint_pos": "follow1_joints",
    "follow_right_arm_joint_pos": "follow2_joints",
    "follow_left_wrench_ext_local_force": "follow1_end_effort_force",
    "follow_left_wrench_ext_local_torque": "follow1_end_effort_torque",
    "follow_right_wrench_ext_local_force": "follow2_end_effort_force",
    "follow_right_wrench_ext_local_torque": "follow2_end_effort_torque",
    "follow_left_wrench_ext_local_force_from_joint": "follow1_end_effort_force_from_joint",
    "follow_left_wrench_ext_local_torque_from_joint": "follow1_end_effort_torque_from_joint",
    "follow_right_wrench_ext_local_force_from_joint": "follow2_end_effort_force_from_joint",
    "follow_right_wrench_ext_local_torque_from_joint": "follow2_end_effort_torque_from_joint",
    "follow_left_wrench_ext_world_force": "follow1_wrench_ext_world_force",
    "follow_left_wrench_ext_world_torque": "follow1_wrench_ext_world_torque",
    "follow_left_wrench_ext_world_force_from_joint": "follow1_wrench_ext_world_force_from_joint",
    "follow_left_wrench_ext_world_torque_from_joint": "follow1_wrench_ext_world_torque_from_joint",
    "follow_right_wrench_ext_world_force": "follow2_wrench_ext_world_force",
    "follow_right_wrench_ext_world_torque": "follow2_wrench_ext_world_torque",
    "follow_right_wrench_ext_world_force_from_joint": "follow2_wrench_ext_world_force_from_joint",
    "follow_right_wrench_ext_world_torque_from_joint": "follow2_wrench_ext_world_torque_from_joint",
    "follow_left_arm_joint_dev": "follow1_joints_dev",
    "follow_right_arm_joint_dev": "follow2_joints_dev",
}


def _copy_views(views: dict) -> dict:
    """The dual-arm protocol requires all three RGB cameras."""
    mapping = {
        "face_view": "camera_front",
        "left_wrist_view": "camera_left",
        "right_wrist_view": "camera_right",
    }
    copied = {}
    for obs_key, view_key in mapping.items():
        frame = views[view_key]
        if frame is None:
            raise KeyError(view_key)
        if isinstance(frame, np.ndarray) and frame.ndim == 4 and frame.shape[0] == 1:
            frame = frame[0]
        copied[obs_key] = frame
    return copied


def _apply_missing_state_dof_mask(
    dof_mask: np.ndarray,
    robot_state_action_data: RobotStateActionData,
) -> np.ndarray:
    cfg = getattr(robot_state_action_data, "config", None)
    train_cfg = getattr(cfg, "train_config", None) or {}
    dof_config = train_cfg.get("dof_config") if isinstance(train_cfg, dict) else None
    if not isinstance(dof_config, dict) or not dof_config:
        agent_mask = robot_state_action_data.get_agent_pos_mask()
        if dof_mask.shape[-1] == agent_mask.shape[-1]:
            return dof_mask * agent_mask
        return dof_mask
    total_dof = sum((int(v) for v in dof_config.values()))
    if dof_mask.shape[-1] != total_dof:
        return dof_mask
    out = dof_mask.copy()
    data = robot_state_action_data.data
    start_idx = 0
    for raw_key, dof_size in dof_config.items():
        dof_size = int(dof_size)
        if raw_key == "action_padding":
            start_idx += dof_size
            continue
        bare = raw_key.replace("follow_", "").replace("master_", "")
        if bare.endswith("_relative"):
            bare = bare[: -len("_relative")]
        missing = False
        if bare in ("velocity_decomposed", "velocity_decomposed_odom"):
            vel_present = (
                data.get("state_velocity_decomposed") is not None
                or data.get("state_velocity_decomposed_odom") is not None
            )
            missing = not vel_present
        elif bare in ("head_actions", "head_rotation"):
            missing = (
                data.get("state_head_actions") is None
                and data.get("state_head_rotation") is None
            )
        else:
            state_key = f"state_{bare}"
            if state_key in data and data.get(state_key) is None:
                missing = True
        if missing:
            out[:, :, start_idx : start_idx + dof_size] = 0
        start_idx += dof_size
    return out


class Robot(ABC):
    def _get_dof_mask(self):
        dof_config = self.config.train_config["dof_config"]
        total_dof = sum(dof_config.values())
        dof_mask = np.ones((1, self.config.action_horizon, total_dof))
        return dof_mask

    @staticmethod
    def _try_compose_arm_joint_pos_with_gripper(state: dict, key: str):
        """Build 7D arm joint position from runtime state when possible.

        Why this is needed:
        - Joint-control training expects `*_arm_joint_pos` to be 7D
          (6 arm joints + 1 gripper).
        - Some online robot states expose arm joints as 6D (`follow*_joints`)
          and gripper separately in `follow*_pos[6]`.
        - If we pass raw 6D joints directly, `save_state_data_with_key` will fail
          shape validation against dof_dims=7.

        Behavior:
        - Only handles `follow_left_arm_joint_pos` / `follow_right_arm_joint_pos`.
        - Returns a composed 7D vector when both required sources exist and shapes
          match expected runtime format.
        - Returns None for all other keys or incompatible state shapes, so caller
          falls back to original mapping logic.
        """
        if key == "follow_left_arm_joint_pos":
            joints_key = "follow1_joints"
            ee_key = "follow1_pos"
        elif key == "follow_right_arm_joint_pos":
            joints_key = "follow2_joints"
            ee_key = "follow2_pos"
        else:
            return None
        if joints_key not in state or ee_key not in state:
            return None
        joints = np.asarray(state[joints_key]).reshape(-1)
        ee = np.asarray(state[ee_key]).reshape(-1)
        if joints.shape[0] == 6 and ee.shape[0] >= 7:
            return np.concatenate([joints, ee[6:7]], axis=0)
        return None

    def _get_left_arm_action(
        self, robot_state_action_data: RobotStateActionData
    ) -> np.ndarray:
        if not self.config.robot_use_joint_angle_control:
            left_ee_cartesian_pos = np.concatenate(
                [
                    robot_state_action_data.data["state_left_ee_cartesian_pos"],
                    robot_state_action_data.data["action_left_ee_cartesian_pos"],
                ],
                axis=0,
            )
            left_ee_rotation = np.concatenate(
                [
                    robot_state_action_data.data["state_left_ee_rotation"],
                    robot_state_action_data.data["action_left_ee_rotation"],
                ],
                axis=0,
            )
            left_gripper = np.concatenate(
                [
                    robot_state_action_data.data["state_left_gripper"],
                    robot_state_action_data.data["action_left_gripper"],
                ],
                axis=0,
            )
            return np.concatenate(
                [left_ee_cartesian_pos, left_ee_rotation, left_gripper], axis=1
            )
        else:
            left_arm_joint_pos = np.concatenate(
                [
                    robot_state_action_data.data["state_left_arm_joint_pos"],
                    robot_state_action_data.data["action_left_arm_joint_pos"],
                ],
                axis=0,
            )
            return left_arm_joint_pos

    def _get_right_arm_action(
        self, robot_state_action_data: RobotStateActionData
    ) -> np.ndarray:
        if not self.config.robot_use_joint_angle_control:
            right_ee_cartesian_pos = np.concatenate(
                [
                    robot_state_action_data.data["state_right_ee_cartesian_pos"],
                    robot_state_action_data.data["action_right_ee_cartesian_pos"],
                ],
                axis=0,
            )
            right_ee_rotation = np.concatenate(
                [
                    robot_state_action_data.data["state_right_ee_rotation"],
                    robot_state_action_data.data["action_right_ee_rotation"],
                ],
                axis=0,
            )
            right_gripper = np.concatenate(
                [
                    robot_state_action_data.data["state_right_gripper"],
                    robot_state_action_data.data["action_right_gripper"],
                ],
                axis=0,
            )
            return np.concatenate(
                [right_ee_cartesian_pos, right_ee_rotation, right_gripper], axis=1
            )
        else:
            right_arm_joint_pos = np.concatenate(
                [
                    robot_state_action_data.data["state_right_arm_joint_pos"],
                    robot_state_action_data.data["action_right_arm_joint_pos"],
                ],
                axis=0,
            )
            return right_arm_joint_pos

    def get_serialized_actions(
        self,
        input: dict,
        robot_action_interpolate_multiplier=None,
        robot_action_start_ratio=None,
        robot_action_end_ratio=None,
    ) -> dict:
        """Return sliced and interpolated command rows without sending them."""
        assert "robot_state_action_data" in input
        left_arm_action = self._get_left_arm_action(input["robot_state_action_data"])
        right_arm_action = self._get_right_arm_action(input["robot_state_action_data"])
        action_length = len(left_arm_action)
        if robot_action_start_ratio is None:
            robot_action_start_ratio = self.config.robot_action_start_ratio
        if robot_action_end_ratio is None:
            robot_action_end_ratio = self.config.robot_action_end_ratio
        start_frame = int(robot_action_start_ratio * action_length)
        end_frame = int(robot_action_end_ratio * action_length)
        left_arm_action = left_arm_action[start_frame:end_frame]
        right_arm_action = right_arm_action[start_frame:end_frame]
        if robot_action_interpolate_multiplier is None:
            robot_action_interpolate_multiplier = (
                self.config.robot_action_interpolate_multiplier
            )
        target_length = robot_action_interpolate_multiplier * len(left_arm_action)
        (left_arm_action, right_arm_action) = (
            UnifiedTrajectoryProcessor.interpolate_trajectory_batch(
                [left_arm_action, right_arm_action], target_length
            )
        )
        if not self.config.robot_use_joint_angle_control:
            return {
                "follow1_pos": left_arm_action.tolist(),
                "follow2_pos": right_arm_action.tolist(),
            }
        return {
            "follow1_joints": left_arm_action.tolist(),
            "follow2_joints": right_arm_action.tolist(),
        }


class DualArmPreprocessor(Robot):
    def __init__(self, config: InferConfig, robot_id=10) -> None:
        self.config = config
        self.is_received = False
        self.current_robot_state_action = None
        self.logger = InferLogger.get_robot_logger("Robot")

    def _send_actions(self, serialized_actions: dict) -> None:
        return

    def state_to_robot_state_action_data(self, state):
        """Client state dict -> RobotStateActionData (robot_action_key_mapping) carrying the robot dof mask.

        The one conversion path of a state dict: ``get_observation`` uses it for the current state and the PD
        serving uses it for every history row of ``obs["physical_dynamics"]`` / ``obs["pd"]`` / ``obs["cb"]``
        (hist_follow / hist_cmd), so a history row gets exactly the current state's representation.
        """
        robot_state_action_data = RobotStateActionData(config=self.config)
        for key in robot_action_key_mapping.keys():
            composed = self._try_compose_arm_joint_pos_with_gripper(state, key)
            if composed is not None:
                robot_state_action_data.save_state_data_with_key(composed[None], key)
                continue
            state_key_str = robot_action_key_mapping[key]
            value = None
            match = re.match("(\\w+)\\[(.*)\\]", state_key_str)
            if match:
                base_key = match.group(1)
                if base_key in state:
                    slicing_str = match.group(2)
                    slice_parts = slicing_str.split(":")
                    slice_args = [int(p) if p.strip() else None for p in slice_parts]
                    s = slice(*slice_args)
                    value = state[base_key][s]
            elif state_key_str in state:
                value = state[state_key_str]
            if value is not None:
                robot_state_action_data.save_state_data_with_key(
                    np.asarray(value)[None], key
                )
        dof_mask = _apply_missing_state_dof_mask(
            self._get_dof_mask(),
            robot_state_action_data,
        )
        robot_state_action_data.dof_mask = dof_mask
        return robot_state_action_data

    def get_observation(self, state, views):
        robot_state_action_data = self.state_to_robot_state_action_data(state)
        self.current_robot_state_action = robot_state_action_data
        observation = {"robot_state_action_data": robot_state_action_data}
        observation.update(_copy_views(views))
        return observation


class DesktopRobotPreprocessor(DualArmPreprocessor):
    def _get_dof_mask(self):
        dof_config = self.config.train_config["dof_config"]
        total_dof = sum(dof_config.values())
        dof_mask = np.ones((1, self.config.action_horizon, total_dof))
        mask_keys = {
            "head_actions",
            "height",
            "velocity_decomposed",
            "head_rotation",
            "velocity_decomposed_odom",
        }
        start_idx = 0
        for key, dof_size in dof_config.items():
            if key in mask_keys:
                dof_mask[:, :, start_idx : start_idx + dof_size] = 0
            start_idx += dof_size
        return dof_mask


class EX001RobotPreprocessor(DualArmPreprocessor):
    """Synchronous EX001 commands have no leading observation row."""

    def _get_dof_mask(self):
        mask = super()._get_dof_mask()
        # The pinned ex_normal profile excludes lateral base velocity.
        mask[..., 21] = 0
        return mask

    def get_observation(self, state, views):
        observation = super().get_observation(state, views)
        # Match public_v2: resolve the velocity alias at the original precision
        # during mask construction, then write current body readings as float32.
        # Explicit history goes through state_to_robot_state_action_data only.
        data = observation["robot_state_action_data"]
        for key in ("head_actions", "height", "velocity_decomposed_odom"):
            value = np.asarray(state[robot_action_key_mapping[key]], dtype=np.float32)
            data.save_state_data_with_key(value[None], key)
        return observation

    def get_serialized_actions(self, input, robot_action_interpolate_multiplier=1):
        if robot_action_interpolate_multiplier != 1:
            raise ValueError("EX001 expects native model timing")
        state = input["robot_state_action_data"]
        return {
            "follow1_pos": self._get_left_arm_action(state)[1:].tolist(),
            "follow2_pos": self._get_right_arm_action(state)[1:].tolist(),
            "velocity_decomposed_odom": state.data[
                "action_velocity_decomposed_odom"
            ].tolist(),
            "lift": state.data["action_height"].tolist(),
            "head_pos": state.data["action_head_actions"].tolist(),
        }
