"""Dual-head synchronous inference; never connects to robot hardware."""

from __future__ import annotations

import copy
import logging
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from wall_x.embodiments import get_embodiment
from wall_x.robot_types import public_robot_type

LOG = logging.getLogger(__name__)
CAMERAS = {
    "camera_front": "face_view",
    "camera_left": "left_wrist_view",
    "camera_right": "right_wrist_view",
}


def configure_runtime():
    """Select the reference BF16 L2 reduction before importing FLA."""
    os.environ.setdefault(
        "FLA_CONFIG_DIR", str(Path(__file__).resolve().parent / "fla_configs")
    )
    os.environ.setdefault("FLA_CACHE_MODE", "strict")


def inference_options(checkpoint):
    import yaml

    root = Path(checkpoint)
    config = yaml.safe_load((root / "config.yml").read_text())
    task = config.get("task", {})
    data = yaml.safe_load((root / "data_config.yml").read_text())["dataset"]
    horizon = task.get(
        "action_horizon_flow",
        task.get("action_horizon", data.get("window", {}).get("action_horizon", 32)),
    )
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 2:
        raise ValueError("Expected at least two action rows")

    def option(key, default):
        return task.get(key, config.get(key, data.get("globals", {}).get(key, default)))

    default = get_embodiment("teletwin_desktop")
    return dict(
        action_horizon=horizon,
        norm_key=option("norm_key", default.dataset_family),
        end_effector_type=option("end_effector_type", default.end_effector),
    )


class DualHeadEngine:
    horizon = 32
    nfe = 10
    wire_norm = "/".join(get_embodiment("teletwin_desktop").scope)
    default_ctrl_id = 1
    model_id: str
    robot_type = "desktop"

    def __init__(
        self,
        checkpoint_path,
        device="cuda:0",
        robot_id=None,
        *,
        shared_engine=None,
        embodiment_profile=None,
        num_inference_timesteps=10,
    ):
        if (
            not isinstance(num_inference_timesteps, int)
            or isinstance(num_inference_timesteps, bool)
            or num_inference_timesteps < 1
        ):
            raise ValueError("num_inference_timesteps must be positive")
        self.nfe = num_inference_timesteps
        options = inference_options(checkpoint_path)
        profile = embodiment_profile or get_embodiment(self.robot_type)
        if embodiment_profile is not None:
            options.update(
                norm_key=profile.dataset_family, end_effector_type=profile.end_effector
            )
        self.default_ctrl_id = profile.ctrl_id
        self.yam_grasp_frame = profile.yam_grasp_frame
        profile.require_scope(options["norm_key"], options["end_effector_type"])
        self.horizon = options["action_horizon"]
        self.wire_norm = options["norm_key"] + "/" + options["end_effector_type"]
        configure_runtime()
        from ._reference.infer.infer_config import InferConfig
        from ._reference.infer.model_wrapper import WallxModelWrapper
        from ._reference.infer.robot import (
            DesktopRobotPreprocessor,
            EX001RobotPreprocessor,
        )

        self._lock = threading.RLock() if shared_engine is None else shared_engine._lock
        self.config = InferConfig(
            _shared_config=None if shared_engine is None else shared_engine.config,
            checkpoint_path=str(Path(checkpoint_path).resolve()),
            model_device=device,
            robot_type=self.robot_type,
            **options,
            robot_id=robot_id,
            num_inference_timesteps=self.nfe,
            robot_action_start_ratio=0.0,
            robot_action_end_ratio=1.0,
            robot_action_interpolate_multiplier=1,
        )
        self.wrapper = WallxModelWrapper(
            self.config,
            shared_model=None if shared_engine is None else shared_engine.wrapper.model,
        )
        self.pd_config = getattr(getattr(self.wrapper, "pd", None), "cfg", None)
        if self.robot_type == "libero_panda":
            return
        robot_cls = (
            EX001RobotPreprocessor
            if self.robot_type == "ex001"
            else DesktopRobotPreprocessor
        )
        self.robot = robot_cls(self.config)
        self.calls = 0
        LOG.info(
            "%s engine ready: %s, sync, horizon=%d, nfe=%d",
            self.model_id,
            public_robot_type(self.robot_type),
            self.horizon,
            self.nfe,
        )

    @property
    def metadata(self):
        return {
            "model": self.model_id,
            "api_schema": "internal",
            "default_ctrl_id": self.default_ctrl_id,
            "infer_type": "sync",
            "action_horizon": self.horizon,
            "model_valid_rows": self.horizon - 1,
            "serialized_horizon": self.horizon + 1,
            "anchor_rows": 1,
            "terminal_repeat_rows": 1,
            "action_dim": 26,
            "robot_type": public_robot_type(self.robot_type),
            "norm_key": self.wire_norm,
            "image_wire_format": "base64",
            "use_history": False,
            "explicit_history_max_rows": 4,
            "rtc_enabled": False,
            "gripper_unit": "radians",
            "num_inference_timesteps": self.nfe,
        }

    def _prepare(self, request):
        if not isinstance(request, dict):
            raise ValueError("Request must be a mapping")
        if request.get("api_schema", "internal") != "internal":
            raise ValueError("This entry point accepts api_schema=internal")
        if (
            request.get("infer_type", "sync") != "sync"
            or request.get("infer_mode", "flow") != "flow"
        ):
            raise ValueError("Only synchronous flow inference is supported")
        for key in ("prev_action_chunk", "rtc", "pd_rtc", "cb_rtc", "inference_delay"):
            if key in request:
                raise ValueError(f"RTC is outside this inference port: {key}")
        if request.get("use_history", False):
            raise ValueError(
                "Automatic history caching is not enabled; send explicit physical_dynamics history"
            )
        obs = copy.deepcopy(request)
        from ._reference.serving import control_context, gripper_zero

        zeros = gripper_zero.resolve(obs)
        if zeros is not None:
            obs, _ = gripper_zero.correct_obs(obs, zeros)
        state = obs.get("state")
        if not isinstance(state, dict):
            raise ValueError("state must contain follow1_pos and follow2_pos")
        for name in ("follow1_pos", "follow2_pos"):
            arr = np.asarray(state.get(name), dtype=np.float64).reshape(-1)
            if arr.shape != (7,) or not np.isfinite(arr).all():
                raise ValueError(
                    f"{name} must contain seven finite [xyz, euler_xyz, gripper] values"
                )
            if getattr(self, "yam_grasp_frame", False):
                from .wire import yam_pose

                arr = yam_pose(arr)
            state[name] = arr
        if self.robot_type == "desktop":
            for key in (
                "velocity_decomposed",
                "velocity_decomposed_odom",
                "lift",
                "head_pos",
            ):
                state.pop(key, None)
        views = {}
        source_views = obs.get("views", {})
        if not isinstance(source_views, dict):
            raise ValueError("views must be a mapping")
        for name, alias in CAMERAS.items():
            if name in source_views and alias in source_views:
                raise ValueError(f"Provide only one of {name} and {alias}")
            value = source_views.get(name, source_views.get(alias))
            if isinstance(value, (str, bytes)):
                from wall_x.inference.oss10.form2 import decode_views

                encoded = {name: value}
                decode_views({"views": encoded})
                value = encoded[name]
            else:
                value = np.asarray(value)
                if value.ndim == 4 and value.shape[0] == 1:
                    value = value[0]
            if (
                value is None
                or value.ndim != 3
                or value.shape[2] != 3
                or value.dtype != np.uint8
                or value.shape[0] * value.shape[1] > 4096 * 2160
                or not value.size
            ):
                raise ValueError(
                    f"{name} must be a decodable image or uint8 BGR [H,W,3]"
                )
            # OpenCV decodes JPEG to BGR. Raw arrays use the same wire order.
            # The model wrapper constructs an RGB PIL image from these bytes.
            views[name] = cv2.cvtColor(value, cv2.COLOR_BGR2RGB)
        instruction = obs.get("instruction")
        if instruction is None:
            raise ValueError("instruction is required")
        blocks = [
            obs[k] for k in ("physical_dynamics", "pd", "cerebellum", "cb") if k in obs
        ]
        if len(blocks) > 1:
            raise ValueError("Provide exactly one physical_dynamics history block")
        history = blocks[0] if blocks else {}
        if not isinstance(history, dict):
            raise ValueError("physical_dynamics must be a mapping")
        allowed = {
            "hist_follow",
            "hist_cmd",
            "ctrl_id",
            "init_noise",
            "control_context",
        }
        if set(history) - allowed:
            raise ValueError(
                f"Unsupported history fields: {sorted(set(history) - allowed)}"
            )
        follow, command = history.get("hist_follow"), history.get("hist_cmd")
        if follow is None and command is not None:
            raise ValueError("hist_cmd requires matching hist_follow rows")
        if follow is not None:
            follow, command = (
                np.asarray(follow, np.float64),
                np.asarray(command, np.float64) if command is not None else None,
            )
            if (
                follow.ndim != 2
                or (command is not None and follow.shape != command.shape)
                or follow.shape[1] != 26
                or not 0 <= len(follow) <= 4
            ):
                raise ValueError(
                    "Physical history must have matching [L,26] shape, 0<=L<=4"
                )
            if not np.isfinite(follow).all() or (
                command is not None and not np.isfinite(command).all()
            ):
                raise ValueError("Physical history must be finite")
        ctrl_id = history.get("ctrl_id", self.default_ctrl_id)
        from wall_x.model.physical_dynamics.rows import N_CTRL

        if (
            not isinstance(ctrl_id, int)
            or isinstance(ctrl_id, bool)
            or not 0 <= ctrl_id < N_CTRL
        ):
            raise ValueError("ctrl_id must be a valid integer controller code")
        ctx_req = (
            {"control_context": history["control_context"]}
            if "control_context" in history
            else obs
        )
        ctx = control_context.resolve(
            ctx_req, getattr(self.wrapper.pd, "control_context", None)
        )
        model_obs = self.robot.get_observation(state, views)
        return (
            model_obs,
            instruction,
            dict(
                hist_follow=follow,
                hist_cmd=command,
                ctrl_id=ctrl_id,
                noise=history.get("init_noise"),
                control_context=ctx,
            ),
        )

    def infer(self, request, *, prefix=None, return_plan=False):
        with self._lock:
            obs, instruction, kwargs = self._prepare(request)
            self.calls += 1
            start = time.perf_counter()
            LOG.info("Inference request %d started", self.calls)
            if return_plan:
                kwargs["return_plan"] = True
            if prefix is not None:
                kwargs["rtc_prefix"] = prefix.conditioning(
                    self.robot, yam=self.yam_grasp_frame
                )
            output = self.wrapper.infer_flow_pd(obs, instruction, **kwargs)
            serialized = self.robot.get_serialized_actions(
                output, robot_action_interpolate_multiplier=1
            )
            from .wire import finalize

            if self.yam_grasp_frame:
                from .wire import yam_pose

                for key in ("follow1_pos", "follow2_pos"):
                    serialized[key] = yam_pose(
                        serialized[key], to_dataset=False
                    ).tolist()
            serialized = finalize(
                serialized,
                request,
                self.wire_norm,
                self.horizon,
                committed=None if prefix is None else prefix.commands,
            )
            if return_plan:
                serialized["_follow"] = output["_pd_follow_abs"]
            serialized["model_valid_rows"] = int(output["valid_rows"][0])
            serialized["action_horizon"] = len(serialized["follow1_pos"])
            serialized["native_horizon"] = self.horizon
            serialized["pd_prediction"] = output["pd_prediction"]
            serialized["server_timing"] = {
                "infer_ms": (time.perf_counter() - start) * 1000
            }
            LOG.info(
                "Inference request %d completed: rows=%d, %.1f ms",
                self.calls,
                serialized["action_horizon"],
                serialized["server_timing"]["infer_ms"],
            )
            return serialized

    def reset(self):
        """Explicit histories are request-local; no robot state is retained."""
