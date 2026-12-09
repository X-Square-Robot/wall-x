"""Synchronous desktop policy using the upstream WebSocket transport."""

import base64
import logging
import time

import cv2
import numpy as np
import torch

from wall_x._vendor.harrix.serving.websocket_policy_server import BasePolicy

from .robot import DesktopRobotPreprocessor, EX001RobotPreprocessor
from .runtime import Runtime

logger = logging.getLogger(__name__)


class Policy(BasePolicy):
    def __init__(self, config, image_passing_mode="base64", serialize_actions=True):
        if config.robot_type not in ("desktop", "ex001"):
            raise ValueError("Qwen3.5 serving supports desktop or ex001 only")
        self.config = config
        self.model_wrapper = Runtime(config)
        cls = (
            DesktopRobotPreprocessor
            if config.robot_type == "desktop"
            else EX001RobotPreprocessor
        )
        self.robot_preprocessor = cls(config)
        self.image_passing_mode = image_passing_mode
        self.serialize_actions = serialize_actions

    def reset(self):
        pass

    @property
    def metadata(self):
        return {
            "model_type": "qwen3_5",
            "action_horizon": self.config.action_horizon,
            "action_dim": 26,
            "inference_mode": "sync",
        }

    def _preprocess_obs(self, obs):
        if obs.get("infer_mode", "flow") != "flow":
            raise ValueError(
                "The Qwen3.5 policy supports continuous Flow inference only"
            )
        if obs.get("rtc") or obs.get("prev_action_chunk") is not None:
            raise ValueError("RTC is not supported by the synchronous Qwen3.5 policy")
        views = {}
        for key, value in obs["views"].items():
            if self.image_passing_mode == "base64":
                decoded = cv2.imdecode(
                    np.frombuffer(base64.b64decode(value), dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )
                if decoded is None:
                    raise ValueError(f"Invalid image for camera {key}")
                value = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            value = np.asarray(value)
            views[key] = value[None] if value.ndim == 3 else value
        raw_instruction = obs.get("instruction")
        if isinstance(raw_instruction, np.ndarray):
            raw_instruction = (
                raw_instruction.reshape(-1)[0] if raw_instruction.size > 0 else ""
            )
        elif isinstance(raw_instruction, (list, tuple)):
            raw_instruction = raw_instruction[0] if raw_instruction else ""
        if isinstance(raw_instruction, bytes):
            raw_instruction = raw_instruction.decode("utf-8")
        instruction = raw_instruction or self.config.default_instruction
        if not instruction:
            raise ValueError("An instruction is required")
        return self.robot_preprocessor.get_observation(obs["state"], views), instruction

    @torch.inference_mode()
    def infer(self, obs):
        start = time.perf_counter()
        logger.info("Qwen3.5 inference request received")
        observation, instruction = self._preprocess_obs(obs)
        output = self.model_wrapper.infer_flow_action(observation, instruction)
        if self.serialize_actions:
            result = self.robot_preprocessor.get_serialized_actions(output)
        else:
            result = {"predict_action": output["predict_action"].detach().cpu().numpy()}
        logger.info(
            "Qwen3.5 inference completed in %.1f ms",
            (time.perf_counter() - start) * 1000,
        )
        return result

    def infer_batch(self, observations, **kwargs):
        return [self.infer(obs) for obs in observations]
