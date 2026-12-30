"""Follow-gripper zero offset of the robot arm (WALL-OSS-1.0 serving; off by default).

Some robots read a non-zero follow-gripper value when the gripper is fully closed (a per-arm zero offset, about
10% of the training robots, 0.02..0.2).  When the training data subtracts that zero (``robot_gripper_zero_table``:
``g' = max(g - zero, 0)``), serving must apply the same correction to every follow-gripper value that enters the
model and add it back to every follow-gripper value the model emits:

* the observed state (``follow1_pos[6]`` / ``follow2_pos[6]`` of ``obs["state"]``) -> subtract, clip at 0;
* the history rows of ``obs["physical_dynamics" | "pd" | "cb"]["hist_follow"]`` -> subtract, clip at 0
  (``hist_cmd`` is the master command: unchanged; the master gripper is not corrected);
* the committed RTC prefix: its follow rows come from the session plan cache, which already holds the corrected
  (model-space) follow plan, so no extra step; its command rows are master commands: unchanged;
* Task A output (follow targets) -> add the zero back to ``follow1_pos[:, 6]`` / ``follow2_pos[:, 6]``;
  Task B output (master commands): unchanged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

ENV_LEFT = "SERVE_FOLLOW_GRIPPER_ZERO_LEFT"
ENV_RIGHT = "SERVE_FOLLOW_GRIPPER_ZERO_RIGHT"
ENV_CLIENT = "SERVE_FOLLOW_GRIPPER_ZERO_CLIENT"
REQUEST_KEY = "follow_gripper_zero"
MAX_ABS_ZERO = (
    0.2  # deployment rule: a closed reading off by more than this is a hardware problem
)
ARMS = (("left", "follow1_pos"), ("right", "follow2_pos"))
GRIPPER_INDEX = 6  # [x, y, z, roll, pitch, yaw, gripper]
PD_HISTORY_KEYS = ("physical_dynamics", "pd", "cb")


class GripperZeroError(ValueError):
    code = "gripper_zero_invalid"


@dataclass(frozen=True)
class GripperZero:
    left: float
    right: float
    source: str  # "env" | "settings" | "request"

    def value(self, side: str) -> float:
        return self.left if side == "left" else self.right


def _parse(value: Any, name: str) -> float:
    try:
        z = float(value)
    except (TypeError, ValueError) as e:
        raise GripperZeroError(f"{name} must be a number, got {value!r}") from e
    if not np.isfinite(z) or abs(z) > MAX_ABS_ZERO:
        raise GripperZeroError(f"{name}={z} outside [-{MAX_ABS_ZERO}, {MAX_ABS_ZERO}]")
    return z


def _effective_settings(settings: Any = None) -> Any:
    if settings is not None:
        return settings
    try:
        from wall_x.inference.dual_head._reference.serving.settings import (
            current_serving_settings,
        )

        return current_serving_settings()
    except ImportError:
        return None


def from_env(settings: Any = None) -> Optional[GripperZero]:
    settings = _effective_settings(settings)
    left, right = os.environ.get(ENV_LEFT), os.environ.get(ENV_RIGHT)
    if left is not None or right is not None:
        return GripperZero(
            _parse(left or 0.0, ENV_LEFT), _parse(right or 0.0, ENV_RIGHT), "env"
        )
    if settings is not None:
        s_left = getattr(settings, "follow_gripper_zero_left", None)
        s_right = getattr(settings, "follow_gripper_zero_right", None)
        if s_left is not None or s_right is not None:
            return GripperZero(
                _parse(s_left or 0.0, ENV_LEFT),
                _parse(s_right or 0.0, ENV_RIGHT),
                "settings",
            )
    return None


def configured_path(settings: Any = None) -> Optional[str]:
    gz = from_env(settings=settings)
    if gz is None:
        return None
    return f"{gz.source}:{gz.left},{gz.right}"


def client_override_enabled(settings: Any = None) -> bool:
    settings = _effective_settings(settings)
    if ENV_CLIENT in os.environ:
        return os.environ.get(ENV_CLIENT, "0") == "1"
    if (
        settings is not None
        and getattr(settings, "follow_gripper_zero_client", None) is not None
    ):
        return bool(settings.follow_gripper_zero_client)
    return False


def enabled(settings: Any = None) -> bool:
    return from_env(settings=settings) is not None or client_override_enabled(
        settings=settings
    )


def resolve(obs: Dict[str, Any], settings: Any = None) -> Optional[GripperZero]:
    """The zero of this request (None = no correction)."""
    req = obs.get(REQUEST_KEY) if isinstance(obs, dict) else None
    if req is None:
        return from_env(settings=settings)
    if not client_override_enabled(settings=settings):
        raise GripperZeroError(
            f"obs['{REQUEST_KEY}'] sent but the server does not accept it "
            f"({ENV_CLIENT} is not 1)"
        )
    if not isinstance(req, dict) or "left" not in req or "right" not in req:
        raise GripperZeroError(
            f"obs['{REQUEST_KEY}'] must be {{'left': z, 'right': z}}"
        )
    return GripperZero(
        _parse(req["left"], f"{REQUEST_KEY}.left"),
        _parse(req["right"], f"{REQUEST_KEY}.right"),
        "request",
    )


def _correct_row(
    row: Dict[str, Any], z: GripperZero, where: str
) -> Tuple[Dict[str, Any], Dict[str, list]]:
    out = dict(row)
    raw, cor = [], []
    for side, key in ARMS:
        if out.get(key) is None:
            raise GripperZeroError(f"{where} has no {key}")
        v = np.array(out[key], dtype=np.float64).reshape(-1)
        if v.size <= GRIPPER_INDEX or not np.isfinite(v[GRIPPER_INDEX]):
            raise GripperZeroError(f"{where}['{key}'] has no finite gripper value")
        raw.append(float(v[GRIPPER_INDEX]))
        v[GRIPPER_INDEX] = max(v[GRIPPER_INDEX] - z.value(side), 0.0)
        cor.append(float(v[GRIPPER_INDEX]))
        out[key] = v
    return out, {"raw": raw, "corrected": cor}


def correct_obs(
    obs: Dict[str, Any], z: GripperZero
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """A corrected shallow copy of the request (the client's dicts are never mutated: the recorder writes them)."""
    out = dict(obs)
    out.pop(REQUEST_KEY, None)
    out["state"], st = _correct_row(obs["state"], z, "obs['state']")
    info = {
        "left": z.left,
        "right": z.right,
        "source": z.source,
        "state_raw": st["raw"],
        "state_corrected": st["corrected"],
        "history_rows": 0,
        "output_restored": False,
    }
    for key_name in PD_HISTORY_KEYS:
        blk = obs.get(key_name)
        if isinstance(blk, dict) and blk.get("hist_follow") is not None:
            rows = list(blk["hist_follow"])
            new_blk = dict(blk)
            new_blk["hist_follow"] = [
                (
                    _correct_row(r, z, f"obs[{key_name!r}]['hist_follow'][{i}]")[0]
                    if isinstance(r, dict)
                    else r
                )
                for i, r in enumerate(rows)
            ]
            out[key_name] = new_blk
            info["history_rows"] = len(rows)
    return out, info


def restore_follow_output(
    serialized: Dict[str, Any], z: GripperZero, info: Dict[str, Any]
) -> None:
    """Task A: the emitted follow targets go back to the robot's raw gripper reading (add the zero)."""
    for side, key in ARMS:
        if key not in serialized:
            raise GripperZeroError(f"Task A output has no {key}")
        a = np.array(serialized[key], dtype=np.float64)
        if a.ndim != 2 or a.shape[1] <= GRIPPER_INDEX:
            raise GripperZeroError(
                f"Task A output {key} has shape {a.shape}, expected [T, 7]"
            )
        a[:, GRIPPER_INDEX] += z.value(side)
        serialized[key] = a.tolist()
    info["output_restored"] = True
