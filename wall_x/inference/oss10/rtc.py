"""Physical committed prefixes for public_v2, serialized by the engine lock."""

import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from . import form2
from .protocol import RequestError, validate


def _commands(value, profile=None):
    if isinstance(value, dict):
        columns = []
        for arm in form2.ARMS:
            fields = value[arm]
            form2._fields(fields, ("position", "rotation_rpy", "gripper"))
            for key, width in (("position", 3), ("rotation_rpy", 3), ("gripper", 1)):
                col = form2._physical(fields[key])
                if width == 1 and col.ndim == 1:
                    col = col[:, None]
                if col.ndim != 2 or col.shape[1] != width:
                    raise ValueError("Invalid action shape")
                columns.append(col)
        return np.concatenate(columns, axis=1)
    if isinstance(value, list) and value and isinstance(value[0], dict):
        rows = [
            form2._state(
                row,
                profile=(
                    form2.requested_profile(profile) if profile else form2._ARMS_PROFILE
                ),
                wire=True,
            )
            for row in value
        ]
        return np.stack([np.r_[r["follow1_pos"], r["follow2_pos"]] for r in rows])
    return form2._physical(value)


@dataclass
class Prefix:
    commands: np.ndarray
    follow: np.ndarray
    body: dict

    @property
    def delay(self):
        return len(self.commands) - 1

    def conditioning(self, robot, *, yam=False):
        from wall_x.inference.dual_head._dataset.physical_dynamics.blocks import PIN_ROW

        poses = []
        for row in self.commands:
            frame = dict(
                follow1_pos=row[:7].astype(float), follow2_pos=row[7:].astype(float)
            )
            if yam:
                from wall_x.inference.dual_head.wire import yam_pose

                frame = {k: yam_pose(v) for k, v in frame.items()}
            state = robot.state_to_robot_state_action_data(frame)
            poses.append(np.asarray(state.agent_pos, dtype=float).reshape(26))
        return dict(
            d=len(poses),
            pin=PIN_ROW,
            prefix_follow=self.follow,
            prefix_cmd=np.stack(poses),
        )


@dataclass
class Plan:
    created: float
    scope: tuple
    commands: np.ndarray
    follow: np.ndarray
    body: dict

    def resolve(self, value, delay):
        with validate(
            "invalid_request", "Expected an aligned Form 2 arm trajectory or [N,14]"
        ):
            if isinstance(value, list) and len(value) > len(self.commands):
                raise ValueError("Trajectory exceeds the action horizon")
            rows = _commands(value, self.scope[0])
            if (
                rows.ndim != 2
                or rows.shape[1] != 14
                or not np.isfinite(rows).all()
                or len(rows) < delay
            ):
                raise ValueError("Invalid command sequence")
            other = {}
            if isinstance(value, dict):
                other = {
                    k: form2._physical(v)
                    for k, v in value.items()
                    if k not in form2.ARMS
                }
            if len(rows) == len(self.commands) and np.array_equal(rows[-2], rows[-1]):
                if any(
                    v.ndim == 0
                    or len(v) != len(rows)
                    or not np.array_equal(v[-1], v[-2])
                    for v in other.values()
                ):
                    raise ValueError("Expected the terminal body repeat")
                rows = rows[:-1]
                other = {k: v[:-1] for k, v in other.items()}
        matches = []
        for start in range(1, len(self.commands) - len(rows) + 1):
            stop = start + len(rows)
            if not np.allclose(rows, self.commands[start:stop], atol=5e-5, rtol=0):
                continue
            if any(
                k not in self.body
                or v.shape != self.body[k][start - 1 : stop - 1].shape
                or not np.allclose(
                    v, self.body[k][start - 1 : stop - 1], atol=5e-5, rtol=0
                )
                for k, v in other.items()
            ):
                continue
            matches.append(start - 1)
        if len(matches) != 1:
            raise RequestError(
                "rtc_prefix_mismatch",
                "Expected a unique committed slice of the last valid plan",
            )
        offset = matches[0]
        end = offset + delay + 1
        return Prefix(
            self.commands[offset:end].copy(),
            self.follow[offset:end].copy(),
            {k: v[offset : end - 1].copy() for k, v in self.body.items()},
        )


class Plans:
    """One last successful plan per session. Call under the inference lock."""

    def __init__(self, limit, ttl=10.0, capacity=64):
        self.limit = limit
        self.ttl = ttl
        self.capacity = capacity
        self.entries = OrderedDict()

    def begin(self, request, scope):
        sid = request.get("session_id")
        if sid is not None and (
            not isinstance(sid, str) or not sid.strip() or len(sid) > 128
        ):
            raise RequestError(
                "invalid_request",
                "Expected a nonempty session_id of at most 128 characters",
            )
        now = time.monotonic()
        while (
            self.entries and now - next(iter(self.entries.values())).created >= self.ttl
        ):
            self.entries.popitem(last=False)
        if request.get("use_rtc", False) is not True:
            return None
        if not sid:
            raise RequestError("invalid_request", "RTC requires session_id")
        delay = request.get("inference_delay")
        if (
            isinstance(delay, bool)
            or not isinstance(delay, int)
            or not 1 <= delay <= self.limit
        ):
            raise RequestError(
                "unsupported_capability",
                f"Expected inference_delay from 1 to {self.limit}",
            )
        if request.get("rtc_mode", "training_time") != "training_time":
            raise RequestError(
                "unsupported_capability", "Only training_time RTC is supported"
            )
        keys = {"executed_trajectory", "prev_action_chunk"} & request.keys()
        if len(keys) != 1:
            raise RequestError("invalid_request", "Supply one committed trajectory")
        plan = self.entries.get(sid)
        if plan is None or plan.scope != scope:
            raise RequestError(
                "rtc_prefix_mismatch",
                "No matching active plan. Start with a synchronous request.",
            )
        prefix = plan.resolve(request[next(iter(keys))], delay)
        for k in ("inference_delay", "rtc_mode", "use_rtc", *keys):
            request.pop(k, None)
        return prefix

    def save(self, sid, scope, state, follow, reply, prefix):
        n = reply["valid_rows"]
        actions = reply["actions"]
        anchor = (
            np.r_[state["follow1_pos"], state["follow2_pos"]]
            if prefix is None
            else prefix.commands[0]
        )
        commands = np.vstack([anchor, _commands(actions)[:n]]).astype(np.float32)
        follow = follow[: n + 1].copy()
        if (
            follow.shape != (n + 1, 26)
            or not np.isfinite(follow[:, :20]).all()
            or not np.isfinite(commands).all()
        ):
            raise ValueError("Invalid physical plan")
        if prefix is not None:
            follow[1 : prefix.delay + 1] = prefix.follow[1:]
        body = {
            k: np.asarray(v[:n]).copy()
            for k, v in actions.items()
            if k not in form2.ARMS
        }
        self.entries[sid] = Plan(time.monotonic(), scope, commands, follow, body)
        self.entries.move_to_end(sid)
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)


def trained_limit(identity, cfg, horizon):
    """Training counts the current anchor in d. The protocol counts only future rows."""
    if "finetune_step" in identity:
        return min(identity.get("trained_max_inference_delay", 0), horizon - 2)
    limit = max(0, min(6, horizon - 2, cfg.rtc_max_delay - 1))
    if cfg.rtc_prob <= 0 or cfg.row_pin_prob <= 0:
        return 0
    return min(limit, identity.get("trained_max_inference_delay", limit))
