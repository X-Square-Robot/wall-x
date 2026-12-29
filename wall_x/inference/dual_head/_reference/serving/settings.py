"""Per-instance and per-request serving settings without mutating ``os.environ``.

Replaces process-global environment variable toggling with:
1. ``ServingSettings``: immutable/copyable configuration dataclass carried on ``WallXPolicy``
   and scoped per request via a ``ContextVar`` (``current_serving_settings`` / ``use_serving_settings``).
2. ``EndpointProfileConfig`` + ``EndpointProfileProxy``: co-hosted endpoint adapter that binds
   a secondary WebSocket port to an optional ``RuntimeContext`` profile + ``ServingSettings``
   overlay + scoped connection IDs without duplicating GPU weights or mutating ``os.environ``.
"""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional

_UNSET = object()


def _opt_bool(val: Optional[str]) -> Optional[bool]:
    if val is None or val.strip() == "":
        return None
    return val.strip().lower() not in ("0", "false", "no", "off")


def _opt_float(val: Optional[str]) -> Optional[float]:
    if val is None or val.strip() == "":
        return None
    return float(val.strip())


def _opt_int(val: Optional[str]) -> Optional[int]:
    if val is None or val.strip() == "":
        return None
    return int(val.strip())


def _first_env(*names: str) -> Optional[str]:
    for name in names:
        val = os.environ.get(name)
        if val is not None and val.strip() != "":
            return val.strip()
    return None


@dataclass(frozen=True)
class ServingSettings:
    """Explicit serving settings resolved without mutating ``os.environ``."""

    pd_task: Optional[str] = None
    pd_rtc: Optional[bool] = None
    pd_ctrl_id: Optional[int] = None
    pd_advertised_trained_delay_max: Optional[int] = None
    pd_anti_windup_config_file: Optional[str] = None
    pd_anti_windup_pos_m: Optional[float] = None
    pd_anti_windup_rot_rad: Optional[float] = None
    force_no_rtc: bool = False
    desktop_state_mask: Optional[bool] = None
    prompt_dataset_family: Optional[str] = None
    zero_ex_vy: bool = True
    yam_grasp_frame: bool = False
    grip_max: Optional[float] = None
    follow_gripper_zero_left: Optional[float] = None
    follow_gripper_zero_right: Optional[float] = None
    follow_gripper_zero_client: bool = True
    control_context_file: Optional[str] = None
    control_context_sha256: Optional[str] = None
    control_context_client: bool = True
    control_context_kept_params: Optional[str] = None
    noise_policy: Optional[str] = None
    service_id: Optional[str] = None
    record_dir: Optional[str] = None
    per_turn_think: Optional[bool] = False
    auto_capitalize_instruction: Optional[bool] = None
    wire_compat_legacy_cb: bool = True
    max_concurrent_robots: int = 4
    session_idle_ttl_s: float = 60.0
    max_inflight_per_robot: int = 2
    max_inflight_requests: Optional[int] = None
    queue_wait_timeout_ms: float = 500.0

    @property
    def cb_task(self) -> Optional[str]:
        return self.pd_task

    @property
    def cb_rtc(self) -> Optional[bool]:
        return self.pd_rtc

    @property
    def cb_ctrl_id(self) -> Optional[int]:
        return self.pd_ctrl_id

    @property
    def cb_advertised_trained_delay_max(self) -> Optional[int]:
        return self.pd_advertised_trained_delay_max

    @property
    def gripper_zero_left(self) -> Optional[float]:
        return self.follow_gripper_zero_left

    @property
    def gripper_zero_right(self) -> Optional[float]:
        return self.follow_gripper_zero_right

    @property
    def gripper_zero_client(self) -> bool:
        return self.follow_gripper_zero_client

    def replace(self, **changes: Any) -> "ServingSettings":
        mapped = dict(changes)
        if (
            "cb_advertised_trained_delay_max" in mapped
            and "pd_advertised_trained_delay_max" not in mapped
        ):
            mapped["pd_advertised_trained_delay_max"] = mapped.pop(
                "cb_advertised_trained_delay_max"
            )
        if "gripper_zero_left" in mapped and "follow_gripper_zero_left" not in mapped:
            mapped["follow_gripper_zero_left"] = mapped.pop("gripper_zero_left")
        if "gripper_zero_right" in mapped and "follow_gripper_zero_right" not in mapped:
            mapped["follow_gripper_zero_right"] = mapped.pop("gripper_zero_right")
        if (
            "gripper_zero_client" in mapped
            and "follow_gripper_zero_client" not in mapped
        ):
            mapped["follow_gripper_zero_client"] = mapped.pop("gripper_zero_client")
        if (
            "control_context_client_override" in mapped
            and "control_context_client" not in mapped
        ):
            mapped["control_context_client"] = bool(
                mapped.pop("control_context_client_override")
            )
        if (
            "gripper_zero_client_override" in mapped
            and "follow_gripper_zero_client" not in mapped
        ):
            mapped["follow_gripper_zero_client"] = bool(
                mapped.pop("gripper_zero_client_override")
            )
        return replace(self, **mapped)

    @classmethod
    def from_env(cls) -> "ServingSettings":
        """Snapshot explicit environment overrides without writing back to ``os.environ``."""
        dmask = _opt_bool(_first_env("SERVE_DESKTOP_STATE_MASK"))
        zvy = _opt_bool(_first_env("SERVE_ZERO_EX_VY"))
        yam_gf = _opt_bool(_first_env("SERVE_YAM_GRASP_FRAME"))
        fno_rtc = _opt_bool(_first_env("SERVE_FORCE_NO_RTC"))
        gz_cli = _opt_bool(
            _first_env("SERVE_FOLLOW_GRIPPER_ZERO_CLIENT", "SERVE_GRIPPER_ZERO_CLIENT")
        )
        cc_cli = _opt_bool(_first_env("SERVE_CONTROL_CONTEXT_CLIENT"))
        max_robots = _opt_int(_first_env("SERVE_MAX_CONCURRENT_ROBOTS"))
        idle_ttl = _opt_float(_first_env("SERVE_SESSION_IDLE_TTL_S"))
        inflight_robot = _opt_int(_first_env("SERVE_MAX_INFLIGHT_PER_ROBOT"))
        inflight_total = _opt_int(_first_env("SERVE_MAX_INFLIGHT_REQUESTS"))
        q_wait = _opt_float(_first_env("SERVE_QUEUE_WAIT_TIMEOUT_MS"))
        return cls(
            pd_task=_first_env("SERVE_PD_TASK", "SERVE_CB_TASK"),
            pd_rtc=_opt_bool(_first_env("SERVE_PD_RTC", "SERVE_CB_RTC")),
            pd_ctrl_id=_opt_int(_first_env("SERVE_PD_CTRL_ID", "SERVE_CB_CTRL_ID")),
            pd_advertised_trained_delay_max=_opt_int(
                _first_env(
                    "SERVE_PD_ADVERTISED_TRAINED_DELAY_MAX",
                    "SERVE_CB_ADVERTISED_TRAINED_DELAY_MAX",
                )
            ),
            pd_anti_windup_config_file=_first_env(
                "SERVE_PD_ANTI_WINDUP_CONFIG_FILE", "SERVE_CB_ANTI_WINDUP_CONFIG_FILE"
            ),
            pd_anti_windup_pos_m=_opt_float(
                _first_env("SERVE_PD_ANTI_WINDUP_POS_M", "SERVE_CB_ANTI_WINDUP_POS_M")
            ),
            pd_anti_windup_rot_rad=_opt_float(
                _first_env(
                    "SERVE_PD_ANTI_WINDUP_ROT_RAD", "SERVE_CB_ANTI_WINDUP_ROT_RAD"
                )
            ),
            force_no_rtc=bool(fno_rtc) if fno_rtc is not None else False,
            desktop_state_mask=None if dmask is None else bool(dmask),
            prompt_dataset_family=_first_env("SERVE_PROMPT_DATASET_FAMILY"),
            zero_ex_vy=True if zvy is None else bool(zvy),
            yam_grasp_frame=bool(yam_gf) if yam_gf is not None else False,
            grip_max=_opt_float(_first_env("SERVE_GRIP_MAX", "X2_GRIP_MAX")),
            follow_gripper_zero_left=_opt_float(
                _first_env("SERVE_FOLLOW_GRIPPER_ZERO_LEFT")
            ),
            follow_gripper_zero_right=_opt_float(
                _first_env("SERVE_FOLLOW_GRIPPER_ZERO_RIGHT")
            ),
            follow_gripper_zero_client=bool(gz_cli) if gz_cli is not None else True,
            control_context_file=_first_env("SERVE_CONTROL_CONTEXT_FILE"),
            control_context_sha256=_first_env("SERVE_CONTROL_CONTEXT_SHA256"),
            control_context_client=bool(cc_cli) if cc_cli is not None else True,
            control_context_kept_params=_first_env("SERVE_CONTROL_CONTEXT_KEPT_PARAMS"),
            noise_policy=_first_env("SERVE_NOISE_POLICY"),
            service_id=_first_env("SERVE_NOISE_SERVICE_ID"),
            record_dir=_first_env("SERVE_RECORD_DIR"),
            per_turn_think=bool(_opt_bool(_first_env("SERVE_PER_TURN_THINK"))),
            auto_capitalize_instruction=_opt_bool(
                _first_env("SERVE_AUTO_CAPITALIZE_INSTRUCTION")
            ),
            wire_compat_legacy_cb=_opt_bool(_first_env("SERVE_WIRE_COMPAT_LEGACY_CB"))
            is not False,
            max_concurrent_robots=max(1, max_robots) if max_robots is not None else 4,
            session_idle_ttl_s=float(idle_ttl) if idle_ttl is not None else 60.0,
            max_inflight_per_robot=(
                max(1, inflight_robot) if inflight_robot is not None else 2
            ),
            max_inflight_requests=(
                max(1, inflight_total) if inflight_total is not None else None
            ),
            queue_wait_timeout_ms=max(1.0, q_wait) if q_wait is not None else 500.0,
        )


_CURRENT_SETTINGS: ContextVar[Optional[ServingSettings]] = ContextVar(
    "wall_x.inference.dual_head._reference_current_serving_settings", default=None
)


def current_serving_settings() -> Optional[ServingSettings]:
    return _CURRENT_SETTINGS.get()


@contextmanager
def use_serving_settings(base: Optional[ServingSettings] = None, **overrides: Any):
    """Bind ``ServingSettings`` for the current call scope without touching ``os.environ``."""
    active = (
        base if base is not None else (_CURRENT_SETTINGS.get() or ServingSettings())
    )
    if overrides:
        active = active.replace(**overrides)
    token = _CURRENT_SETTINGS.set(active)
    try:
        yield active
    finally:
        _CURRENT_SETTINGS.reset(token)


@dataclass(frozen=True)
class EndpointProfileConfig:
    """Configuration for a co-hosted secondary WebSocket endpoint sharing one loaded policy."""

    port: int = 0
    name: str = ""
    norm_key: Any = _UNSET
    norm_dataset_key: Any = _UNSET
    prompt_dataset_family: Any = _UNSET
    embodiment_type: Any = _UNSET
    robot_type: Any = _UNSET
    robot_id: Any = _UNSET
    end_effector_type: Any = _UNSET
    yam_grasp_frame: Optional[bool] = None
    grip_max: Optional[float] = None
    zero_ex_vy: Optional[bool] = None
    pd_ctrl_id: Optional[int] = None
    control_context_file: Optional[str] = None
    clear_control_context: bool = False
    service_id: Optional[str] = None
    record_dir: Optional[str] = None
    runtime_profile: Optional[Dict[str, Any]] = None
    settings_overrides: Optional[Dict[str, Any]] = None

    def resolved_runtime_profile(self) -> Dict[str, Any]:
        prof = dict(self.runtime_profile or {})
        for field_name in (
            "norm_key",
            "norm_dataset_key",
            "prompt_dataset_family",
            "embodiment_type",
            "robot_type",
            "robot_id",
            "end_effector_type",
        ):
            val = getattr(self, field_name)
            if val is not _UNSET and field_name not in prof:
                prof[field_name] = val
        return prof

    def resolved_settings_overrides(self) -> Dict[str, Any]:
        ov = dict(self.settings_overrides or {})
        if (
            self.prompt_dataset_family is not _UNSET
            and "prompt_dataset_family" not in ov
        ):
            ov["prompt_dataset_family"] = self.prompt_dataset_family
        if self.yam_grasp_frame is not None and "yam_grasp_frame" not in ov:
            ov["yam_grasp_frame"] = bool(self.yam_grasp_frame)
        if self.grip_max is not None and "grip_max" not in ov:
            ov["grip_max"] = float(self.grip_max)
        if self.zero_ex_vy is not None and "zero_ex_vy" not in ov:
            ov["zero_ex_vy"] = bool(self.zero_ex_vy)
        if self.pd_ctrl_id is not None and "pd_ctrl_id" not in ov:
            ov["pd_ctrl_id"] = int(self.pd_ctrl_id)
        if self.clear_control_context:
            ov.setdefault("control_context_file", "")
            ov.setdefault("control_context_sha256", "")
        elif self.control_context_file is not None and "control_context_file" not in ov:
            ov["control_context_file"] = self.control_context_file
        if self.service_id is not None and "service_id" not in ov:
            ov["service_id"] = self.service_id
        if self.record_dir is not None and "record_dir" not in ov:
            ov["record_dir"] = self.record_dir
        return ov


class EndpointProfileProxy:
    """Share one GPU policy across an extra WebSocket port with isolated sessions & profile."""

    def __init__(
        self,
        base_policy: Any,
        config: EndpointProfileConfig,
        base_settings: Optional[ServingSettings] = None,
    ) -> None:
        self._base = base_policy
        self._config = config
        self._base_settings = base_settings
        self._peer_cc_loaded = False
        self._peer_cc: Any = None

    def _scoped_cid(self, connection_id: Any) -> str:
        tag = self._config.name or "port"
        return f"ep:{tag}:{self._config.port}:{connection_id}"

    def _resolve_peer_cc(self):
        if self._config.clear_control_context:
            return True, None
        if self._config.control_context_file:
            if not self._peer_cc_loaded:
                from wall_x.inference.dual_head._reference.serving import (
                    control_context as ccm,
                )

                mw = getattr(self._base, "model_wrapper", None)
                cfg = getattr(mw, "config", None)
                emb = getattr(cfg, "embodiment_type", None) or "DESKTOP"
                self._peer_cc = ccm.load_file(
                    self._config.control_context_file, emb, None
                )
                self._peer_cc_loaded = True
            return True, self._peer_cc
        return False, None

    @contextmanager
    def _endpoint_scope(self):
        with ExitStack() as stack:
            base_st = (
                self._base_settings
                or getattr(self._base, "settings", None)
                or current_serving_settings()
                or ServingSettings()
            )
            overrides = self._config.resolved_settings_overrides()
            stack.enter_context(use_serving_settings(base_st, **overrides))
            rc = getattr(self._base, "runtime_context", None)
            rt_prof = self._config.resolved_runtime_profile()
            if rc is not None and rt_prof:
                stack.enter_context(rc.use(rt_prof))

            mw = getattr(self._base, "model_wrapper", None)
            pd = (
                getattr(mw, "pd", None) or getattr(mw, "cb", None)
                if mw is not None
                else None
            )
            saved_ctrl_id = getattr(pd, "ctrl_id", _UNSET) if pd is not None else _UNSET
            saved_cc = (
                getattr(pd, "control_context", _UNSET) if pd is not None else _UNSET
            )
            override_cc, target_cc = self._resolve_peer_cc()
            try:
                if pd is not None:
                    if (
                        self._config.pd_ctrl_id is not None
                        and saved_ctrl_id is not _UNSET
                    ):
                        pd.ctrl_id = int(self._config.pd_ctrl_id)
                    if override_cc and saved_cc is not _UNSET:
                        pd.control_context = target_cc
                yield
            finally:
                if pd is not None:
                    if (
                        self._config.pd_ctrl_id is not None
                        and saved_ctrl_id is not _UNSET
                    ):
                        pd.ctrl_id = saved_ctrl_id
                    if override_cc and saved_cc is not _UNSET:
                        pd.control_context = saved_cc

    @property
    def model_wrapper(self):
        return getattr(self._base, "model_wrapper", None)

    @property
    def settings(self) -> ServingSettings:
        base_st = (
            self._base_settings
            or getattr(self._base, "settings", None)
            or ServingSettings()
        )
        overrides = self._config.resolved_settings_overrides()
        return base_st.replace(**overrides) if overrides else base_st

    @property
    def metadata(self) -> Dict[str, Any]:
        with self._endpoint_scope():
            return dict(self._base.metadata)

    def weights_status(self) -> Dict[str, Any]:
        fn = getattr(self._base, "weights_status", None)
        return fn() if callable(fn) else {}

    def inference_config(self) -> Dict[str, Any]:
        with self._endpoint_scope():
            fn = getattr(self._base, "inference_config", None)
            return fn() if callable(fn) else {}

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        with self._endpoint_scope():
            return self._base.infer(obs)

    def infer_session(
        self, obs: Dict[str, Any], connection_id: Any = None
    ) -> Dict[str, Any]:
        with self._endpoint_scope():
            fn = getattr(self._base, "infer_session", None)
            if callable(fn) and connection_id is not None:
                return fn(obs, self._scoped_cid(connection_id))
            return self._base.infer(obs)

    def infer_batch(self, obs_list: list, skip_serialize: bool = False) -> list:
        with self._endpoint_scope():
            return self._base.infer_batch(obs_list, skip_serialize=skip_serialize)

    def close_session(self, connection_id: Any) -> None:
        fn = getattr(self._base, "close_session", None)
        if callable(fn):
            fn(self._scoped_cid(connection_id))

    def reset(self) -> None:
        reset_fn = getattr(self._base, "reset", None)
        if callable(reset_fn):
            reset_fn()
