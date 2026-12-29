"""Surgical v24/v24.1 serving safeguards for gripper-G (1.89) and 26D mobile tail/approach.

Guards included (all bypassed automatically during ``_selfcheck`` or ``prenormalized`` requests):
  - Guard 2A: Clamp predicted & RTC-prefix gripper-G commands to physical ``[0.0, 1.52] rad``.
  - Guard 2B: Remap observed follow gripper-G readings in the mechanical full-open stop band
              ``[1.38, 1.52] -> [1.38, 1.87] rad`` ONLY when the loaded normalizer delta > 1.70
              (1.89 checkpoints; auto-bypasses when v24.2 restores 1.52). Never touches master ``cmd``.
  - Guard 3A: Near-step anchor re-centering + stationary deadband on 26D tail ``[height, head_yaw, head_pitch]``.
  - Guard 3B: Symmetric RTC anti-windup leash on ``tail_val[L+1:L+d, 3:6]``.
  - Guard 3C: Workspace envelope bounds on 26D ``ex_normal`` ``lift`` and ``head_pos``.
  - Guard 4 : Forward-shift delayed chassis approach onset in stationary ``26d-mobile`` mode.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

_SELFCHECK_BYPASS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "wall_x.inference.dual_head._reference_v24_selfcheck_bypass", default=False
)

_DEFAULT_GRIPPER_G_CLAMP_MIN = 0.0
_DEFAULT_GRIPPER_G_CLAMP_MAX = 1.52
_RAMP_DELTA_THRESHOLD = 1.70
_RAMP_START_RAD = 1.38
_RAMP_END_RAD = 1.52
_RAMP_TARGET_RAD = 1.87
_RAMP_SLOPE = (_RAMP_TARGET_RAD - _RAMP_START_RAD) / (_RAMP_END_RAD - _RAMP_START_RAD)

_TAIL_COLS = (23, 24, 25)  # height, head_yaw, head_pitch


def _env_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no")


def _parse_triplet_env(
    name: str, default: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    raw = os.environ.get(name)
    if not raw:
        return default
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 3:
        return default
    try:
        vals = tuple(float(x) for x in parts)
        if all(np.isfinite(vals)):
            return vals  # type: ignore[return-value]
    except ValueError:
        pass
    return default


@contextlib.contextmanager
def selfcheck_guard_scope(bypass: bool):
    """Bypass runtime safeguards inside ``_selfcheck`` or ``prenormalized`` requests."""
    tok = _SELFCHECK_BYPASS.set(bool(bypass))
    try:
        yield
    finally:
        _SELFCHECK_BYPASS.reset(tok)


def guards_bypassed(public_request: Any = None) -> bool:
    """Return True when runtime safeguards must stay inactive for strict golden parity."""
    if _SELFCHECK_BYPASS.get():
        return True
    if public_request is not None:
        if getattr(public_request, "normalization", None) == "prenormalized":
            return True
        if getattr(public_request, "skip_normalize", False):
            return True
    return False


def is_gripper_g_key(norm_key: Any) -> bool:
    """True for composite ``*/gripper-G`` embodiment normalizer keys (ex/x2/rd)."""
    if not isinstance(norm_key, str):
        return False
    return norm_key.strip().endswith("/gripper-G")


def gripper_g_clamp_bounds() -> Tuple[float, float]:
    """Return physical clamp bounds ``(lo, hi)`` for ``gripper-G`` commands."""
    lo = float(
        os.environ.get("SERVE_GRIPPER_G_CLAMP_MIN", str(_DEFAULT_GRIPPER_G_CLAMP_MIN))
    )
    hi = float(
        os.environ.get("SERVE_GRIPPER_G_CLAMP_MAX", str(_DEFAULT_GRIPPER_G_CLAMP_MAX))
    )
    return lo, hi


def gripper_g_clamp_active(norm_key: Any, *, public_request: Any = None) -> bool:
    """Return True when Guard 2A physical gripper clamp should apply."""
    if not _env_enabled("SERVE_GRIPPER_G_CLAMP_GUARD", True):
        return False
    if guards_bypassed(public_request):
        return False
    return is_gripper_g_key(norm_key)


def gripper_g_189_ramp_active(
    norm_key: Any, delta_val: Optional[float], *, public_request: Any = None
) -> bool:
    """Return True iff Guard 2B saturation ramp should apply (only for 1.89 delta checkpoints)."""
    if not _env_enabled("SERVE_GRIPPER_G_189_RAMP_GUARD", False):
        return False
    if guards_bypassed(public_request):
        return False
    if not is_gripper_g_key(norm_key):
        return False
    if delta_val is None or not np.isfinite(delta_val):
        return False
    return float(delta_val) > _RAMP_DELTA_THRESHOLD


def remap_gripper_g_189_open_np(vals: np.ndarray) -> np.ndarray:
    """Piecewise-linear ramp mapping physical ``(1.38, 1.52] -> (1.38, 1.87]``; ``<=1.38`` exact."""
    arr = np.asarray(vals)
    out = arr.copy()
    mask = np.isfinite(arr) & (arr > _RAMP_START_RAD)
    if np.any(mask):
        capped = np.minimum(arr[mask], _RAMP_END_RAD)
        out[mask] = _RAMP_START_RAD + (capped - _RAMP_START_RAD) * _RAMP_SLOPE
    return out


def remap_gripper_g_189_open_torch(vals: torch.Tensor) -> torch.Tensor:
    """Torch counterpart of :func:`remap_gripper_g_189_open_np`, preserving exact ``<=1.38`` values."""
    mask = torch.isfinite(vals) & (vals > _RAMP_START_RAD)
    if not bool(mask.any()):
        return vals
    out = vals.clone()
    capped = torch.clamp(out[mask], max=_RAMP_END_RAD)
    out[mask] = _RAMP_START_RAD + (capped - _RAMP_START_RAD) * _RAMP_SLOPE
    return out


def clamp_gripper_g_tensor_inplace(
    arr: Any, cols: Sequence[int] = (9, 19), row_slice: slice = slice(None)
) -> bool:
    """Clamp Torch tensor gripper columns to ``[lo, hi]``; return True if any value changed."""
    if not torch.is_tensor(arr) or arr.ndim < 2:
        return False
    lo, hi = gripper_g_clamp_bounds()
    changed = False
    for c in cols:
        if arr.shape[-1] <= c:
            continue
        sub = arr[..., row_slice, c]
        fin = torch.isfinite(sub)
        if not bool(fin.any()):
            continue
        over = fin & ((sub < lo) | (sub > hi))
        if bool(over.any()):
            clamped = sub.clone()
            clamped[fin] = torch.clamp(sub[fin], min=lo, max=hi)
            arr[..., row_slice, c] = clamped
            changed = True
    return changed


def clamp_gripper_g_np_inplace(
    arr: Any, cols: Sequence[int] = (9, 19), row_slice: slice = slice(None)
) -> bool:
    """Clamp NumPy array gripper columns to ``[lo, hi]`` (preserving NaNs); return True if changed."""
    if not isinstance(arr, np.ndarray) or arr.ndim < 2:
        return False
    lo, hi = gripper_g_clamp_bounds()
    changed = False
    for c in cols:
        if arr.shape[-1] <= c:
            continue
        sub = arr[..., row_slice, c]
        fin = np.isfinite(sub)
        if not np.any(fin):
            continue
        over = fin & ((sub < lo) | (sub > hi))
        if np.any(over):
            clamped = sub.copy()
            clamped[fin] = np.clip(sub[fin], lo, hi)
            arr[..., row_slice, c] = clamped
            changed = True
    return changed


def clamp_gripper_g_serialized(
    serialized: Dict[str, Any],
    *,
    norm_key: Any,
    expected_action_horizon: int = 32,
    committed_d: int = 0,
    public_request: Any = None,
) -> Dict[str, Any]:
    """Guard 2A on serialized Form-1 wire outputs (``follow1_pos``, ``follow2_pos``, ``action_pred``)."""
    if not isinstance(serialized, dict) or not gripper_g_clamp_active(
        norm_key, public_request=public_request
    ):
        return serialized
    lo, hi = gripper_g_clamp_bounds()
    for key in ("follow1_pos", "follow2_pos"):
        rows = serialized.get(key)
        if rows is None or len(rows) == 0:
            continue
        is_list = isinstance(rows, list)
        orig_dtype = rows.dtype if isinstance(rows, np.ndarray) else None
        arr = np.asarray(rows, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 7:
            continue
        n_rows = arr.shape[0]
        if n_rows == expected_action_horizon:
            start_idx = max(0, int(committed_d) - 1)
        else:
            start_idx = max(1, int(committed_d))
        if start_idx >= n_rows:
            continue
        if clamp_gripper_g_np_inplace(
            arr, cols=(6,), row_slice=slice(start_idx, n_rows)
        ):
            if is_list:
                serialized[key] = arr.tolist()
            elif orig_dtype is not None:
                serialized[key] = arr.astype(orig_dtype)
            else:
                serialized[key] = arr
    ap = serialized.get("action_pred")
    if ap is not None and len(ap) > 0:
        is_list_ap = isinstance(ap, list)
        orig_dtype_ap = ap.dtype if isinstance(ap, np.ndarray) else None
        ap_arr = np.asarray(ap, dtype=np.float64)
        if ap_arr.ndim == 2 and ap_arr.shape[1] >= 14:
            start_ap = (
                max(0, int(committed_d) - 1)
                if ap_arr.shape[0] == expected_action_horizon
                else max(1, int(committed_d))
            )
            if start_ap < ap_arr.shape[0] and clamp_gripper_g_np_inplace(
                ap_arr, cols=(6, 13), row_slice=slice(start_ap, ap_arr.shape[0])
            ):
                if is_list_ap:
                    serialized["action_pred"] = ap_arr.tolist()
                elif orig_dtype_ap is not None:
                    serialized["action_pred"] = ap_arr.astype(orig_dtype_ap)
                else:
                    serialized["action_pred"] = ap_arr
    return serialized


def normalizer_propri_gripper_delta(
    normalizer_propri: Any, dataset_name: str
) -> Optional[float]:
    """Extract max loaded gripper span from ``normalizer_propri`` for ``dataset_name``."""
    if normalizer_propri is None or not dataset_name:
        return None
    delta_map = getattr(normalizer_propri, "delta", None)
    if delta_map is None or dataset_name not in delta_map:
        return None
    d_vec = delta_map[dataset_name]
    if not torch.is_tensor(d_vec) or d_vec.shape[-1] < 20:
        return None
    return float(max(d_vec[..., 9].max().item(), d_vec[..., 19].max().item()))


def pd_norm_gripper_delta(pd_norm: Any) -> Optional[float]:
    """Extract max loaded follow-gripper span from a PhysicalDynamics normalizer instance."""
    if pd_norm is None:
        return None
    vals = []
    s_span = getattr(pd_norm, "S_span", None)
    if isinstance(s_span, np.ndarray) and s_span.ndim == 2 and s_span.shape[1] >= 20:
        vals.extend([float(s_span[:, 9].max()), float(s_span[:, 19].max())])
    g_span = getattr(pd_norm, "G_span", None)
    if isinstance(g_span, np.ndarray) and g_span.ndim == 1 and g_span.shape[0] >= 20:
        vals.extend([float(g_span[9]), float(g_span[19])])
    return max(vals) if vals else None


def apply_pd_build_gripper_guards(
    follow: np.ndarray,
    cmd: np.ndarray,
    st_arr: np.ndarray,
    L: int,
    d: int,
    has_prefix: bool,
    dataset_name: str,
    pd_norm: Any,
    *,
    public_request: Any = None,
) -> None:
    """Apply Guard 2A prefix clamp then Guard 2B follow ramp inside ``PdServing.build()``."""
    if (
        has_prefix
        and int(d) > 0
        and gripper_g_clamp_active(dataset_name, public_request=public_request)
    ):
        if int(d) > 1:
            clamp_gripper_g_np_inplace(
                follow, cols=(9, 19), row_slice=slice(L + 1, L + int(d))
            )
        clamp_gripper_g_np_inplace(cmd, cols=(9, 19), row_slice=slice(L, L + int(d)))

    delta_g = pd_norm_gripper_delta(pd_norm)
    if gripper_g_189_ramp_active(dataset_name, delta_g, public_request=public_request):
        for col in (9, 19):
            if follow.shape[1] > col:
                follow[:, col] = remap_gripper_g_189_open_np(follow[:, col])


def apply_tail_rtc_leash_np(
    tail_val: np.ndarray,
    st_arr: np.ndarray,
    L: int,
    d: int,
    has_prefix: bool,
    *,
    public_request: Any = None,
) -> bool:
    """Guard 3B: clamp RTC prefix ``tail_val[L+1:L+d, 3:6]`` symmetrically around current ``obs_tail``."""
    if not (has_prefix and int(d) > 1):
        return False
    if not _env_enabled("SERVE_TAIL_ANTI_WINDUP", True) or guards_bypassed(
        public_request
    ):
        return False
    if tail_val.ndim != 2 or tail_val.shape[1] < 6 or st_arr.shape[0] < 26:
        return False
    bounds = _parse_triplet_env("SERVE_TAIL_LEASH_BOUNDS", (0.015, 0.030, 0.030))
    pref = tail_val[L + 1 : L + int(d), 3:6]
    changed = False
    for j, leash in enumerate(bounds):
        if leash <= 0.0:
            continue
        anchor = float(st_arr[23 + j])
        if not np.isfinite(anchor):
            continue
        col = pref[:, j]
        fin = np.isfinite(col)
        if not np.any(fin):
            continue
        lo, hi = anchor - leash, anchor + leash
        clipped = np.clip(col[fin], lo, hi)
        if not np.array_equal(clipped, col[fin]):
            col[fin] = clipped
            changed = True
    return changed


def _apply_envelope_with_slew(
    curve: np.ndarray,
    obs_val: float,
    lo: float,
    hi: float,
    max_slew: float,
) -> np.ndarray:
    """Keep trajectory inside ``[lo, hi]`` when ``obs_val`` is inside, else block outward drift & slew-limit return."""
    if lo <= obs_val <= hi:
        return np.clip(curve, lo, hi)
    if obs_val < lo:
        out = np.clip(curve, obs_val, hi)
        prev = obs_val
        for k in range(len(out)):
            if out[k] > lo and prev < lo:
                out[k] = min(lo, prev + max_slew)
            elif out[k] - prev > max_slew:
                out[k] = prev + max_slew
            prev = float(out[k])
        return out
    # obs_val > hi
    out = np.clip(curve, lo, obs_val)
    prev = obs_val
    for k in range(len(out)):
        if out[k] < hi and prev > hi:
            out[k] = max(hi, prev - max_slew)
        elif prev - out[k] > max_slew:
            out[k] = prev - max_slew
        prev = float(out[k])
    return out


def apply_tail_antidrift_guard(
    predict_action: Any,
    obs_state_26: np.ndarray,
    dof_mask_26: Optional[np.ndarray],
    *,
    dataset_key: Any,
    follow_abs: Optional[np.ndarray] = None,
    public_request: Any = None,
) -> Dict[str, Any]:
    """Guards 3A & 3C on ``ex_normal`` active tail dims ``[height, head_yaw, head_pitch]`` (cols 23:26).

    Must run BEFORE ``robot_state_action_data.save_action_data()`` so both Form-1 and Form-2
    responses AND ``_pd_follow_abs`` (for RTC prefix/history) stay strictly aligned.
    """
    info: Dict[str, Any] = {
        "applied": False,
        "recentered": [],
        "deadbanded": [],
        "clamped": [],
    }
    if not _env_enabled("SERVE_TAIL_ANTIDRIFT_GUARD", True) or guards_bypassed(
        public_request
    ):
        return info
    if str(dataset_key or "").split("/", 1)[0] != "ex_normal":
        return info
    if dof_mask_26 is None:
        return info
    dm = np.asarray(dof_mask_26, dtype=bool).reshape(-1)
    if dm.shape[0] < 26 or not bool(dm[23:26].any()):
        return info

    is_t = torch.is_tensor(predict_action)
    if is_t:
        pa_np = predict_action.detach().cpu().numpy().astype(np.float64, copy=True)
    else:
        pa_np = np.asarray(predict_action, dtype=np.float64).copy()
    if pa_np.ndim == 2:
        pa_np = pa_np[None, :, :]
    if pa_np.ndim != 3 or pa_np.shape[2] < 26 or pa_np.shape[1] < 1:
        return info

    obs_vec = np.asarray(obs_state_26, dtype=np.float64).reshape(-1)
    if obs_vec.shape[0] < 26:
        return info

    max_b = _parse_triplet_env("SERVE_TAIL_ANCHOR_MAX_BIAS", (0.008, 0.012, 0.012))
    dead_exec = _parse_triplet_env("SERVE_TAIL_DEADBAND_EXEC", (0.0035, 0.0035, 0.0035))
    dead_full = _parse_triplet_env("SERVE_TAIL_DEADBAND_FULL", (0.012, 0.015, 0.015))
    slew = _parse_triplet_env("SERVE_TAIL_SLEW_BOUNDS", (0.015, 0.030, 0.030))
    bounds = (
        (
            float(os.environ.get("SERVE_TAIL_LIFT_MIN", "0.22")),
            float(os.environ.get("SERVE_TAIL_LIFT_MAX", "0.65")),
        ),
        (
            float(os.environ.get("SERVE_TAIL_HEAD_YAW_MIN", "-0.35")),
            float(os.environ.get("SERVE_TAIL_HEAD_YAW_MAX", "0.35")),
        ),
        (
            float(os.environ.get("SERVE_TAIL_HEAD_PITCH_MIN", "0.05")),
            float(os.environ.get("SERVE_TAIL_HEAD_PITCH_MAX", "0.55")),
        ),
    )
    dim_names = ("lift", "head_yaw", "head_pitch")
    exec_idx = min(5, pa_np.shape[1] - 1)
    changed_any = False

    for j, col in enumerate(_TAIL_COLS):
        if not bool(dm[col]):
            continue
        obs_v = float(obs_vec[col])
        if not np.isfinite(obs_v):
            continue
        curve = pa_np[0, :, col].copy()
        if not np.isfinite(curve).all():
            continue
        orig = curve.copy()

        # 3A-1: near-step anchor re-centering
        bias = float(np.clip(curve[0] - obs_v, -max_b[j], max_b[j]))
        if abs(bias) > 1e-12:
            curve = curve - bias
            info["recentered"].append((dim_names[j], round(bias, 6)))

        lo, hi = bounds[j]
        # 3A-2: stationary anti-drift deadband (only hold if obs is already inside workspace envelope)
        if (
            lo <= obs_v <= hi
            and abs(float(curve[exec_idx]) - obs_v) < dead_exec[j]
            and abs(float(curve[-1]) - obs_v) < dead_full[j]
        ):
            curve[:] = obs_v
            info["deadbanded"].append(dim_names[j])
        else:
            # 3C: workspace envelope clamp (smooth inward return if starting out-of-envelope)
            clamped = _apply_envelope_with_slew(curve, obs_v, lo, hi, slew[j])
            if not np.allclose(clamped, curve, atol=1e-12, rtol=0.0):
                info["clamped"].append(dim_names[j])
            curve = clamped

        if not np.allclose(curve, orig, atol=1e-12, rtol=0.0):
            pa_np[0, :, col] = curve
            changed_any = True

    if changed_any:
        info["applied"] = True
        T = pa_np.shape[1]
        if is_t:
            src_t = torch.from_numpy(pa_np[0, :, 23:26]).to(
                device=predict_action.device, dtype=predict_action.dtype
            )
            if predict_action.ndim == 3:
                predict_action[:, :, 23:26] = src_t.unsqueeze(0)
            else:
                predict_action[:, 23:26] = src_t
        else:
            if predict_action.ndim == 3:
                predict_action[0, :, 23:26] = pa_np[0, :, 23:26]
            else:
                predict_action[:, 23:26] = pa_np[0, :, 23:26]
        if (
            isinstance(follow_abs, np.ndarray)
            and follow_abs.ndim == 2
            and follow_abs.shape[1] >= 26
        ):
            if follow_abs.shape[0] == T + 1:
                follow_abs[1:, 23:26] = pa_np[0, :, 23:26]
            elif follow_abs.shape[0] == T:
                follow_abs[:, 23:26] = pa_np[0, :, 23:26]
    return info


def apply_base_onset_shift_guard(
    predict_action: Any,
    obs_state_26: np.ndarray,
    dof_mask_26: Optional[np.ndarray],
    *,
    dataset_key: Any,
    follow_abs: Optional[np.ndarray] = None,
    public_request: Any = None,
) -> bool:
    """Guard 4: shift delayed base-approach velocity onset forward when robot is stationary pre-grasp."""
    if not _env_enabled("SERVE_BASE_ONSET_GUARD", True) or guards_bypassed(
        public_request
    ):
        return False
    if str(dataset_key or "").split("/", 1)[0] != "ex_normal":
        return False
    if dof_mask_26 is None:
        return False
    dm = np.asarray(dof_mask_26, dtype=bool).reshape(-1)
    if dm.shape[0] < 23 or not bool(dm[20]):
        return False

    obs_vec = np.asarray(obs_state_26, dtype=np.float64).reshape(-1)
    if obs_vec.shape[0] < 23 or not np.isfinite(obs_vec[20]):
        return False

    max_obs_vx = float(os.environ.get("SERVE_BASE_ONSET_OBS_VX_MAX", "0.03"))
    if abs(float(obs_vec[20])) >= max_obs_vx:
        return False

    is_t = torch.is_tensor(predict_action)
    if is_t:
        pa_np = predict_action.detach().cpu().numpy().astype(np.float64, copy=True)
    else:
        pa_np = np.asarray(predict_action, dtype=np.float64).copy()
    if pa_np.ndim == 2:
        pa_np = pa_np[None, :, :]
    if pa_np.ndim != 3 or pa_np.shape[2] < 23 or pa_np.shape[1] < 24:
        return False

    pred = pa_np[0]
    max_arm_disp = 0.0
    max_arm_thresh = float(os.environ.get("SERVE_BASE_ONSET_ARM_DISP_MAX_M", "0.025"))
    for arm_start in (0, 10):
        if (
            bool(dm[arm_start])
            and np.isfinite(obs_vec[arm_start : arm_start + 3]).all()
        ):
            arm_pts = pred[:6, arm_start : arm_start + 3]
            if np.isfinite(arm_pts).all():
                disp = float(
                    np.linalg.norm(
                        arm_pts - obs_vec[arm_start : arm_start + 3][None, :], axis=-1
                    ).max()
                )
                max_arm_disp = max(max_arm_disp, disp)
    if max_arm_disp >= max_arm_thresh:
        return False

    vx = pred[:, 20]
    if not np.isfinite(vx).all():
        return False
    early_vx = float(np.mean(np.abs(vx[0:6])))
    mid_vx = float(np.mean(np.abs(vx[12:24])))
    early_thresh = float(os.environ.get("SERVE_BASE_ONSET_EARLY_VX_MAX", "0.02"))
    mid_thresh = float(os.environ.get("SERVE_BASE_ONSET_MID_VX_MIN", "0.08"))
    if not (early_vx < early_thresh and mid_vx > mid_thresh):
        return False

    shift = int(os.environ.get("SERVE_BASE_ONSET_SHIFT_STEPS", "6"))
    if shift <= 0 or shift >= pred.shape[0]:
        return False

    shifted_vx = np.empty_like(vx)
    shifted_vx[:-shift] = vx[shift:]
    shifted_vx[-shift:] = vx[-1]
    pa_np[0, :, 20] = shifted_vx

    if bool(dm[22]) and np.isfinite(pred[:, 22]).all():
        wz = pred[:, 22]
        shifted_wz = np.empty_like(wz)
        shifted_wz[:-shift] = wz[shift:]
        shifted_wz[-shift:] = wz[-1]
        pa_np[0, :, 22] = shifted_wz

    T = pa_np.shape[1]
    if is_t:
        for col in (20, 22):
            src_t = torch.from_numpy(pa_np[0, :, col]).to(
                device=predict_action.device, dtype=predict_action.dtype
            )
            if predict_action.ndim == 3:
                predict_action[:, :, col] = src_t.unsqueeze(0)
            else:
                predict_action[:, col] = src_t
    else:
        for col in (20, 22):
            if predict_action.ndim == 3:
                predict_action[0, :, col] = pa_np[0, :, col]
            else:
                predict_action[:, col] = pa_np[0, :, col]

    if (
        isinstance(follow_abs, np.ndarray)
        and follow_abs.ndim == 2
        and follow_abs.shape[1] >= 23
    ):
        if follow_abs.shape[0] == T + 1:
            follow_abs[1:, 20] = pa_np[0, :, 20]
            follow_abs[1:, 22] = pa_np[0, :, 22]
        elif follow_abs.shape[0] == T:
            follow_abs[:, 20] = pa_np[0, :, 20]
            follow_abs[:, 22] = pa_np[0, :, 22]

    logger.info(
        "[BASE_ONSET_GUARD] shifted vx/wz forward by %d steps (obs_vx=%.3f, arm_disp=%.3fm, early_vx=%.3f->%.3f, mid_vx=%.3f)",
        shift,
        float(obs_vec[20]),
        max_arm_disp,
        early_vx,
        float(np.mean(np.abs(pa_np[0, 0:6, 20]))),
        mid_vx,
    )
    return True
