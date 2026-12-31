from __future__ import annotations

import logging
import os
from typing import Any, Dict

import numpy as np


def _is_ex_normal_norm_key(key):
    return str(key).split("/")[0] == "ex_normal"


def _is_public_api_prenormalized():
    return False


logger = logging.getLogger(__name__)


def _guard_ex_origin_singularity(
    serialized: Dict[str, Any],
    *,
    norm_key: Any,
    expected_action_horizon: int = 32,
    committed_d: int = 0,
) -> Dict[str, Any]:
    """Keep ex_normal (desktop master-slave & EX001) arm EE targets out of the
    near-origin / shoulder-axis singularity zone in `arm_neutral` coordinates."""
    if os.environ.get("SERVE_EX_ORIGIN_GUARD", "1").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    ):
        return serialized
    if not _is_ex_normal_norm_key(norm_key) or _is_public_api_prenormalized():
        return serialized
    if not isinstance(serialized, dict):
        return serialized
    x_base_offset = float(os.environ.get("SERVE_EX_BASE_X_OFFSET", "0.1185"))
    r_min = float(os.environ.get("SERVE_EX_ORIGIN_MIN_R_XY", "0.085"))
    x_min_low = float(os.environ.get("SERVE_EX_ORIGIN_X_MIN_LOW", "-0.020"))
    x_min_high = float(os.environ.get("SERVE_EX_ORIGIN_X_MIN_HIGH", "-0.050"))
    z_low = float(os.environ.get("SERVE_EX_ORIGIN_Z_LOW", "0.020"))
    z_high = float(os.environ.get("SERVE_EX_ORIGIN_Z_HIGH", "0.080"))
    z_span = max(z_high - z_low, 1e-06)
    for key in ("follow1_pos", "follow2_pos"):
        rows = serialized.get(key)
        if rows is None or len(rows) == 0:
            continue
        is_list = isinstance(rows, list)
        orig_dtype = rows.dtype if isinstance(rows, np.ndarray) else None
        arr = np.asarray(rows, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 3 or (not np.isfinite(arr[:, :3]).all()):
            continue
        n_rows = arr.shape[0]
        if n_rows == expected_action_horizon:
            start_idx = max(0, int(committed_d) - 1)
        else:
            start_idx = max(1, int(committed_d))
        if start_idx >= n_rows:
            continue
        out_arr = arr.copy()
        clamped_count = 0
        min_x_before = float("inf")
        min_x_after = float("inf")
        min_r_before = float("inf")
        min_r_after = float("inf")
        max_shift = 0.0
        for i in range(start_idx, n_rows):
            x = float(out_arr[i, 0])
            y = float(out_arr[i, 1])
            z = float(out_arr[i, 2])
            t = min(1.0, max(0.0, (z - z_low) / z_span))
            x_floor = (1.0 - t) * x_min_low + t * x_min_high
            (nx, ny) = (x, y)
            if nx < x_floor:
                nx = x_floor
            xb = nx + x_base_offset
            rb_orig = float(np.hypot(x + x_base_offset, y))
            rb = float(np.hypot(xb, ny))
            if r_min > 0.0 and rb < r_min:
                if rb > 1e-06 and xb >= -1e-06:
                    scale = r_min / rb
                    xb *= scale
                    ny *= scale
                else:
                    xb = max(r_min, x_floor + x_base_offset)
                    ny = 0.0
                nx = xb - x_base_offset
                if nx < x_floor:
                    nx = x_floor
            if nx != x or ny != y:
                shift = float(np.hypot(nx - x, ny - y))
                if shift > 1e-09:
                    clamped_count += 1
                    min_x_before = min(min_x_before, x)
                    min_x_after = min(min_x_after, nx)
                    min_r_before = min(min_r_before, rb_orig)
                    min_r_after = min(
                        min_r_after, float(np.hypot(nx + x_base_offset, ny))
                    )
                    max_shift = max(max_shift, shift)
                    out_arr[i, 0] = nx
                    out_arr[i, 1] = ny
        if clamped_count > 0:
            logger.warning(
                "[EX_ORIGIN_GUARD] norm_key=%s %s clamped %d/%d rows (min_x %.4f->%.4f, min_r_base %.4f->%.4f, max_shift=%.4fm)",
                norm_key,
                key,
                clamped_count,
                n_rows,
                min_x_before,
                min_x_after,
                min_r_before,
                min_r_after,
                max_shift,
            )
            if is_list:
                serialized[key] = out_arr.tolist()
            elif orig_dtype is not None:
                serialized[key] = out_arr.astype(orig_dtype)
            else:
                serialized[key] = out_arr
    return serialized


def _guard_generated_action_slew_rate(
    serialized: Dict[str, Any],
    *,
    expected_action_horizon: int = 32,
    committed_d: int = 0,
) -> Dict[str, Any]:
    """Bound per-step Cartesian position & SO(3) rotation slew rate on newly generated rows."""
    if os.environ.get("SERVE_ACTION_SLEW_GUARD", "1").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    ):
        return serialized
    if not isinstance(serialized, dict):
        return serialized
    max_pos = float(os.environ.get("SERVE_MAX_STEP_POS_M", "0.035"))
    max_rot = float(os.environ.get("SERVE_MAX_STEP_ROT_RAD", "0.085"))
    if max_pos <= 0.0 and max_rot <= 0.0:
        return serialized
    for key in ("follow1_pos", "follow2_pos"):
        rows = serialized.get(key)
        if rows is None or len(rows) < 2:
            continue
        is_list = isinstance(rows, list)
        arr = np.asarray(rows, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 6 or (not np.isfinite(arr[:, :6]).all()):
            continue
        n_rows = arr.shape[0]
        if n_rows == expected_action_horizon:
            start_idx = max(1, int(committed_d) - 1)
        else:
            start_idx = max(2, int(committed_d))
        if start_idx >= n_rows:
            continue
        sub = arr[start_idx - 1 :, :6]
        dp = np.diff(sub[:, :3], axis=0)
        pos_exceeds = max_pos > 0.0 and bool(
            np.any(np.einsum("ij,ij->i", dp, dp) > max_pos * max_pos)
        )
        drpy = np.remainder(np.diff(sub[:, 3:6], axis=0) + np.pi, 2.0 * np.pi) - np.pi
        rot_maybe_exceeds = max_rot > 0.0 and bool(
            np.any(np.sum(np.abs(drpy), axis=1) > max_rot)
        )
        if not pos_exceeds and (not rot_maybe_exceeds):
            continue
        from scipy.spatial.transform import Rotation

        out_arr = arr.copy()
        prev_pos = out_arr[start_idx - 1, :3].copy()
        prev_rot = Rotation.from_euler("xyz", out_arr[start_idx - 1, 3:6])
        target_rots = Rotation.from_euler("xyz", out_arr[start_idx:, 3:6])
        changed = False
        for offset, i in enumerate(range(start_idx, n_rows)):
            if max_pos > 0.0:
                step_p = out_arr[i, :3] - prev_pos
                dist = float(np.linalg.norm(step_p))
                if dist > max_pos and dist > 1e-09:
                    prev_pos = prev_pos + step_p * (max_pos / dist)
                    out_arr[i, :3] = prev_pos
                    changed = True
                else:
                    prev_pos = out_arr[i, :3].copy()
            if max_rot > 0.0:
                t_rot = target_rots[offset]
                r_diff = prev_rot.inv() * t_rot
                mag = float(r_diff.magnitude())
                if mag > max_rot and mag > 1e-09:
                    prev_rot = prev_rot * Rotation.from_rotvec(
                        r_diff.as_rotvec() * (max_rot / mag)
                    )
                    out_arr[i, 3:6] = prev_rot.as_euler("xyz")
                    changed = True
                else:
                    prev_rot = t_rot
        if changed:
            if is_list:
                serialized[key] = out_arr.tolist()
            elif isinstance(rows, np.ndarray) and rows.dtype == np.float32:
                serialized[key] = out_arr.astype(np.float32)
            else:
                serialized[key] = out_arr
    return serialized


def _unwrap_serialized_euler_trajectories(
    serialized: Dict[str, Any],
    anchor_state: Dict[str, Any] | None,
    *,
    committed_d=0,
    expected_action_horizon=32,
) -> Dict[str, Any]:
    """Unwrap 3-axis Euler RPY trajectories continuously from current state anchor without altering SO(3)."""
    if os.environ.get("SERVE_UNWRAP_ACTION_EULER", "1").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    ):
        return serialized
    if not isinstance(serialized, dict):
        return serialized

    def _wrap_near(cand: np.ndarray, ref: np.ndarray) -> np.ndarray:
        return ref + (np.remainder(cand - ref + np.pi, 2.0 * np.pi) - np.pi)

    for key in ("follow1_pos", "follow2_pos"):
        rows = serialized.get(key)
        if rows is None or len(rows) == 0:
            continue
        is_list = isinstance(rows, list)
        arr = np.asarray(rows, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 6 or (not np.isfinite(arr[:, 3:6]).all()):
            continue
        prev = None
        if isinstance(anchor_state, dict) and anchor_state.get(key) is not None:
            st_vec = np.asarray(anchor_state[key], dtype=np.float64).reshape(-1)
            if (
                st_vec.size >= 6
                and np.isfinite(st_vec[3:6]).all()
                and (np.max(np.abs(st_vec[:6])) > 1e-08)
            ):
                prev = st_vec[3:6].copy()
        if prev is None:
            prev = arr[0, 3:6].copy()
        out_arr = arr.copy()
        changed = False
        # The horizon-only form has already dropped the committed anchor.
        start = min(
            len(arr), max(0, committed_d - int(len(arr) == expected_action_horizon))
        )
        if start:
            prev = arr[start - 1, 3:6].copy()
        for i in range(start, out_arr.shape[0]):
            rpy = out_arr[i, 3:6]
            cand_a = _wrap_near(rpy, prev)
            best = cand_a
            if float(np.max(np.abs(cand_a - prev))) > 1.5:
                alt = np.array(
                    [rpy[0] + np.pi, np.pi - rpy[1], rpy[2] + np.pi], dtype=np.float64
                )
                cand_b = _wrap_near(alt, prev)
                if float(np.linalg.norm(cand_b - prev)) + 1e-06 < float(
                    np.linalg.norm(cand_a - prev)
                ):
                    best = cand_b
            if not np.array_equal(best, rpy):
                out_arr[i, 3:6] = best
                changed = True
            prev = best
        if changed:
            if is_list:
                serialized[key] = out_arr.tolist()
            elif isinstance(rows, np.ndarray) and rows.dtype == np.float32:
                serialized[key] = out_arr.astype(np.float32)
            else:
                serialized[key] = out_arr
    return serialized


def finalize(serialized, request, norm_key, horizon=32, *, committed=None):
    from ._reference.serving import v24_guards

    d = 0 if committed is None else len(committed)

    if d:
        for i, key in enumerate(("follow1_pos", "follow2_pos")):
            rows = serialized[key]
            skip = int(len(rows) == horizon)
            rows[: d - skip] = committed[skip:, 7 * i : 7 * i + 7].tolist()

    if not v24_guards.guards_bypassed():
        _guard_ex_origin_singularity(
            serialized,
            norm_key=norm_key,
            committed_d=d,
            expected_action_horizon=horizon,
        )
        _guard_generated_action_slew_rate(
            serialized, committed_d=d, expected_action_horizon=horizon
        )
        _unwrap_serialized_euler_trajectories(
            serialized,
            request.get("state"),
            committed_d=d,
            expected_action_horizon=horizon,
        )
        v24_guards.clamp_gripper_g_serialized(
            serialized,
            norm_key=norm_key,
            committed_d=d,
            expected_action_horizon=horizon,
        )
    f1, f2 = (
        np.asarray(serialized[k], dtype=np.float32)
        for k in ("follow1_pos", "follow2_pos")
    )
    if (
        f1.shape != f2.shape
        or f1.ndim != 2
        or f1.shape[1] != 7
        or not np.isfinite(f1).all()
        or not np.isfinite(f2).all()
    ):
        raise ValueError("Invalid serialized dual-arm action")
    # The rate limiter may take a second step toward a clipped target
    # when it processes the padding row. Hold the final guarded command.
    if len(f1) not in (horizon, horizon + 1):
        raise ValueError("Expected valid commands, one repeat and an optional anchor")
    for key, arm in (("follow1_pos", f1), ("follow2_pos", f2)):
        rows = serialized[key]
        rows[-1] = rows[-2].copy()
        arm[-1] = arm[-2]
    serialized["action_pred"] = np.concatenate([f1, f2], axis=-1)
    return serialized


def yam_pose(pose, *, to_dataset=True):
    """Translate grasp to dataset frame (metres, XYZ Euler), or invert it."""
    a = np.asarray(pose, dtype=np.float64).copy()
    roll, pitch, yaw = np.moveaxis(a[..., 3:6], -1, 0)
    direction = 1.0 if to_dataset else -1.0
    a[..., 0] += direction * (
        -0.135
        * (np.cos(yaw) * np.sin(pitch) * np.cos(roll) + np.sin(yaw) * np.sin(roll))
    )
    a[..., 1] += direction * (
        -0.135
        * (np.sin(yaw) * np.sin(pitch) * np.cos(roll) - np.cos(yaw) * np.sin(roll))
    )
    a[..., 2] += direction * (-0.0095 - 0.135 * (np.cos(pitch) * np.cos(roll)))
    return a
