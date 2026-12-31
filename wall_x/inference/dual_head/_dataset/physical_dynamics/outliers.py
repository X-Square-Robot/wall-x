"""Data-side outlier rules and construction guard for Physical Dynamics payloads.

Supports all B7 outlier rules (A/B/C/D/E/F/H/I + mirrored action masks) plus opt-in TR-059
repairs:
* ``master_follow_pos_median_m`` (Item A7: teleop-only ``~model_mask`` median master-follow
  position offset threshold in metres, e.g. ``0.12``);
* ``teleop_only_d_offset`` (default ``True``: exclude model-inference spans from D_offset);
* ``bimanual_sync_d_offset`` (default ``False``: when ``True`` on bimanual genuine-master
  episodes, a D_offset trigger on either arm blanks both arms' master pose);
* ``follow_frozen`` (default ``None``; ``True`` or dict overriding ``FOLLOW_FROZEN_DEFAULTS``:
  detects frozen follow arm pose while master moves/turns outside model segments and blanks
  ``fpk`` / ``frk`` under ``H_frozen``).
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from wall_x.inference.dual_head._dataset.common.lru_memo import WorkerLRUMemo

logger = logging.getLogger(__name__)

TAIL_FIELD_SLICES = {
    "velocity": slice(0, 3),
    "height": slice(3, 4),
    "head": slice(4, 6),
}

OUTLIER_DEFAULTS: Dict[str, Any] = {
    "grip_range_margin": None,
    "grip_abs_max": None,
    "pos_jump": None,
    "rot_jump_deg": None,
    "excursion_max_len": 5,
    "steps": "arm",
    "jump_roles": ("follow", "master"),
    "master_frozen": None,
    "follow_frozen": None,
    "master_follow_rot_median_deg": None,
    "master_follow_pos_median_m": None,
    "teleop_only_d_offset": True,
    "bimanual_sync_d_offset": False,
    "height_limits": None,
    "height_jump": None,
    "vel_fault": None,
    "mirror_action_masks": False,
    "master_label_fix": "auto",
}
FROZEN_DEFAULTS = {"min_frames": 10, "follow_move": 0.02, "follow_turn_deg": 5.0}
FOLLOW_FROZEN_DEFAULTS = {
    "min_frames": 15,
    "master_move": 0.03,
    "master_turn_deg": 8.0,
    "follow_eps": 1e-6,
}
VEL_FAULT_DEFAULTS = {"limits": (1.0, 1.0, 2.0), "dilate": 15}
GUARD_DEFAULTS: Dict[str, Any] = {
    "z_max": 8.0,
    "z_net": 20.0,
    "log_every": 5000,
    "events_path": None,
}
RULE_NAMES = (
    "A_grip",
    "F_pos",
    "CI_rot",
    "step",
    "H_frozen",
    "D_offset",
    "B_height",
    "E_vel",
    "mirror",
)

_MODEL_SEGMENTS_MEMO: WorkerLRUMemo[str, Tuple[Tuple[int, int], ...]] = WorkerLRUMemo(
    max_items=4096, max_bytes=16 * 1024 * 1024, max_item_bytes=1024 * 1024
)


def outlier_config(cfg: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Resolved ``outliers`` block, or None when absent / disabled (default)."""
    if not cfg or not cfg.get("enabled", False):
        return None
    unknown = set(cfg) - set(OUTLIER_DEFAULTS) - {"enabled"}
    if unknown:
        raise ValueError(f"outliers: unknown keys {sorted(unknown)}")
    out = dict(OUTLIER_DEFAULTS)
    out.update({k: v for k, v in cfg.items() if k != "enabled"})
    if out["steps"] not in ("arm", "ignore"):
        raise ValueError(
            f"outliers.steps must be 'arm' or 'ignore', got {out['steps']!r}"
        )
    roles = tuple(out["jump_roles"] or ())
    if set(roles) - {"follow", "master"}:
        raise ValueError(
            f"outliers.jump_roles: unknown roles {sorted(set(roles) - {'follow', 'master'})}"
        )
    out["jump_roles"] = roles
    if out["master_frozen"]:
        mf = (
            dict(out["master_frozen"])
            if isinstance(out["master_frozen"], Mapping)
            else {}
        )
        bad = set(mf) - set(FROZEN_DEFAULTS)
        if bad:
            raise ValueError(f"outliers.master_frozen: unknown keys {sorted(bad)}")
        out["master_frozen"] = {**FROZEN_DEFAULTS, **mf}
    if out["follow_frozen"]:
        ff = (
            dict(out["follow_frozen"])
            if isinstance(out["follow_frozen"], Mapping)
            else {}
        )
        bad = set(ff) - set(FOLLOW_FROZEN_DEFAULTS)
        if bad:
            raise ValueError(f"outliers.follow_frozen: unknown keys {sorted(bad)}")
        out["follow_frozen"] = {**FOLLOW_FROZEN_DEFAULTS, **ff}
    out["teleop_only_d_offset"] = bool(out["teleop_only_d_offset"])
    out["bimanual_sync_d_offset"] = bool(out["bimanual_sync_d_offset"])
    if out["vel_fault"]:
        vf = dict(out["vel_fault"]) if isinstance(out["vel_fault"], Mapping) else {}
        bad = set(vf) - set(VEL_FAULT_DEFAULTS)
        if bad:
            raise ValueError(f"outliers.vel_fault: unknown keys {sorted(bad)}")
        out["vel_fault"] = {**VEL_FAULT_DEFAULTS, **vf}
        out["vel_fault"]["limits"] = tuple(float(x) for x in out["vel_fault"]["limits"])
    if out["height_limits"] is not None:
        lo, hi = (float(x) for x in out["height_limits"])
        out["height_limits"] = (lo, hi)
    fix = out["master_label_fix"]
    if fix == "auto":
        fix = bool(master_side_rules(out))
    out["master_label_fix"] = bool(fix)
    return out


def master_side_rules(cfg: Mapping[str, Any]) -> List[str]:
    """Enabled rules that can blank one arm's master (and so need per-arm M rows)."""
    on = []
    if cfg.get("grip_range_margin") is not None or cfg.get("grip_abs_max") is not None:
        on.append("A_grip")
    if "master" in tuple(cfg.get("jump_roles") or ()) and (
        cfg.get("pos_jump") or cfg.get("rot_jump_deg")
    ):
        on.append("jumps")
    if cfg.get("master_frozen"):
        on.append("H_frozen")
    if (
        cfg.get("master_follow_rot_median_deg") is not None
        or cfg.get("master_follow_pos_median_m") is not None
    ):
        on.append("D_offset")
    return on


def guard_config(cfg: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Resolved ``guard`` block, or None when absent / disabled (default)."""
    if not cfg or not cfg.get("enabled", False):
        return None
    unknown = set(cfg) - set(GUARD_DEFAULTS) - {"enabled"}
    if unknown:
        raise ValueError(f"guard: unknown keys {sorted(unknown)}")
    out = dict(GUARD_DEFAULTS)
    out.update({k: v for k, v in cfg.items() if k != "enabled"})
    for k in ("z_max", "z_net"):
        out[k] = None if out[k] is None else float(out[k])
    out["log_every"] = int(out["log_every"] or 0)
    return out


def _as_float(a) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return a[:, None] if a.ndim == 1 else a


def rot_angle_pairs(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Geodesic angle (rad) between rotation matrices A [n, 3, 3] and B [n, 3, 3] (or B [3, 3])."""
    tr = np.einsum("nij,nij->n", A, np.broadcast_to(B, A.shape))
    return np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))


def _dist_pos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - np.broadcast_to(b, a.shape), axis=-1)


def excursions(
    x: np.ndarray, dist, thr: float, max_len: int
) -> Tuple[np.ndarray, np.ndarray]:
    """(bad [T], steps [k]) of a stream x [T, ...] with NaN rows (missing frames are skipped)."""
    T = len(x)
    bad = np.zeros(T, dtype=bool)
    flat = x.reshape(T, -1)
    idx = np.flatnonzero(np.isfinite(flat).all(-1))
    if len(idx) < 2:
        return bad, np.zeros(0, dtype=np.int64)
    xs = x[idx]
    d = dist(xs[1:], xs[:-1])
    edges = np.flatnonzero(d > thr) + 1
    steps: List[int] = []
    k = 0
    n = len(xs)
    while k < len(edges):
        j1 = int(edges[k])
        hi = min(j1 + int(max_len), n - 1)
        back = None
        if hi > j1:
            ret = dist(xs[j1 + 1 : hi + 1], xs[j1 - 1]) <= thr
            if ret.any():
                back = j1 + 1 + int(np.argmax(ret))
        if back is None:
            steps.append(int(idx[j1]))
            k += 1
            continue
        bad[idx[j1:back]] = True
        while k < len(edges) and edges[k] <= back:
            k += 1
    return bad, np.asarray(steps, dtype=np.int64)


def _dilate(mask: np.ndarray, half: int) -> np.ndarray:
    if half <= 0 or not mask.any():
        return mask
    return (
        np.convolve(
            mask.astype(np.int64), np.ones(2 * half + 1, dtype=np.int64), mode="same"
        )
        > 0
    )


def _runs(mask: np.ndarray):
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    d = np.diff(m.astype(np.int8))
    st = np.flatnonzero(d == 1)
    return st, np.flatnonzero(d == -1) - st


def gripper_limits(
    propri: Optional[Mapping[str, Any]],
    embodiment: str,
    keys: Sequence[str],
    margin: Optional[float],
    abs_max: Optional[float],
    lo_key: str = "q001",
) -> Dict[str, Tuple[float, float]]:
    """{gripper model key: (lo, hi)} accepted range for one embodiment."""
    emb = (propri or {}).get(embodiment) or {}
    out: Dict[str, Tuple[float, float]] = {}
    for key in keys:
        found = []
        if margin is not None:
            for name in (key, key.replace("master_", "follow_")):
                tables = [emb] + [v for v in emb.values() if isinstance(v, Mapping)]
                for tab in tables:
                    ent = tab.get(name) if isinstance(tab, Mapping) else None
                    if not isinstance(ent, Mapping) or lo_key not in ent:
                        continue
                    lo = float(np.asarray(ent[lo_key], dtype=np.float64).reshape(-1)[0])
                    if "q999" in ent:
                        hi = float(
                            np.asarray(ent["q999"], dtype=np.float64).reshape(-1)[0]
                        )
                    elif "delta_001" in ent:
                        hi = lo + float(
                            np.asarray(ent["delta_001"], dtype=np.float64).reshape(-1)[
                                0
                            ]
                        )
                    else:
                        continue
                    if np.isfinite(lo) and np.isfinite(hi):
                        found.append((lo, hi))
                if found:
                    break
        if found:
            lo = min(f[0] for f in found)
            hi = max(f[1] for f in found)
            span = max(hi - lo, 1e-6)
            out[key] = (lo - float(margin) * span, hi + float(margin) * span)
        elif abs_max is not None:
            out[key] = (-float(abs_max), float(abs_max))
    return out


class EpisodeRules:
    """Masks of the enabled rules for one episode on its raw frame axis (built once, sliced per sample)."""

    __slots__ = ("masks", "steps", "tail_bad", "frames", "arm_off")

    def __init__(self):
        self.masks: Dict[str, Dict[str, np.ndarray]] = {}
        self.steps: Dict[Tuple[str, str], np.ndarray] = {}
        self.tail_bad: Dict[str, np.ndarray] = {}
        self.frames: Counter = Counter()
        self.arm_off: Dict[str, bool] = {}

    def blank(self, key: str, mask: np.ndarray, rule: str, length: int) -> None:
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            return
        per = self.masks.setdefault(rule, {})
        cur = per.get(key)
        if cur is None:
            cur = np.zeros(length, dtype=bool)
        n = min(len(cur), len(mask))
        self.frames[rule] += int((mask[:n] & ~cur[:n]).sum())
        cur[:n] |= mask[:n]
        per[key] = cur

    @property
    def empty(self) -> bool:
        return not (self.masks or self.steps or self.tail_bad)


def _rotmats(a) -> np.ndarray:
    from wall_x.inference.dual_head._dataset.physical_dynamics.pipeline import (
        rotation_matrices,
    )

    return rotation_matrices(_as_float(a))


def build_episode_rules(
    cfg: Mapping[str, Any],
    action_data: Mapping[str, np.ndarray],
    pmap,
    omap,
    *,
    genuine: Mapping[str, bool],
    model_mask: Optional[np.ndarray],
    grip_limits: Mapping[str, Tuple[float, float]],
    tail_keys: Optional[Mapping[str, str]],
) -> EpisodeRules:
    """Run the enabled rules of ``cfg`` (outlier_config) on the whole episode."""
    er = EpisodeRules()
    roles = {"follow": omap, "master": pmap}
    lengths = {
        k: len(np.asarray(v)) for k, v in action_data.items() if hasattr(v, "__len__")
    }

    # A: gripper readings outside the embodiment's range
    for key, (lo, hi) in grip_limits.items():
        if key not in action_data:
            continue
        g = _as_float(action_data[key])[:, 0]
        with np.errstate(invalid="ignore"):
            er.blank(key, np.isfinite(g) & ((g < lo) | (g > hi)), "A_grip", len(g))

    # F / C / I: position and rotation excursions and steps (follow and / or master)
    pj, rj = cfg.get("pos_jump"), cfg.get("rot_jump_deg")
    rot_cache: Dict[str, np.ndarray] = {}

    def rots(key):
        if key not in rot_cache:
            rot_cache[key] = _rotmats(action_data[key])
        return rot_cache[key]

    if pj or rj:
        L = int(cfg["excursion_max_len"])
        for side in ("left", "right"):
            for role in cfg["jump_roles"]:
                pk, rk, _ = roles[role][side]
                if pk not in action_data or rk not in action_data:
                    continue
                bad_p = np.zeros(lengths[pk], dtype=bool)
                bad_r = np.zeros(lengths[rk], dtype=bool)
                st = []
                if pj:
                    bad_p, s = excursions(
                        _as_float(action_data[pk]), _dist_pos, float(pj), L
                    )
                    st.append(s)
                if rj:
                    bad_r, s = excursions(
                        rots(rk), rot_angle_pairs, np.radians(float(rj)), L
                    )
                    st.append(s)
                n = min(len(bad_p), len(bad_r))
                er.blank(pk, bad_p[:n], "F_pos", lengths[pk])
                er.blank(rk, bad_p[:n], "F_pos", lengths[rk])
                er.blank(pk, bad_r[:n], "CI_rot", lengths[pk])
                er.blank(rk, bad_r[:n], "CI_rot", lengths[rk])
                steps = (
                    np.unique(np.concatenate(st)) if st else np.zeros(0, dtype=np.int64)
                )
                if len(steps) and cfg["steps"] == "arm":
                    er.steps[(side, role)] = steps
                    er.frames["step"] += int(len(steps))

    # H: master pose bit-constant while the follow moves
    mf = cfg.get("master_frozen")
    if mf:
        for side in ("left", "right"):
            pk, rk, _ = pmap[side]
            fpk, frk, _ = omap[side]
            if not genuine.get(side) or not all(
                k in action_data for k in (pk, rk, fpk, frk)
            ):
                continue
            P = _as_float(action_data[pk])
            Q = _as_float(action_data[rk])
            n = min(len(P), len(Q), lengths[fpk], lengths[frk])
            if n < 2:
                continue
            same = (np.abs(np.diff(P[:n], axis=0)) == 0).all(-1) & (
                np.abs(np.diff(Q[:n], axis=0)) == 0
            ).all(-1)
            st, ln = _runs(same)
            keep = ln + 1 >= int(mf["min_frames"])
            if not keep.any():
                continue
            FP = _as_float(action_data[fpk])[:n]
            FR = rots(frk)[:n]
            frozen = np.zeros(n, dtype=bool)
            for s, length in zip(st[keep], ln[keep]):
                a, b = int(s), int(s + length + 1)
                seg = FP[a:b]
                fin = np.isfinite(seg).all(-1)
                move = (
                    float(np.nansum(np.linalg.norm(np.diff(seg[fin], axis=0), axis=-1)))
                    if fin.sum() > 1
                    else 0.0
                )
                ra, rb = FR[a], FR[b - 1]
                turn = (
                    float(np.degrees(rot_angle_pairs(ra[None], rb)[0]))
                    if np.isfinite(ra).all() and np.isfinite(rb).all()
                    else 0.0
                )
                if move >= float(mf["follow_move"]) or turn >= float(
                    mf["follow_turn_deg"]
                ):
                    frozen[a:b] = True
            if model_mask is not None:
                m = np.asarray(model_mask, dtype=bool)[:n]
                frozen[: len(m)] &= ~m
            er.blank(pk, frozen, "H_frozen", lengths[pk])
            er.blank(rk, frozen, "H_frozen", lengths[rk])

    # H_follow: follow pose frozen while master moves/turns (opt-in)
    ff = cfg.get("follow_frozen")
    if ff:
        ff_min = int(ff["min_frames"])
        ff_eps = float(ff["follow_eps"])
        ff_move = float(ff["master_move"])
        ff_turn = float(ff["master_turn_deg"])
        for side in ("left", "right"):
            pk, rk, _ = pmap[side]
            fpk, frk, _ = omap[side]
            if not genuine.get(side) or not all(
                k in action_data for k in (pk, rk, fpk, frk)
            ):
                continue
            FP = _as_float(action_data[fpk])
            FQ = _as_float(action_data[frk])
            n = min(len(FP), len(FQ), lengths[pk], lengths[rk])
            if n < max(2, ff_min):
                continue
            same = (np.abs(np.diff(FP[:n], axis=0)) <= ff_eps).all(-1) & (
                np.abs(np.diff(FQ[:n], axis=0)) <= ff_eps
            ).all(-1)
            st, ln = _runs(same)
            keep = ln + 1 >= ff_min
            if not keep.any():
                continue
            MP = _as_float(action_data[pk])[:n]
            MR = rots(rk)[:n]
            frozen = np.zeros(n, dtype=bool)
            for s, length in zip(st[keep], ln[keep]):
                a, b = int(s), int(s + length + 1)
                seg = MP[a:b]
                fin = np.isfinite(seg).all(-1)
                move = (
                    float(np.nansum(np.linalg.norm(np.diff(seg[fin], axis=0), axis=-1)))
                    if fin.sum() > 1
                    else 0.0
                )
                ra, rb = MR[a], MR[b - 1]
                turn = (
                    float(np.degrees(rot_angle_pairs(ra[None], rb)[0]))
                    if np.isfinite(ra).all() and np.isfinite(rb).all()
                    else 0.0
                )
                if move >= ff_move or turn >= ff_turn:
                    frozen[a:b] = True
            if model_mask is not None:
                m = np.asarray(model_mask, dtype=bool)[:n]
                frozen[: len(m)] &= ~m
            if frozen.any():
                er.blank(fpk, frozen, "H_frozen", lengths[fpk])
                er.blank(frk, frozen, "H_frozen", lengths[frk])

    # D: systematic master-follow wrist rotation / position offset over the episode
    teleop_only_d = bool(cfg.get("teleop_only_d_offset", True))
    dthr = cfg.get("master_follow_rot_median_deg")
    if dthr is not None:
        for side in ("left", "right"):
            pk, rk, _ = pmap[side]
            frk = omap[side][1]
            if not genuine.get(side) or rk not in action_data or frk not in action_data:
                continue
            RM, RS = rots(rk), rots(frk)
            n = min(len(RM), len(RS))
            ok = np.isfinite(RM[:n]).all((-1, -2)) & np.isfinite(RS[:n]).all((-1, -2))
            if teleop_only_d and model_mask is not None:
                mm = np.zeros(n, dtype=bool)
                m = np.asarray(model_mask, dtype=bool)[:n]
                mm[: len(m)] = m
                ok &= ~mm
            if ok.sum() < 10:
                continue
            med = float(np.degrees(np.median(rot_angle_pairs(RS[:n][ok], RM[:n][ok]))))
            if med > float(dthr):
                er.arm_off[side] = True
                if pk in lengths:
                    er.blank(
                        pk, np.ones(lengths[pk], dtype=bool), "D_offset", lengths[pk]
                    )
                er.blank(rk, np.ones(lengths[rk], dtype=bool), "D_offset", lengths[rk])

    pthr = cfg.get("master_follow_pos_median_m")
    if pthr is not None:
        for side in ("left", "right"):
            pk, rk, _ = pmap[side]
            fpk = omap[side][0]
            if not genuine.get(side) or pk not in action_data or fpk not in action_data:
                continue
            PM = _as_float(action_data[pk])
            PS = _as_float(action_data[fpk])
            n = min(len(PM), len(PS))
            if n < 10:
                continue
            ok = np.isfinite(PM[:n]).all(-1) & np.isfinite(PS[:n]).all(-1)
            if teleop_only_d and model_mask is not None:
                mm = np.zeros(n, dtype=bool)
                m = np.asarray(model_mask, dtype=bool)[:n]
                mm[: len(m)] = m
                ok &= ~mm
            if ok.sum() < 10:
                continue
            med_pos = float(np.median(_dist_pos(PS[:n][ok], PM[:n][ok])))
            if med_pos > float(pthr):
                er.arm_off[side] = True
                er.blank(pk, np.ones(lengths[pk], dtype=bool), "D_offset", lengths[pk])
                if rk in lengths:
                    er.blank(
                        rk, np.ones(lengths[rk], dtype=bool), "D_offset", lengths[rk]
                    )

    if cfg.get("bimanual_sync_d_offset", False):
        if bool(genuine.get("left")) and bool(genuine.get("right")):
            if er.arm_off.get("left") or er.arm_off.get("right"):
                for side in ("left", "right"):
                    er.arm_off[side] = True
                    pk, rk, _ = pmap[side]
                    if pk in lengths:
                        er.blank(
                            pk,
                            np.ones(lengths[pk], dtype=bool),
                            "D_offset",
                            lengths[pk],
                        )
                    if rk in lengths:
                        er.blank(
                            rk,
                            np.ones(lengths[rk], dtype=bool),
                            "D_offset",
                            lengths[rk],
                        )

    # tail: B (lift height) and E (chassis velocity faults, dilated)
    if tail_keys:
        T = max(lengths.values()) if lengths else 0
        hk, vk = tail_keys.get("height"), tail_keys.get("velocity")
        if hk in action_data and (
            cfg.get("height_limits") is not None or cfg.get("height_jump")
        ):
            h = _as_float(action_data[hk])[:, 0]
            bad = np.zeros(len(h), dtype=bool)
            if cfg.get("height_limits") is not None:
                lo, hi = cfg["height_limits"]
                with np.errstate(invalid="ignore"):
                    bad |= np.isfinite(h) & ((h < lo) | (h > hi))
            if cfg.get("height_jump"):
                exc, _ = excursions(
                    h[:, None],
                    _dist_pos,
                    float(cfg["height_jump"]),
                    int(cfg["excursion_max_len"]),
                )
                bad |= exc
            if bad.any():
                tb = np.zeros((T, 6), dtype=bool)
                tb[: min(T, len(bad)), 3] = bad[:T]
                er.tail_bad["B_height"] = tb
                er.frames["B_height"] += int(bad.sum())
        vf = cfg.get("vel_fault")
        if vf and vk in action_data:
            v = _as_float(action_data[vk])
            if v.shape[1] == 3:
                with np.errstate(invalid="ignore"):
                    fault = (
                        np.abs(v) > np.asarray(vf["limits"], dtype=np.float64)
                    ).any(-1)
                bad = _dilate(fault, int(vf["dilate"]))
                if bad.any():
                    tb = np.zeros((T, 6), dtype=bool)
                    tb[: min(T, len(bad)), 0:3] = bad[:T, None]
                    er.tail_bad["E_vel"] = tb
                    er.frames["E_vel"] += int(bad.sum())
    return er


def apply_window(
    sub: Dict[str, np.ndarray],
    er: EpisodeRules,
    frames: np.ndarray,
    pmap,
    omap,
    touched: Counter,
) -> Dict[str, np.ndarray]:
    """Blank the flagged frames of the per-sample window arrays ``sub`` (absolute frames ``frames``)."""
    frames = np.asarray(frames, dtype=np.int64)
    if not len(frames):
        return sub
    rows_of: Dict[str, np.ndarray] = {}
    for rule, per in er.masks.items():
        hit = False
        for key, mask in per.items():
            if key not in sub:
                continue
            rows = mask[np.minimum(frames, len(mask) - 1)]
            if rows.any():
                hit = True
                rows_of[key] = rows_of[key] | rows if key in rows_of else rows
        if hit:
            touched[rule] += 1
    roles = {"follow": omap, "master": pmap}
    lo, hi = int(frames.min()), int(frames.max())
    step_hit = False
    for (side, role), steps in er.steps.items():
        if ((steps > lo) & (steps <= hi)).any():
            pk, rk, _ = roles[role][side]
            for key in (pk, rk):
                if key in sub:
                    rows_of[key] = np.ones(len(frames), dtype=bool)
                    step_hit = True
    if step_hit:
        touched["step"] += 1
    if not rows_of:
        return sub
    out = dict(sub)
    for key, rows in rows_of.items():
        a = np.array(out[key], dtype=np.float64)
        a[rows] = np.nan
        out[key] = a
    return out


def mirror_masks(
    action_masks: Optional[Mapping[str, Any]], tail_keys: Mapping[str, str]
):
    """{episode_type: ([T]-independent dim mask [6] bool, {tail dim: |v| threshold})}."""
    out: Dict[str, Tuple[np.ndarray, Dict[int, float]]] = {}
    if not action_masks:
        return out
    field_of = {v: k for k, v in (tail_keys or {}).items()}
    for etype, spec in (action_masks.get("mask_action_dims") or {}).items():
        dims, thr = out.setdefault(str(etype), (np.zeros(6, dtype=bool), {}))
        for key, idx in (spec or {}).items():
            f = field_of.get(key)
            if f is None:
                continue
            sl = TAIL_FIELD_SLICES[f]
            for d in idx:
                if 0 <= int(d) < sl.stop - sl.start:
                    dims[sl.start + int(d)] = True
    for etype, spec in (action_masks.get("nan_abs_ge") or {}).items():
        dims, thr = out.setdefault(str(etype), (np.zeros(6, dtype=bool), {}))
        for key, t in (spec or {}).items():
            f = field_of.get(key)
            if f is None:
                continue
            sl = TAIL_FIELD_SLICES[f]
            for d in range(sl.start, sl.stop):
                thr[d] = min(float(t), thr.get(d, np.inf))
    return out


def apply_tail(
    tail: Tuple[np.ndarray, np.ndarray],
    er: Optional[EpisodeRules],
    frames: np.ndarray,
    mirror: Optional[Tuple[np.ndarray, Dict[int, float]]],
    touched: Counter,
):
    """Mask tail elements: episode-level B / E rules, then mirrored plain-head masks."""
    val, ok = tail
    new_ok = np.asarray(ok, dtype=bool).copy()
    if er is not None and er.tail_bad and len(frames):
        f = np.asarray(frames, dtype=np.int64)
        for rule, tb in er.tail_bad.items():
            m = tb[np.minimum(f, len(tb) - 1)]
            if (m & new_ok).any():
                touched[rule] += 1
                new_ok &= ~m
    if mirror is not None:
        dims, thr = mirror
        m = np.broadcast_to(dims, new_ok.shape).copy()
        for d, t in thr.items():
            with np.errstate(invalid="ignore"):
                m[:, d] |= np.abs(val[:, d]) >= t
        if (m & new_ok).any():
            touched["mirror"] += 1
            new_ok &= ~m
    if np.array_equal(new_ok, ok):
        return tail
    return np.where(new_ok, val, 0.0), new_ok


GUARD_GROUPS = (
    ("left", slice(0, 10)),
    ("right", slice(10, 20)),
    ("tail", slice(20, 26)),
)
G_GROUPS = (("left", slice(0, 10)), ("right", slice(10, 20)))


def guard_payload(
    out: Dict[str, Any],
    normalizer,
    offsets: np.ndarray,
    L_max: int,
    z_max: Optional[float],
    z_net: Optional[float],
    r_repr: str = "residual",
) -> List[Tuple[str, str, float]]:
    """Construction guard on a normalised payload (in place)."""
    rv = np.asarray(out["row_valid"], dtype=bool)
    s_ok0 = np.asarray(out["s_dim_ok"], dtype=bool)
    r_ok0 = np.asarray(out["r_dim_ok"], dtype=bool)
    zS = np.where(
        rv[:, None] & s_ok0, np.abs(np.asarray(out["S_n"], dtype=np.float64)), 0.0
    )
    zR = np.where(
        rv[:, None] & r_ok0, np.abs(np.asarray(out["R_n"], dtype=np.float64)), 0.0
    )
    G_mask = np.asarray(out["G_mask"], dtype=bool)
    zG = np.where(G_mask, np.abs(np.asarray(out["G_n"], dtype=np.float64)), 0.0)
    events: List[Tuple[str, str, float]] = []
    s_ok, r_ok, g_ok = s_ok0.copy(), r_ok0.copy(), G_mask.copy()
    if z_max is not None:
        for g, sl in GUARD_GROUPS:
            m = float(zS[:, sl].max())
            if m > z_max:
                s_ok[:, sl] = False
                if g != "tail":
                    r_ok[:, sl] = False
                events.append(("S", g, m))
            m = float(zR[:, sl].max())
            if m > z_max:
                r_ok[:, sl] = False
                events.append(("R", g, m))
        for g, sl in G_GROUPS:
            m = float(zG[sl].max())
            if m > z_max:
                g_ok[sl] = False
                events.append(("G", g, m))
    if z_net is not None:
        for name, z, ok in (("S", zS, s_ok), ("R", zR, r_ok)):
            net = ok & (z > z_net)
            if net.any():
                ok &= ~net
                events.append((name, "net", float(z[net].max())))
        net = g_ok & (zG > z_net)
        if net.any():
            g_ok &= ~net
            events.append(("G", "net", float(zG[net].max())))
    if not events:
        return events
    row_valid = rv & s_ok[:, :20].any(-1)
    r_ok &= row_valid[:, None]
    if r_repr == "master_only":
        r_row = np.asarray(out["r_ok"], dtype=bool) & row_valid
    else:
        s_pose = np.stack([s_ok[:, 0:9].all(-1), s_ok[:, 10:19].all(-1)], 1)
        r_pose = np.stack([r_ok[:, 0:9].all(-1), r_ok[:, 10:19].all(-1)], 1)
        r_row = (
            np.asarray(out["r_ok"], dtype=bool)
            & row_valid
            & (r_pose | ~s_pose).all(1)
            & r_pose.any(1)
        )
    S = np.where(s_ok, np.asarray(out["S"], dtype=np.float64), 0.0)
    R = np.where(r_ok, np.asarray(out["R"], dtype=np.float64), 0.0)
    out["S"], out["R"], out["s_dim_ok"], out["r_dim_ok"] = S, R, s_ok, r_ok
    out["row_valid"], out["r_ok"] = row_valid, r_row
    out["n_hist"] = min(
        int(out["n_hist"]), int(row_valid[:L_max][::-1].cumprod().sum())
    )
    out["n_fut"] = min(int(out["n_fut"]), int(row_valid[L_max + 1 :].cumprod().sum()))
    out["S_n"] = normalizer.normalize_S(S, offsets)
    out["R_n"] = (
        normalizer.normalize_R(R, offsets)
        if getattr(normalizer, "r_master", False)
        else normalizer.normalize_R(R)
    )
    out["G_mask"] = g_ok
    out["G_n"] = np.where(g_ok, np.asarray(out["G_n"], dtype=np.float64), 0.0)
    return events


class GuardMonitor:
    """Per-process counters of the rules and the guard, logged every ``log_every`` samples."""

    _logger_name: str = __name__

    def __init__(self, log_every: int = 5000, events_path: Optional[str] = None):
        self.log_every = int(log_every or 0)
        self.events_path = events_path
        self.n = 0
        self.n_since = 0
        self.guarded = 0
        self.groups: Counter = Counter()
        self.rules: Counter = Counter()
        self.worst: Optional[Tuple[float, str, str, str, int]] = None
        self._fh = None

    def rule_hits(self, names) -> None:
        for r in names:
            self.rules[r] += 1

    def sample(self, events, episode_path: str = "", frame: int = -1) -> None:
        self.n += 1
        self.n_since += 1
        if events:
            self.guarded += 1
            for field, group, z in events:
                self.groups[f"{field}:{group}"] += 1
                if self.worst is None or z > self.worst[0]:
                    self.worst = (float(z), field, group, str(episode_path), int(frame))
            if self.events_path:
                self._write(
                    {
                        "episode": str(episode_path),
                        "frame": int(frame),
                        "events": [[f, g, round(float(z), 3)] for f, g, z in events],
                    }
                )
        if self.log_every and self.n_since >= self.log_every:
            self.log()

    def _write(self, rec) -> None:
        try:
            if self._fh is None:
                p = f"{self.events_path}.rank{os.environ.get('RANK', 'x')}.pid{os.getpid()}.jsonl"
                os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
                self._fh = open(p, "a", buffering=1)
            self._fh.write(json.dumps(rec) + "\n")
        except OSError as exc:
            logging.getLogger(self._logger_name).warning(
                "[cb_guard] events_path write failed (%s); disabled", exc
            )
            self.events_path = None

    def log(self) -> None:
        worker = "main"
        try:
            import torch.utils.data as tud

            info = tud.get_worker_info()
            worker = "main" if info is None else str(info.id)
        except Exception:
            pass
        g = self.groups
        worst = (
            "-"
            if self.worst is None
            else f"{self.worst[0]:.1f} {self.worst[1]}:{self.worst[2]} {self.worst[3]} f{self.worst[4]}"
        )
        logging.getLogger(self._logger_name).warning(
            "[cb_guard] rank=%s worker=%s pid=%d samples=%d guarded=%d (%.3f%%) "
            "S[l/r/t]=%d/%d/%d R[l/r/t]=%d/%d/%d G[l/r]=%d/%d net[S/R/G]=%d/%d/%d rules=%s worst=%s",
            os.environ.get("RANK", "?"),
            worker,
            os.getpid(),
            self.n,
            self.guarded,
            100.0 * self.guarded / max(self.n, 1),
            g["S:left"],
            g["S:right"],
            g["S:tail"],
            g["R:left"],
            g["R:right"],
            g["R:tail"],
            g["G:left"],
            g["G:right"],
            g["S:net"],
            g["R:net"],
            g["G:net"],
            ",".join(f"{k}:{self.rules[k]}" for k in RULE_NAMES if self.rules[k])
            or "-",
            worst,
        )
        self.n_since = 0
        self.worst = None


def _read_model_segments(episode_dir: str) -> Tuple[Tuple[int, int], ...]:
    p = os.path.join(episode_dir, "diversity.json")
    try:
        with open(p, encoding="utf-8") as f:
            take_over = (json.load(f) or {}).get("take_over") or {}
    except (OSError, ValueError):
        return ()
    spans = []
    for span, info in take_over.items():
        try:
            a, b = (int(x) for x in str(span).split())
        except ValueError:
            continue
        if str((info or {}).get("mode_type", "")).lower() == "inference":
            spans.append((a, b))
    return tuple(sorted(spans))


def model_segments(episode_dir: str) -> Tuple[Tuple[int, int], ...]:
    """diversity.json take_over -> tuple of (start, end) model-inference spans (end exclusive)."""
    return _MODEL_SEGMENTS_MEMO.get_or_load(
        episode_dir, lambda: _read_model_segments(episode_dir)
    )


model_segments.cache_clear = _MODEL_SEGMENTS_MEMO.clear  # type: ignore[attr-defined]
