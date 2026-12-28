"""Tail S channels of mobile embodiments: chassis velocity (vx, vy, wz), lift height, head (2).

Layout inside the 26-dim container: 20:23 velocity, 23 height, 24:26 head.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from wall_x.inference.dual_head._dataset.processors.action.tail_rules import (
    spike_frames,
)

TAIL_DIMS = 6
TAIL_FIELDS = (
    ("velocity", slice(0, 3)),
    ("height", slice(3, 4)),
    ("head", slice(4, 6)),
)
DEFAULT_TAIL_KEYS = {
    "velocity": "velocity_decomposed",
    "height": "height",
    "head": "head_actions",
}
DEFAULT_TAIL_CFG = {
    "vel_spike_jump": (0.15, 0.15, 0.6),
    "vel_spike_half_window": 4,
    "vel_spike_max_len": 3,
    "vel_hard_limits": (2.0, 2.0, 6.0),
    "head_sentinel_tol": 0.02,
    "head_jump": 0.3,
}


def tail_config(cfg: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Resolved ``tail`` block, or None when the tail is off (default)."""
    if not cfg or not cfg.get("enabled", False):
        return None
    out = dict(DEFAULT_TAIL_CFG)
    out.update({k: v for k, v in cfg.items() if k in DEFAULT_TAIL_CFG})
    out["keys"] = {**DEFAULT_TAIL_KEYS, **(cfg.get("keys") or {})}
    return out


def _as_2d(a, width):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.shape[1] != width:
        return None
    return a


def clean_tail(
    streams: Mapping[str, np.ndarray], T: int, cfg: Mapping[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """Absolute tail values [T, 6] and per-element validity [T, 6].

    streams: {"velocity" [T, 3], "height" [T] or [T, 1], "head" [T, 2]}; a missing field is
    invalid everywhere (e.g. desktop embodiments)."""
    val = np.zeros((T, TAIL_DIMS))
    ok = np.zeros((T, TAIL_DIMS), dtype=bool)
    v = streams.get("velocity")
    v = None if v is None else _as_2d(v, 3)
    if v is not None:
        v = v[:T]
        good = ~spike_frames(
            v,
            cfg["vel_spike_jump"],
            half=int(cfg["vel_spike_half_window"]),
            max_len=int(cfg["vel_spike_max_len"]),
            hard=cfg["vel_hard_limits"],
        )
        val[: len(v), 0:3] = np.where(good[:, None], v, 0.0)
        ok[: len(v), 0:3] = good[:, None]
    h = streams.get("height")
    h = None if h is None else _as_2d(h, 1)
    if h is not None:
        h = h[:T]
        good = np.isfinite(h[:, 0])
        val[: len(h), 3] = np.where(good, h[:, 0], 0.0)
        ok[: len(h), 3] = good
    hd = streams.get("head")
    hd = None if hd is None else _as_2d(hd, 2)
    if hd is not None:
        hd = hd[:T]
        good = np.isfinite(hd).all(-1)
        sentinel = (
            np.abs(np.abs(np.nan_to_num(hd)) - np.pi) < float(cfg["head_sentinel_tol"])
        ).any(-1)
        good &= ~sentinel
        if len(hd) >= 3:
            jump = float(cfg["head_jump"])
            d_prev = np.full(len(hd), 0.0)
            d_next = np.full(len(hd), 0.0)
            d = np.abs(np.diff(np.nan_to_num(hd), axis=0)).max(-1)
            d_prev[1:] = d
            d_next[:-1] = d
            good &= ~((d_prev > jump) & (d_next > jump))
        val[: len(hd), 4:6] = np.where(good[:, None], hd, 0.0)
        ok[: len(hd), 4:6] = good[:, None]
    return val, ok


def tail_statistics(
    tail_stats: Optional[Mapping[str, Any]],
    embodiment: str,
    keys: Mapping[str, str],
    lo_key: str,
    span_key: str,
    floor: Mapping[str, float],
):
    """(lo [6], span [6], has [6]) for one embodiment from a proprioception-style statistics dict
    ``{embodiment: {model_key: {lo_key: [...], span_key: [...]}}}``. A span below the floor is
    widened around its centre, so a constant channel (e.g. EX001 vy == 0) maps to 0, not -1.
    """
    lo = np.zeros(TAIL_DIMS)
    span = np.ones(TAIL_DIMS)
    has = np.zeros(TAIL_DIMS, dtype=bool)
    emb = (tail_stats or {}).get(embodiment) or {}
    for name, sl in TAIL_FIELDS:
        key = keys.get(name)
        if key not in emb:
            continue
        lower = np.asarray(emb[key][lo_key], dtype=np.float64).reshape(-1)
        s = np.asarray(emb[key][span_key], dtype=np.float64).reshape(-1)
        if lower.size != sl.stop - sl.start or s.size != lower.size:
            continue
        f = float(floor.get(name, 0.0))
        wide = np.maximum(s, f)
        lo[sl] = lower + 0.5 * (s - wide)
        span[sl] = wide
        has[sl] = True
    return lo, span, has
