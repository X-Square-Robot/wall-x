"""PhysicalDynamicsNormalizer (alias: ControlNormalizer): per-field normalization for Physical Dynamics.

    N(x)    = 2 (x - lo) / max(span, floor) - 1        (never clamped)
    N^-1(z) = (z + 1) / 2 * max(span, floor) + lo

Supports both ``pdm_*`` and legacy ``cerebellum_*`` JSON statistics table prefixes without
requiring recomputation of existing ``cb_stats.json`` / ``cb_master_stats.json`` files, as well
as Zero-Center PAVA monotone cross-offset smoothing (``zero_center_smooth``, ``smooth_passes``)
and ``MasterStatsNormalizer`` (``own`` | ``floor_max`` | ``union``).
"""

import json

import numpy as np

from wall_x.inference.dual_head._dataset.physical_dynamics.codec import (
    TAIL_SLICE,
    grip_flags,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.tail import (
    DEFAULT_TAIL_KEYS,
    tail_statistics,
)

PD_S_KEYS = [
    (slice(0, 3), "pdm_follow_left_ee_pos_body"),
    (slice(3, 9), "pdm_follow_left_ee_rot6d_body"),
    (slice(9, 10), "pdm_follow_left_gripper_delta"),
    (slice(10, 13), "pdm_follow_right_ee_pos_body"),
    (slice(13, 19), "pdm_follow_right_ee_rot6d_body"),
    (slice(19, 20), "pdm_follow_right_gripper_delta"),
]
S_KEYS = [
    (slice(0, 3), "cerebellum_follow_left_ee_pos_body"),
    (slice(3, 9), "cerebellum_follow_left_ee_rot6d_body"),
    (slice(9, 10), "cerebellum_follow_left_gripper_delta"),
    (slice(10, 13), "cerebellum_follow_right_ee_pos_body"),
    (slice(13, 19), "cerebellum_follow_right_ee_rot6d_body"),
    (slice(19, 20), "cerebellum_follow_right_gripper_delta"),
]

PD_R_KEYS = [
    (slice(0, 3), "pdm_residual_left_ee_pos_tool"),
    (slice(3, 9), "pdm_residual_left_ee_rot6d_tool"),
    (slice(9, 10), "pdm_residual_left_gripper"),
    (slice(10, 13), "pdm_residual_right_ee_pos_tool"),
    (slice(13, 19), "pdm_residual_right_ee_rot6d_tool"),
    (slice(19, 20), "pdm_residual_right_gripper"),
]
R_KEYS = [
    (slice(0, 3), "cerebellum_residual_left_ee_pos_tool"),
    (slice(3, 9), "cerebellum_residual_left_ee_rot6d_tool"),
    (slice(9, 10), "cerebellum_residual_left_gripper"),
    (slice(10, 13), "cerebellum_residual_right_ee_pos_tool"),
    (slice(13, 19), "cerebellum_residual_right_ee_rot6d_tool"),
    (slice(19, 20), "cerebellum_residual_right_gripper"),
]

# G: 39 = left anchor 10 | right anchor 10 | dual-arm relation 9 | base extrinsic 9 | model_dt 1
G_DIM = 39
G_ANCHOR_KEYS = [
    (slice(0, 3), "follow_left_ee_cartesian_pos"),
    (slice(3, 9), "follow_left_ee_rotation_6D"),
    (slice(9, 10), "follow_left_gripper"),
    (slice(10, 13), "follow_right_ee_cartesian_pos"),
    (slice(13, 19), "follow_right_ee_rotation_6D"),
    (slice(19, 20), "follow_right_gripper"),
]
G_DT_SLICE = slice(38, 39)
G_UNCALIBRATED_SLICE = slice(20, 38)

FLOOR = {"pos": 1e-3, "rot": 1e-3, "grip": 1e-3}
HISTORY_MODES = ("independent", "mirror")
_ROT6D_INVERSE = ((0, False), (3, False), (2, True), (1, False), (4, False), (5, True))


def _resolve_stat_key(table, pd_key: str, cb_key: str) -> str:
    if pd_key in table:
        return pd_key
    return cb_key


def has_flat_s_keys(table) -> bool:
    return isinstance(table, dict) and (
        PD_S_KEYS[0][1] in table or S_KEYS[0][1] in table
    )


def has_flat_m_keys(table) -> bool:
    return isinstance(table, dict) and (
        PD_M_KEYS[0][1] in table or M_KEYS[0][1] in table
    )


def _neg(lo, span):
    return -(lo + span), span


def _mirror_block(lo, span, width, grip_delta=True):
    """Statistics of ΔS(+k)^-1 for one field block, from the +k row (lo, span: [width])."""
    lo, span = np.array(lo, dtype=np.float64), np.array(span, dtype=np.float64)
    if width == 6:
        out_lo, out_span = np.empty(6), np.empty(6)
        for j, (src, neg) in enumerate(_ROT6D_INVERSE):
            a, b = _neg(lo[src], span[src]) if neg else (lo[src], span[src])
            out_lo[j], out_span[j] = a, b
        return out_lo, out_span
    if width == 1 and not grip_delta:
        return lo, span
    return _neg(lo, span)


def _floor_for(sl, floors=None):
    f = FLOOR if floors is None else {**FLOOR, **floors}
    width = sl.stop - sl.start
    return f["pos"] if width == 3 else f["rot"] if width == 6 else f["grip"]


def _pava_nondecreasing(y):
    """Pool Adjacent Violators Algorithm (L2 isotonic regression) for a 1D array (non-decreasing)."""
    blocks = [[float(v), 1] for v in np.asarray(y, dtype=np.float64).reshape(-1)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] / blocks[i][1] > blocks[i + 1][0] / blocks[i + 1][1]:
            blocks[i][0] += blocks[i + 1][0]
            blocks[i][1] += blocks[i + 1][1]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    out = np.empty(len(y), dtype=np.float64)
    idx = 0
    for s, c in blocks:
        out[idx : idx + c] = s / c
        idx += c
    return out


def _smooth_monotone_1d(y, n_passes=4):
    """Monotone non-decreasing smoothing via PAVA + zero-phase [0.25, 0.5, 0.25] filtering."""
    hm = _pava_nondecreasing(y)
    for _ in range(int(n_passes)):
        if len(hm) < 3:
            break
        nxt = hm.copy()
        nxt[1:-1] = 0.25 * hm[:-2] + 0.5 * hm[1:-1] + 0.25 * hm[2:]
        hm = _pava_nondecreasing(nxt)
    return hm


def _smooth_1d(y, n_passes=2):
    """Zero-phase [0.25, 0.5, 0.25] interior smoothing without directional monotonicity constraint."""
    hm = np.asarray(y, dtype=np.float64).reshape(-1).copy()
    for _ in range(int(n_passes)):
        if len(hm) < 3:
            break
        nxt = hm.copy()
        nxt[1:-1] = 0.25 * hm[:-2] + 0.5 * hm[1:-1] + 0.25 * hm[2:]
        hm = nxt
    return hm


def _smooth_along_offsets(
    vals, offsets, min_val, monotone_from_zero=True, smooth_passes=4
):
    """Smooth per-offset positive scale array ``vals`` [N, D] along signed ``offsets`` [N]."""
    out = np.maximum(np.asarray(vals, dtype=np.float64).copy(), min_val)
    if offsets is None or len(offsets) <= 1 or int(smooth_passes) <= 0:
        return out
    offs = np.asarray(offsets, dtype=np.int64).reshape(-1)
    # Future / anchor branch (o >= 0): strictly non-decreasing as offset grows 0 -> 1 -> ... -> H_max
    pos_idx = np.nonzero(offs >= 0)[0]
    if len(pos_idx) > 1:
        order = pos_idx[np.argsort(offs[pos_idx])]
        for d in range(out.shape[1]):
            out[order, d] = np.maximum(
                _smooth_monotone_1d(out[order, d], n_passes=smooth_passes), min_val
            )
    # History branch (o < 0)
    neg_idx = np.nonzero(offs < 0)[0]
    if len(neg_idx) > 1:
        if monotone_from_zero:
            # S: anchor is 0, so amplitude grows monotonically with |o| (-1 -> -2 -> -3 -> -4)
            order = neg_idx[np.argsort(np.abs(offs[neg_idx]))]
            for d in range(out.shape[1]):
                out[order, d] = np.maximum(
                    _smooth_monotone_1d(out[order, d], n_passes=smooth_passes), min_val
                )
        else:
            # M: servo tracking lag minimum lies inside history (-2/-3), smooth without forcing monotone sign
            order = neg_idx[np.argsort(offs[neg_idx])]
            for d in range(out.shape[1]):
                out[order, d] = np.maximum(
                    _smooth_1d(out[order, d], n_passes=min(int(smooth_passes), 2)),
                    min_val,
                )
    return out


def _zero_center_pose_rows(
    lo, span, width, floor, offsets=None, monotone_from_zero=True, smooth_passes=4
):
    """Zero-centered symmetric normalization for relative pos [0:3] and rot6d off-diagonals [1,2,3,5],
    and +1.0 upper-anchored normalization for rot6d diagonals [0,4], with cross-offset monotone smoothing.
    """
    lo = np.asarray(lo, dtype=np.float64)
    span = np.asarray(span, dtype=np.float64)
    hi = lo + span
    floor = float(floor)
    if width == 3:
        half = np.maximum(np.maximum(np.abs(lo), np.abs(hi)), 0.5 * floor)
        half = _smooth_along_offsets(
            half,
            offsets,
            0.5 * floor,
            monotone_from_zero=monotone_from_zero,
            smooth_passes=smooth_passes,
        )
        return -half, 2.0 * half
    if width == 6:
        out_lo = np.empty_like(lo)
        out_span = np.empty_like(span)
        off_cols = [1, 2, 3, 5]
        diag_cols = [0, 4]
        half_off = np.maximum(
            np.maximum(np.abs(lo[:, off_cols]), np.abs(hi[:, off_cols])), 0.5 * floor
        )
        half_off = _smooth_along_offsets(
            half_off,
            offsets,
            0.5 * floor,
            monotone_from_zero=monotone_from_zero,
            smooth_passes=smooth_passes,
        )
        out_lo[:, off_cols] = -half_off
        out_span[:, off_cols] = 2.0 * half_off
        span_diag = np.maximum(1.0 - lo[:, diag_cols], floor)
        span_diag = _smooth_along_offsets(
            span_diag,
            offsets,
            floor,
            monotone_from_zero=monotone_from_zero,
            smooth_passes=smooth_passes,
        )
        out_lo[:, diag_cols] = 1.0 - span_diag
        out_span[:, diag_cols] = span_diag
        return out_lo, out_span
    return lo, np.maximum(span, floor)


R_UNLABELED_KEY = "_r_unlabeled"


def _rows(entry, key):
    arr = np.asarray(entry[key], dtype=np.float64)
    return arr if arr.ndim == 2 else arr[None, :]


def _ee_overlay(table, end_effector):
    """One embodiment's flat propri table overlaid with its end-effector table (``table[end_effector]``) when that
    exists."""
    sub = (
        table.get(end_effector)
        if (isinstance(table, dict) and end_effector is not None)
        else None
    )
    return {**table, **sub} if isinstance(sub, dict) else table


class PhysicalDynamicsNormalizer:
    def __init__(
        self,
        sr_stats,
        propri_stats=None,
        embodiment="ex_normal",
        lo_key="q001",
        span_key="delta_001",
        dt_range=(0.0, 0.1),
        floor=None,
        end_effector=None,
        floors=None,
        grip_repr="delta",
        history="independent",
        tail_stats=None,
        tail_keys=None,
        tail_floor=None,
        propri_by_end_effector=False,
        zero_center_smooth=False,
        smooth_passes=8,
    ):
        if history not in HISTORY_MODES:
            raise ValueError(f"history must be one of {HISTORY_MODES}, got {history!r}")
        s_abs, r_abs = grip_flags(grip_repr)
        self.grip_repr, self.history = grip_repr, history
        self.zero_center_smooth = bool(zero_center_smooth)
        self.smooth_passes = int(smooth_passes)
        if floor is not None and floors is not None and dict(floor) != dict(floors):
            raise ValueError("pass either floor= or its alias floors=, not both")
        self.floors = {**FLOOR, **((floor if floor is not None else floors) or {})}
        if isinstance(sr_stats, str):
            with open(sr_stats) as f:
                sr_stats = json.load(f)
        if isinstance(propri_stats, str):
            with open(propri_stats) as f:
                propri_stats = json.load(f)
        emb = sr_stats[embodiment]
        if not has_flat_s_keys(emb):
            if end_effector is None or end_effector not in emb:
                raise KeyError(
                    f"{embodiment}: statistics are per end effector {sorted(emb)}; "
                    f"got end_effector={end_effector!r}"
                )
            emb = emb[end_effector]
        meta = sr_stats.get(
            "meta", sr_stats.get("metadata", sr_stats.get("_metadata", {}))
        )

        # ---- S: rows by signed offset (pdm_follow_* -> cerebellum_follow_*) ----
        offsets = None
        resolved_s_keys = [
            (sl, _resolve_stat_key(emb, pd_k, cb_k))
            for (sl, pd_k), (_, cb_k) in zip(PD_S_KEYS, S_KEYS)
        ]
        for _, key in resolved_s_keys:
            off = emb[key].get("offsets", meta.get("offsets"))
            if off is None:
                raise KeyError(f"no offsets for {key}")
            off = [int(o) for o in off]
            if offsets is None:
                offsets = off
            elif off != offsets:
                raise ValueError(f"offset list mismatch for {key}")
        if 0 in offsets:
            raise ValueError("offset 0 must not have its own statistics row")
        self.offsets = np.asarray(offsets, dtype=np.int64)
        n = len(offsets)
        self.S_lo = np.zeros((n, 26))
        self.S_span = np.ones((n, 26))
        for sl, key in resolved_s_keys:
            lo, span = _rows(emb[key], lo_key), _rows(emb[key], span_key)
            width = sl.stop - sl.start
            if lo.shape != (n, width):
                raise ValueError(f"{key}: expected {(n, width)}, got {lo.shape}")
            fl = _floor_for(sl, self.floors)
            if self.zero_center_smooth and width in (3, 6):
                lo, span = _zero_center_pose_rows(
                    lo,
                    span,
                    width,
                    fl,
                    offsets=self.offsets,
                    monotone_from_zero=True,
                    smooth_passes=self.smooth_passes,
                )
            if history == "mirror":
                lo, span = lo.copy(), span.copy()
                for r, o in enumerate(offsets):
                    if o < 0 and -o in offsets:
                        src = offsets.index(-o)
                        lo[r], span[r] = _mirror_block(
                            lo[src], span[src], width, grip_delta=not s_abs
                        )
            self.S_lo[:, sl] = lo
            self.S_span[:, sl] = np.maximum(span, fl)
        # offset -> row lookup; offset 0 reuses +1
        self._off_min, self._off_max = int(self.offsets.min()), int(self.offsets.max())
        self._row_of = np.full(self._off_max - self._off_min + 1, -1, dtype=np.int64)
        for r, o in enumerate(offsets):
            self._row_of[o - self._off_min] = r
        if 1 not in offsets:
            raise ValueError("offset +1 row is required (offset 0 reuses it)")
        self._row_of[0 - self._off_min] = offsets.index(1)

        # ---- R: one fixed row (pdm_residual_* -> cerebellum_residual_*) ----
        self.R_lo = np.zeros(26)
        self.R_span = np.ones(26)
        self.R_available = True
        resolved_r_keys = [
            (sl, _resolve_stat_key(emb, pd_k, cb_k))
            for (sl, pd_k), (_, cb_k) in zip(PD_R_KEYS, R_KEYS)
        ]
        if emb.get(R_UNLABELED_KEY) and not any(
            key in emb for _, key in resolved_r_keys
        ):
            self.R_available = False
            self.R_lo = np.full(26, -1.0)
            self.R_span = np.full(26, 2.0)
        for sl, key in resolved_r_keys if self.R_available else ():
            lo, span = _rows(emb[key], lo_key), _rows(emb[key], span_key)
            width = sl.stop - sl.start
            if lo.shape[0] != 1:
                raise ValueError(
                    f"{key}: residual statistics must be one fixed row, got {lo.shape}"
                )
            fl = _floor_for(sl, self.floors)
            if self.zero_center_smooth and width in (3, 6):
                lo, span = _zero_center_pose_rows(
                    lo, span, width, fl, offsets=None, smooth_passes=0
                )
            self.R_lo[sl] = lo[0]
            self.R_span[sl] = np.maximum(span[0], fl)

        # ---- tail S (absolute, same row for every offset) ----
        self.S_has_stats = np.ones(26, dtype=bool)
        if isinstance(tail_stats, str):
            with open(tail_stats) as f:
                tail_stats = json.load(f)
        t_lo, t_span, t_has = tail_statistics(
            tail_stats,
            embodiment,
            {**DEFAULT_TAIL_KEYS, **(tail_keys or {})},
            lo_key,
            span_key,
            {"velocity": 0.05, "height": 0.01, "head": 0.02, **(tail_floor or {})},
        )
        self.S_lo[:, TAIL_SLICE] = t_lo
        self.S_span[:, TAIL_SLICE] = t_span
        self.S_has_stats[TAIL_SLICE] = t_has

        # ---- absolute gripper columns (grip_repr) ----
        if s_abs or r_abs:
            if propri_stats is None:
                raise ValueError(
                    f"grip_repr={grip_repr!r} needs propri_stats (absolute gripper statistics)"
                )
            pemb = propri_stats[embodiment]
            if propri_by_end_effector:
                pemb = _ee_overlay(pemb, end_effector)
            for col, side in ((9, "left"), (19, "right")):
                key = next(
                    (
                        k
                        for k in (f"master_{side}_gripper", f"follow_{side}_gripper")
                        if k in pemb
                    ),
                    None,
                )
                if key is None:
                    raise KeyError(
                        f"{embodiment}: no absolute gripper statistics for the {side} arm"
                    )
                glo = float(
                    np.asarray(pemb[key][lo_key], dtype=np.float64).reshape(-1)[0]
                )
                gspan = max(
                    float(
                        np.asarray(pemb[key][span_key], dtype=np.float64).reshape(-1)[0]
                    ),
                    self.floors["grip"],
                )
                if s_abs:
                    self.S_lo[:, col], self.S_span[:, col] = glo, gspan
                if r_abs:
                    self.R_lo[col], self.R_span[col] = glo, gspan

        # ---- G (pdm_G -> cerebellum_G -> G_ANCHOR_KEYS) ----
        self.G_lo = np.zeros(G_DIM)
        self.G_span = np.ones(G_DIM)
        pemb = (propri_stats or {}).get(embodiment) or {}
        if propri_by_end_effector:
            pemb = _ee_overlay(pemb, end_effector)
        g_table = (
            pemb
            if ("pdm_G" in pemb or "cerebellum_G" in pemb)
            else (emb if ("pdm_G" in emb or "cerebellum_G" in emb) else None)
        )
        self.G_has_stats = np.full(
            G_DIM, propri_stats is None and g_table is None, dtype=bool
        )
        if g_table is not None:
            g_key = "pdm_G" if "pdm_G" in g_table else "cerebellum_G"
            g_lo = np.asarray(g_table[g_key][lo_key], dtype=np.float64).reshape(-1)
            g_span = np.asarray(g_table[g_key][span_key], dtype=np.float64).reshape(-1)
            if g_lo.size not in (20, G_DIM) or g_span.size != g_lo.size:
                raise ValueError(
                    f"{g_key}: expected 20 or {G_DIM} values, got {g_lo.shape}"
                )
            for sl, _ in G_ANCHOR_KEYS:
                self.G_lo[sl] = g_lo[sl]
                self.G_span[sl] = np.maximum(g_span[sl], _floor_for(sl, self.floors))
                self.G_has_stats[sl] = True
        for sl, key in G_ANCHOR_KEYS:
            if key not in pemb:
                continue
            lo = np.asarray(pemb[key][lo_key], dtype=np.float64).reshape(-1)
            span = np.asarray(pemb[key][span_key], dtype=np.float64).reshape(-1)
            self.G_lo[sl] = lo
            self.G_span[sl] = np.maximum(span, _floor_for(sl, self.floors))
            self.G_has_stats[sl] = True
        self.G_lo[G_DT_SLICE] = dt_range[0]
        self.G_span[G_DT_SLICE] = dt_range[1] - dt_range[0]
        self.G_has_stats[G_DT_SLICE] = True

    def S_rows(self, offsets):
        offsets = np.asarray(offsets, dtype=np.int64)
        if offsets.min() < self._off_min or offsets.max() > self._off_max:
            raise ValueError(
                f"offsets {offsets.min()}..{offsets.max()} outside statistics "
                f"range {self._off_min}..{self._off_max}"
            )
        rows = self._row_of[offsets - self._off_min]
        if (rows < 0).any():
            raise ValueError(f"missing statistics rows for offsets {offsets[rows < 0]}")
        return rows

    def normalize_S(self, x, offsets):
        r = self.S_rows(offsets)
        return 2.0 * (x - self.S_lo[r]) / self.S_span[r] - 1.0

    def unnormalize_S(self, z, offsets):
        r = self.S_rows(offsets)
        return (z + 1.0) / 2.0 * self.S_span[r] + self.S_lo[r]

    def normalize_R(self, x):
        return 2.0 * (x - self.R_lo) / self.R_span - 1.0

    def unnormalize_R(self, z):
        return (z + 1.0) / 2.0 * self.R_span + self.R_lo

    def normalize_G(self, x):
        return 2.0 * (x - self.G_lo) / self.G_span - 1.0

    def unnormalize_G(self, z):
        return (z + 1.0) / 2.0 * self.G_span + self.G_lo

    def state_dict(self):
        out = {
            "offsets": self.offsets.copy(),
            "S_lo": self.S_lo.copy(),
            "S_span": self.S_span.copy(),
            "R_lo": self.R_lo.copy(),
            "R_span": self.R_span.copy(),
            "G_lo": self.G_lo.copy(),
            "G_span": self.G_span.copy(),
            "floors": dict(self.floors),
            "grip_repr": self.grip_repr,
            "history": self.history,
        }
        if self.zero_center_smooth:
            out["zero_center_smooth"] = True
            out["smooth_passes"] = self.smooth_passes
        return out


ControlNormalizer = PhysicalDynamicsNormalizer


class MasterNormalizer:
    """r_repr=master (dualM): the second field (master pose in the anchor follow frame) is normalised
    with the per-offset S statistics of its row."""

    r_master = True

    def __init__(self, base, offsets_full):
        self.base = base
        self.full = np.asarray(offsets_full, dtype=np.int64)

    def __getattr__(self, k):
        if k in ("base", "full"):
            raise AttributeError(k)
        return getattr(self.base, k)

    def _off(self, x, offsets):
        if offsets is not None:
            return np.asarray(offsets, dtype=np.int64)
        if np.shape(x)[-2] == len(self.full):
            return self.full
        raise ValueError("r_repr=master needs the row offsets of the second field")

    def normalize_R(self, x, offsets=None):
        return self.base.normalize_S(x, self._off(x, offsets))

    def unnormalize_R(self, z, offsets=None):
        return self.base.unnormalize_S(z, self._off(z, offsets))


PD_M_KEYS = [
    (slice(0, 3), "pdm_master_left_ee_pos_body"),
    (slice(3, 9), "pdm_master_left_ee_rot6d_body"),
    (slice(9, 10), "pdm_master_left_gripper"),
    (slice(10, 13), "pdm_master_right_ee_pos_body"),
    (slice(13, 19), "pdm_master_right_ee_rot6d_body"),
    (slice(19, 20), "pdm_master_right_gripper"),
]
M_KEYS = [
    (slice(0, 3), "cerebellum_master_left_ee_pos_body"),
    (slice(3, 9), "cerebellum_master_left_ee_rot6d_body"),
    (slice(9, 10), "cerebellum_master_left_gripper"),
    (slice(10, 13), "cerebellum_master_right_ee_pos_body"),
    (slice(13, 19), "cerebellum_master_right_ee_rot6d_body"),
    (slice(19, 20), "cerebellum_master_right_gripper"),
]
M_SCALE_MODES = ("own", "floor_max", "union")


class MasterStatsNormalizer(MasterNormalizer):
    """r_repr=master with dedicated M statistics (``own`` | ``floor_max`` | ``union``), supporting
    both ``pdm_master_*`` and legacy ``cerebellum_master_*`` JSON keys."""

    def __init__(
        self,
        base,
        offsets_full,
        m_stats,
        embodiment,
        end_effector=None,
        mode="own",
        pose_only=True,
        lo_key="q001",
        span_key="delta_001",
        zero_center_smooth=None,
        smooth_passes=None,
    ):
        super().__init__(base, offsets_full)
        if mode not in M_SCALE_MODES:
            raise ValueError(
                f"master statistics mode must be one of {M_SCALE_MODES}, got {mode!r}"
            )
        if isinstance(m_stats, str):
            with open(m_stats) as f:
                m_stats = json.load(f)
        emb = m_stats[embodiment]
        if not has_flat_m_keys(emb):
            if end_effector is None or end_effector not in emb:
                raise KeyError(
                    f"{embodiment}: master statistics are per end effector {sorted(emb)}; "
                    f"got end_effector={end_effector!r}"
                )
            emb = emb[end_effector]
        zc_smooth = (
            getattr(base, "zero_center_smooth", False)
            if zero_center_smooth is None
            else bool(zero_center_smooth)
        )
        sm_passes = (
            getattr(base, "smooth_passes", 4)
            if smooth_passes is None
            else int(smooth_passes)
        )
        self.zero_center_smooth = zc_smooth
        self.smooth_passes = sm_passes
        full = [int(o) for o in self.full]
        S_lo = base.S_lo[base.S_rows(self.full)]
        S_span = base.S_span[base.S_rows(self.full)]
        lo, span = S_lo.copy(), S_span.copy()
        for (sl, pd_k), (_, cb_k) in zip(PD_M_KEYS, M_KEYS):
            width = sl.stop - sl.start
            if pose_only and width == 1:
                continue
            key = _resolve_stat_key(emb, pd_k, cb_k)
            ent = emb[key]
            offs = [int(o) for o in ent["offsets"]]
            missing = sorted(set(full) - set(offs))
            if missing:
                raise ValueError(
                    f"{key}: no master statistics rows for offsets {missing}"
                )
            rows = [offs.index(o) for o in full]
            fl = _floor_for(sl, base.floors)
            m_lo = _rows(ent, lo_key)[rows]
            m_span = np.maximum(_rows(ent, span_key)[rows], fl)
            if zc_smooth and width in (3, 6):
                if mode == "own":
                    lo[:, sl], span[:, sl] = _zero_center_pose_rows(
                        m_lo,
                        m_span,
                        width,
                        fl,
                        offsets=self.full,
                        monotone_from_zero=False,
                        smooth_passes=sm_passes,
                    )
                else:
                    a = np.minimum(S_lo[:, sl], m_lo)
                    b = np.maximum(S_lo[:, sl] + S_span[:, sl], m_lo + m_span)
                    lo[:, sl], span[:, sl] = _zero_center_pose_rows(
                        a,
                        b - a,
                        width,
                        fl,
                        offsets=self.full,
                        monotone_from_zero=False,
                        smooth_passes=sm_passes,
                    )
            elif mode == "own":
                lo[:, sl], span[:, sl] = m_lo, m_span
            elif mode == "floor_max":
                wide = np.maximum(S_span[:, sl], m_span)
                lo[:, sl] = S_lo[:, sl] + 0.5 * (S_span[:, sl] - wide)
                span[:, sl] = wide
            else:
                a = np.minimum(S_lo[:, sl], m_lo)
                b = np.maximum(S_lo[:, sl] + S_span[:, sl], m_lo + m_span)
                lo[:, sl], span[:, sl] = a, b - a
        self.mode, self.pose_only = mode, bool(pose_only)
        self.M_lo, self.M_span = lo, span
        self._full_min = full[0]
        if full != list(range(full[0], full[0] + len(full))):
            raise ValueError("offsets_full must be consecutive")

    def _rows_full(self, offsets):
        r = np.asarray(offsets, dtype=np.int64) - self._full_min
        if r.min() < 0 or r.max() >= len(self.full):
            raise ValueError(
                f"offsets {int(np.min(offsets))}..{int(np.max(offsets))} outside the master statistics "
                f"rows {self._full_min}..{self._full_min + len(self.full) - 1}"
            )
        return r

    def normalize_R(self, x, offsets=None):
        r = self._rows_full(self._off(x, offsets))
        return 2.0 * (x - self.M_lo[r]) / self.M_span[r] - 1.0

    def unnormalize_R(self, z, offsets=None):
        r = self._rows_full(self._off(z, offsets))
        return (z + 1.0) / 2.0 * self.M_span[r] + self.M_lo[r]

    def state_dict(self):
        out = self.base.state_dict()
        out.update(
            {
                "M_offsets": self.full.copy(),
                "M_lo": self.M_lo.copy(),
                "M_span": self.M_span.copy(),
                "M_mode": self.mode,
                "M_pose_only": self.pose_only,
            }
        )
        return out
