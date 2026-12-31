"""Physical Dynamics flow-block sampling and row layout (data side, numpy, CPU workers).

Each observation expands into K heterogeneous flow blocks. A block is a list of
rows in this order:

    [G context row] [history rows i = -L..-1] [row 0] [rows 1..H]

Every S/R row carries two fields (Follow ΔS, Residual R / Master M), each with a role:
ABSENT (not input, tau 0, neutral value), KNOWN (clean condition, tau 1) or
GENERATE (noised with the block tau, supervised). The G row is a fully known
context row that carries no S/R field.

Task semantics:
    A  follow only:   S history known, S future generated, R absent everywhere
    B  joint + RTC:   S/R history known; R_0..R_{d-1} committed; row-pin also
                      commits S_1..S_{d-1}; everything else generated
    C  S -> R:        S known on every row (desired plan), optional committed R
                      prefix, remaining R generated
    D  R -> S:        R known on every row, future S generated
Row H has no residual (outside the window): R_H is ABSENT for all tasks.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

ROLE_ABSENT, ROLE_KNOWN, ROLE_GEN = 0, 1, 2
KIND_G, KIND_HIST, KIND_CUR, KIND_FUT = 0, 1, 2, 3
TASK_A, TASK_B, TASK_C, TASK_D = 0, 1, 2, 3
TASK_NAMES = {TASK_A: "A", TASK_B: "B", TASK_C: "C", TASK_D: "D"}
PIN_NONE, PIN_ROW, PIN_FIELD = 0, 1, 2
CTRL_UNKNOWN = 0  # controller identity ids: 0 unknown, 1 cartesian, 2 rl_tele


@dataclass
class PhysicalDynamicsBlockConfig:
    n_b_blocks: int = 8
    n_aux_blocks: int = 4
    aux_tasks: Sequence[int] = (TASK_A, TASK_C, TASK_D)
    aux_probs: Sequence[float] = (0.30, 0.35, 0.35)
    horizons: Sequence[int] = (8, 16, 32)
    horizon_probs: Sequence[float] = (1 / 3, 1 / 3, 1 / 3)
    hist_lens: Sequence[int] = (0, 2, 4)
    hist_probs: Sequence[float] = (0.2, 0.3, 0.5)
    L_max: int = 4
    H_max: int = 32
    rtc_prob: float = 0.75
    rtc_max_delay: int = 5
    row_pin_prob: float = 0.7
    c_prefix_prob: float = 0.5
    rope_gap: int = 0
    use_g_row: bool = True
    compact_sr_tokens: bool = False
    random_prefix_drop_prob: float = 0.3
    random_prefix_keep_last_k: int = 2
    ctrl_unknown_prob: float = 0.1
    tau_beta_a: float = 1.5
    tau_beta_b: float = 1.0
    tau_s: float = 0.999
    b_weight: float = 1.0
    aux_weight: float = 0.5
    row_budget: Optional[int] = None
    max_blocks: Optional[int] = None

    @property
    def base_rows(self):
        """Number of rows in the per-sample base arrays (offsets -L_max..H_max)."""
        return self.L_max + 1 + self.H_max


CerebellumBlockConfig = PhysicalDynamicsBlockConfig


@dataclass
class BlockSpec:
    task: int
    H: int
    L: int
    d: int
    pin: int
    tau: float
    weight: float
    ctrl_unknown: bool = False


@dataclass
class BlockRows:
    """Row metadata of one sample (all blocks concatenated in block order)."""

    block_id: np.ndarray  # [R] int
    kind: np.ndarray  # [R] int (KIND_*)
    offset: np.ndarray  # [R] int signed physical offset (0 for the G row)
    base_row: np.ndarray  # [R] int index into the per-sample base arrays (-1 for G)
    role: np.ndarray  # [R, 2] int (ROLE_*), fields (S, R)
    pos: np.ndarray  # [R] int position offset inside the flow range
    known_prefix: np.ndarray  # [R] bool (row belongs to the block's fully known prefix)
    key_hidden: (
        np.ndarray
    )  # [R] bool (random prefix drop: invisible as key to open rows)
    task: np.ndarray  # [R] int
    blocks: List[BlockSpec] = field(default_factory=list)


def sample_tau(rng, cfg, n):
    return (1.0 - rng.beta(cfg.tau_beta_a, cfg.tau_beta_b, size=n)) * cfg.tau_s


def _choose(rng, values, probs):
    return values[
        int(
            rng.choice(
                len(values), p=np.asarray(probs, dtype=np.float64) / np.sum(probs)
            )
        )
    ]


def sample_blocks(
    rng,
    cfg: PhysicalDynamicsBlockConfig,
    n_hist_avail: int,
    n_fut_avail: int,
    n_r_avail: int,
) -> List[BlockSpec]:
    """Sample the K = n_b + n_aux block specs for one observation.

    n_hist_avail: contiguous valid history rows before the anchor (0..L_max).
    n_fut_avail: contiguous valid future rows after the anchor (S rows 1..n).
    n_r_avail: contiguous rows with a residual label starting at row 0
        (R rows 0..n-1). Tasks that use R (B, C, D) need R on rows 0..H-1;
        when no horizon satisfies that they fall back to A (never zero labels).
    """
    H_allowed = [h for h in cfg.horizons if h <= min(n_fut_avail, cfg.H_max)]
    if not H_allowed:
        return []
    H_allowed_r = [h for h in H_allowed if h <= n_r_avail]
    if cfg.row_budget is not None:
        return _sample_blocks_budget(rng, cfg, n_hist_avail, H_allowed, H_allowed_r)
    specs = []
    taus = sample_tau(rng, cfg, cfg.n_b_blocks + cfg.n_aux_blocks)
    for k in range(cfg.n_b_blocks + cfg.n_aux_blocks):
        is_b = k < cfg.n_b_blocks
        task = TASK_B if is_b else _choose(rng, list(cfg.aux_tasks), cfg.aux_probs)
        if task != TASK_A and not H_allowed_r:
            task = TASK_A
        cand = H_allowed if task == TASK_A else H_allowed_r
        probs = [p for h, p in zip(cfg.horizons, cfg.horizon_probs) if h in cand]
        H = _choose(rng, cand, probs)
        L = min(_choose(rng, list(cfg.hist_lens), cfg.hist_probs), n_hist_avail)
        d, pin = 0, PIN_NONE
        max_d = min(cfg.rtc_max_delay, H - 1)
        if task == TASK_B and max_d >= 1 and rng.random() < cfg.rtc_prob:
            d = int(rng.integers(1, max_d + 1))
            pin = PIN_ROW if rng.random() < cfg.row_pin_prob else PIN_FIELD
        elif task == TASK_C and max_d >= 1 and rng.random() < cfg.c_prefix_prob:
            d = int(rng.integers(1, max_d + 1))
            pin = PIN_FIELD
        w = (
            cfg.b_weight / cfg.n_b_blocks
            if is_b
            else cfg.aux_weight / max(cfg.n_aux_blocks, 1)
        )
        specs.append(
            BlockSpec(
                task=task,
                H=H,
                L=L,
                d=d,
                pin=pin,
                tau=float(taus[k]),
                weight=w,
                ctrl_unknown=bool(rng.random() < cfg.ctrl_unknown_prob),
            )
        )
    return specs


def _one_block(rng, cfg, task, n_hist_avail, H_allowed, H_allowed_r):
    """Task-dependent H / L / RTC draw for one block (same rules as the fixed-K path)."""
    if task != TASK_A and not H_allowed_r:
        task = TASK_A
    cand = H_allowed if task == TASK_A else H_allowed_r
    probs = [p for h, p in zip(cfg.horizons, cfg.horizon_probs) if h in cand]
    H = _choose(rng, cand, probs)
    L = min(_choose(rng, list(cfg.hist_lens), cfg.hist_probs), n_hist_avail)
    d, pin = 0, PIN_NONE
    max_d = min(cfg.rtc_max_delay, H - 1)
    if task == TASK_B and max_d >= 1 and rng.random() < cfg.rtc_prob:
        d = int(rng.integers(1, max_d + 1))
        pin = PIN_ROW if rng.random() < cfg.row_pin_prob else PIN_FIELD
    elif task == TASK_C and max_d >= 1 and rng.random() < cfg.c_prefix_prob:
        d = int(rng.integers(1, max_d + 1))
        pin = PIN_FIELD
    return task, H, L, d, pin


def block_rows(cfg: PhysicalDynamicsBlockConfig, H: int, L: int) -> int:
    """Rows one block occupies: [G] + L history + row 0 + H future rows."""
    return (1 if cfg.use_g_row else 0) + L + 1 + H


def _sample_blocks_budget(rng, cfg, n_hist_avail, H_allowed, H_allowed_r):
    """Adaptive K: draw blocks until the next one would exceed ``cfg.row_budget``."""
    p_b = cfg.n_b_blocks / max(cfg.n_b_blocks + cfg.n_aux_blocks, 1)
    drawn, used = [], 0
    while cfg.max_blocks is None or len(drawn) < cfg.max_blocks:
        is_b = rng.random() < p_b
        task0 = TASK_B if is_b else _choose(rng, list(cfg.aux_tasks), cfg.aux_probs)
        task, H, L, d, pin = _one_block(
            rng, cfg, task0, n_hist_avail, H_allowed, H_allowed_r
        )
        rows = block_rows(cfg, H, L)
        if used + rows > cfg.row_budget:
            if drawn:
                break
            fit = _shrink_first_block(cfg, task, H, d, pin, H_allowed, H_allowed_r)
            if fit is None:
                break
            H, L, d = fit
            rows = block_rows(cfg, H, L)
        drawn.append((is_b, task, H, L, d, pin))
        used += rows
    n_b = sum(1 for x in drawn if x[0])
    n_aux = len(drawn) - n_b
    taus = sample_tau(rng, cfg, len(drawn))
    specs = []
    for k, (is_b, task, H, L, d, pin) in enumerate(drawn):
        w = cfg.b_weight / max(n_b, 1) if is_b else cfg.aux_weight / max(n_aux, 1)
        specs.append(
            BlockSpec(
                task=task,
                H=H,
                L=L,
                d=d,
                pin=pin,
                tau=float(taus[k]),
                weight=w,
                ctrl_unknown=bool(rng.random() < cfg.ctrl_unknown_prob),
            )
        )
    return specs


def _shrink_first_block(cfg, task, H, d, pin, H_allowed, H_allowed_r):
    """(H, L, d) of the largest block of this task that fits ``cfg.row_budget`` without history,
    or None. Tasks with a residual keep to the horizons with residual labels."""
    cand = sorted(H_allowed if task == TASK_A else H_allowed_r, reverse=True)
    for h in cand:
        if h <= H and block_rows(cfg, h, 0) <= cfg.row_budget:
            return h, 0, min(d, h - 1)
    return None


def _row_roles(task, i, H, d, pin):
    """(role_S, role_R) of S/R row i of a block."""
    if i < 0:  # history
        return ROLE_KNOWN, (ROLE_ABSENT if task == TASK_A else ROLE_KNOWN)
    if i == H:  # last row: no residual inside the window
        return (ROLE_KNOWN if task == TASK_C else ROLE_GEN), ROLE_ABSENT
    if i == 0:
        s = ROLE_KNOWN
        if task == TASK_A:
            r = ROLE_ABSENT
        elif task == TASK_D:
            r = ROLE_KNOWN
        else:  # B, C
            r = ROLE_KNOWN if d >= 1 else ROLE_GEN
        return s, r
    # 1 <= i <= H-1
    if task == TASK_A:
        return ROLE_GEN, ROLE_ABSENT
    if task == TASK_D:
        return ROLE_GEN, ROLE_KNOWN
    if task == TASK_C:
        return ROLE_KNOWN, (ROLE_KNOWN if i < d else ROLE_GEN)
    # B
    if i < d:
        return (ROLE_KNOWN if pin == PIN_ROW else ROLE_GEN), ROLE_KNOWN
    return ROLE_GEN, ROLE_GEN


def layout_rows(
    rng, cfg: PhysicalDynamicsBlockConfig, specs: List[BlockSpec]
) -> BlockRows:
    cols = {
        k: []
        for k in (
            "block_id",
            "kind",
            "offset",
            "base_row",
            "role",
            "pos",
            "known_prefix",
            "key_hidden",
            "task",
        )
    }
    for b, sp in enumerate(specs):
        rows = []
        if cfg.use_g_row:
            rows.append((KIND_G, 0, -1, (ROLE_ABSENT, ROLE_ABSENT), 0))
        for i in range(-sp.L, sp.H + 1):
            kind = KIND_HIST if i < 0 else KIND_CUR if i == 0 else KIND_FUT
            pos = (
                int(cfg.use_g_row)
                + cfg.L_max
                + i
                + (cfg.rope_gap if (sp.d > 0 and i >= sp.d) else 0)
            )
            rows.append(
                (
                    kind,
                    i,
                    i + cfg.L_max,
                    _row_roles(sp.task, i, sp.H, sp.d, sp.pin),
                    pos,
                )
            )
        open_seen = False
        known = []
        for _, _, _, role, _ in rows:
            if ROLE_GEN in role:
                open_seen = True
            known.append(not open_seen)
        hidden = [False] * len(rows)
        if sp.pin == PIN_ROW and sp.d > 0 and cfg.random_prefix_drop_prob > 0:
            n_maskable = max(sp.d - cfg.random_prefix_keep_last_k, 0)
            first_row0 = (1 if cfg.use_g_row else 0) + sp.L
            for j in range(n_maskable):  # committed rows 0..n_maskable-1 may be dropped
                if rng.random() < cfg.random_prefix_drop_prob:
                    hidden[first_row0 + j] = True
        for r, (kind, i, base, role, pos) in enumerate(rows):
            cols["block_id"].append(b)
            cols["kind"].append(kind)
            cols["offset"].append(i)
            cols["base_row"].append(base)
            cols["role"].append(role)
            cols["pos"].append(pos)
            cols["known_prefix"].append(known[r])
            cols["key_hidden"].append(hidden[r])
            cols["task"].append(sp.task)
    return BlockRows(
        block_id=np.asarray(cols["block_id"], dtype=np.int64),
        kind=np.asarray(cols["kind"], dtype=np.int64),
        offset=np.asarray(cols["offset"], dtype=np.int64),
        base_row=np.asarray(cols["base_row"], dtype=np.int64),
        role=np.asarray(cols["role"], dtype=np.int64).reshape(-1, 2),
        pos=np.asarray(cols["pos"], dtype=np.int64),
        known_prefix=np.asarray(cols["known_prefix"], dtype=bool),
        key_hidden=np.asarray(cols["key_hidden"], dtype=bool),
        task=np.asarray(cols["task"], dtype=np.int64),
        blocks=specs,
    )


def gather_values(rows: BlockRows, S_base: np.ndarray, R_base: np.ndarray):
    """Per-row clean (normalized) field values [R, 2, 26] (G rows get zeros)."""
    n = len(rows.block_id)
    vals = np.zeros((n, 2, S_base.shape[-1]), dtype=np.float32)
    m = rows.base_row >= 0
    vals[m, 0] = S_base[rows.base_row[m]]
    vals[m, 1] = R_base[rows.base_row[m]]
    return vals
