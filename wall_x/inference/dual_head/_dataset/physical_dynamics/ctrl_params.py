"""Master-follow control parameters as Physical Dynamics context (``ctrl_params``, off by default).

Fills G[20:34] with seven master-follow tracking parameters per arm, left then right:

    eff_delay_ms, lpf_T_ms, grip_delay_ms, grip_gain, grip_offset, z_offset_mm, rot_offset_deg

looked up per (robot id, side, month[, embodiment]) in ``ctrl_param_table.json``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import zlib
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

PARAMS = (
    "eff_delay_ms",
    "lpf_T_ms",
    "grip_delay_ms",
    "grip_gain",
    "grip_offset",
    "z_offset_mm",
    "rot_offset_deg",
)
N_PARAMS = len(PARAMS)
G_CTRL_START = 20
G_CTRL_SLICE = slice(G_CTRL_START, G_CTRL_START + 2 * N_PARAMS)  # G[20:34]
MODES = ("train", "always", "never")
_KEYS = {
    "enabled",
    "table",
    "mode",
    "mask_prob",
    "seed",
    "min_confidence",
    "jitter_scale",
    "table_sha256",
}
CONFIDENCE = ("none", "low", "medium", "high")
GRIP_IDX = (2, 3, 4)  # grip_delay_ms, grip_gain, grip_offset
ARM_IDX = (0, 1, 5, 6)  # eff_delay_ms, lpf_T_ms, z_offset_mm, rot_offset_deg

_ROBOT_RE = re.compile(r"\d{4,6}")
_DATE_RES = (
    re.compile(r"(20\d{2})_(\d{2})_(\d{2})"),
    re.compile(r"(20\d{2})(\d{2})(\d{2})"),
)

_M64 = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _M64
    return x ^ (x >> 31)


def jitter_normal(path: str, anchor_frame: int, seed: int, slot: int) -> float:
    """Standard normal fixed by (path, anchor frame, seed, slot 0..13 of G[20:34])."""
    h = zlib.crc32(
        f"{path}|{int(anchor_frame)}|ctrl_jitter|{int(seed)}|{int(slot)}".encode(
            "utf-8"
        )
    )
    a = _splitmix64(h)
    b = _splitmix64(a)
    u1 = ((a >> 11) + 0.5) / 2.0**53  # (0, 1)
    u2 = (b >> 11) / 2.0**53  # [0, 1)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def robot_and_month(path: str) -> Tuple[Optional[str], Optional[str]]:
    """Robot id (first path component of 4-6 digits) and YYYY-MM (episode directory date, else any date in
    the path) -- the same rule the master-follow study used to build its table."""
    parts = [p for p in str(path).rstrip("/").split("/") if p]
    robot = next((p for p in parts if _ROBOT_RE.fullmatch(p)), None)
    month = None
    if parts:
        for rx, s in ((_DATE_RES[0], parts[-1]), (_DATE_RES[1], "/".join(parts))):
            m = rx.search(s)
            if m:
                month = f"{m.group(1)}-{m.group(2)}"
                break
    return robot, month


class CtrlParams:
    def __init__(
        self,
        table: Mapping[str, Any],
        mode: str = "train",
        mask_prob: float = 0.5,
        seed: int = 0,
        min_confidence: str = "low",
        jitter_scale: float = 0.0,
    ):
        params = tuple(table.get("params", PARAMS))
        if params != PARAMS:
            raise ValueError(f"ctrl_params: table params {params} != expected {PARAMS}")
        if mode not in MODES:
            raise ValueError(f"ctrl_params.mode must be one of {MODES}, got {mode!r}")
        if not 0.0 <= mask_prob <= 1.0:
            raise ValueError(
                f"ctrl_params.mask_prob must be in [0, 1], got {mask_prob}"
            )
        if min_confidence not in CONFIDENCE[1:]:
            raise ValueError(
                f"ctrl_params.min_confidence must be one of {CONFIDENCE[1:]}, got {min_confidence!r}"
            )
        jitter_scale = float(jitter_scale)
        if not (math.isfinite(jitter_scale) and jitter_scale >= 0.0):
            raise ValueError(
                f"ctrl_params.jitter_scale must be a finite number >= 0, got {jitter_scale}"
            )
        self.mode, self.mask_prob, self.seed = mode, float(mask_prob), int(seed)
        self.jitter_scale = jitter_scale
        sig_tab = table.get("jitter_sigma") if jitter_scale > 0 else None
        if jitter_scale > 0 and not isinstance(sig_tab, Mapping):
            raise ValueError(
                "ctrl_params.jitter_scale > 0 needs a table with jitter_sigma"
            )
        self.entry_sigma: Dict[str, np.ndarray] = (
            {}
        )  # per entry, 0 where the entry has no value
        self.min_confidence = min_confidence
        lo = CONFIDENCE.index(min_confidence)
        self.entries: Dict[str, np.ndarray] = {}
        self.low_conf: Dict[str, bool] = {}  # entry shows a low-confidence group
        for k, e in (table.get("entries") or {}).items():
            z = e.get("z") if isinstance(e, Mapping) else e
            if z is None or len(z) != N_PARAMS:
                raise ValueError(f"ctrl_params: entry {k!r} needs {N_PARAMS} values")
            v = np.array(
                [np.nan if x is None else float(x) for x in z], dtype=np.float64
            )
            low = False
            for name, idx in (
                ("arm_confidence", ARM_IDX),
                ("grip_confidence", GRIP_IDX),
            ):
                conf = e.get(name, "high") if isinstance(e, Mapping) else "high"
                if conf not in CONFIDENCE:
                    raise ValueError(
                        f"ctrl_params: entry {k!r} {name} must be one of {CONFIDENCE}, got {conf!r}"
                    )
                if CONFIDENCE.index(conf) < lo:
                    v[list(idx)] = np.nan
                elif conf == "low" and np.isfinite(v[list(idx)]).any():
                    low = True
            self.entries[k] = v
            self.low_conf[k] = low
            if sig_tab is not None:
                emb = e.get("embodiment") if isinstance(e, Mapping) else None
                s = sig_tab.get(emb) if emb is not None else None
                sv = np.zeros(N_PARAMS, dtype=np.float64)
                for j in np.flatnonzero(np.isfinite(v)):
                    x = None if s is None or len(s) != N_PARAMS else s[j]
                    if x is None or not math.isfinite(float(x)) or float(x) < 0:
                        raise ValueError(
                            f"ctrl_params: jitter_sigma has no finite value >= 0 for entry "
                            f"{k!r} (embodiment {emb!r}) parameter {PARAMS[j]}"
                        )
                    sv[j] = float(x)
                self.entry_sigma[k] = sv
        self.n_low_confidence = 0
        self.n_given = 0
        self.n_masked = 0
        self.n_missing = 0
        self.n_jittered = 0

    def lookup(
        self, path: str, embodiment: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """(values [14], mask [14]) for G[20:34] of this episode, before the train-time masking."""
        vals, mask, _, _ = self._lookup(path, embodiment)
        return vals, mask

    def _lookup(
        self, path: str, embodiment: Optional[str]
    ) -> Tuple[np.ndarray, np.ndarray, bool, np.ndarray]:
        vals = np.zeros(2 * N_PARAMS, dtype=np.float64)
        mask = np.zeros(2 * N_PARAMS, dtype=bool)
        sig = np.zeros(2 * N_PARAMS, dtype=np.float64)
        low = False
        robot, month = robot_and_month(path)
        if robot is None or month is None:
            return vals, mask, low, sig
        for k, side in enumerate(("left", "right")):
            key = f"{robot}|{side}|{month}|{embodiment}" if embodiment else None
            if key is None or key not in self.entries:
                key = f"{robot}|{side}|{month}"
            z = self.entries.get(key)
            if z is None:
                continue
            low = low or self.low_conf[key]
            ok = np.isfinite(z)
            sl = slice(k * N_PARAMS, (k + 1) * N_PARAMS)
            vals[sl] = np.where(ok, z, 0.0)
            mask[sl] = ok
            if self.entry_sigma:
                sig[sl] = self.entry_sigma[key]
        return vals, mask, low, sig

    def show(self, path: str, anchor_frame: int) -> bool:
        if self.mode == "always":
            return True
        if self.mode == "never":
            return False
        key = f"{path}|{int(anchor_frame)}|ctrl_params|{self.seed}".encode("utf-8")
        return zlib.crc32(key) / 2.0**32 >= self.mask_prob

    def apply(
        self,
        out: Dict[str, Any],
        path: str,
        anchor_frame: int,
        embodiment: Optional[str] = None,
    ) -> None:
        """Write the parameters into a sample payload in place (G, G_mask, G_n)."""
        vals, mask, low, sig = self._lookup(path, embodiment)
        if not mask.any():
            self.n_missing += 1
            return
        if not self.show(path, anchor_frame):
            self.n_masked += 1
            return
        self.n_given += 1
        self.n_low_confidence += low
        if self.mode == "train" and self.jitter_scale > 0:
            slots = np.flatnonzero(mask & (sig > 0))
            if len(slots):
                vals = vals.copy()
                for d in slots:
                    x = vals[d] + self.jitter_scale * sig[d] * jitter_normal(
                        path, anchor_frame, self.seed, int(d)
                    )
                    vals[d] = min(1.0, max(-1.0, x))
                self.n_jittered += 1
        for k in ("G", "G_n"):
            g = np.array(out[k], dtype=np.float64, copy=True)
            g[G_CTRL_SLICE] = np.where(mask, vals, 0.0)
            out[k] = g
        gm = np.array(out["G_mask"], dtype=bool, copy=True)
        gm[G_CTRL_SLICE] = mask
        out["G_mask"] = gm


def check_table_sha256(path: str, expected: Optional[str], what: str) -> str:
    """Compute file sha256 and raise when ``expected`` is given and mismatches (>= 12 hex prefix allowed)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    got = h.hexdigest()
    if expected is not None and expected != "":
        exp = str(expected).strip().lower()
        if not re.fullmatch(r"[0-9a-f]{12,64}", exp):
            raise ValueError(
                f"{what}: table_sha256 must contain 12 to 64 hex characters"
            )
        if not got.startswith(exp):
            raise ValueError(
                f"{what}: sha256 mismatch for {path}: expected {exp}, got {got}"
            )
    return got


def parse_ctrl_params(cfg: Optional[Any]) -> Optional[CtrlParams]:
    if cfg is None or cfg is False:
        return None
    if not isinstance(cfg, Mapping):
        raise TypeError(f"ctrl_params must be a mapping, got {type(cfg).__name__}")
    extra = set(cfg) - _KEYS
    if extra:
        raise ValueError(
            f"ctrl_params: unknown keys {sorted(extra)} (allowed: {sorted(_KEYS)})"
        )
    if not bool(cfg.get("enabled", True)):
        return None
    path = cfg.get("table")
    if not path:
        raise ValueError("ctrl_params.table is required when enabled")
    check_table_sha256(path, cfg.get("table_sha256"), "ctrl_params")
    with open(path) as f:
        table = json.load(f)
    return CtrlParams(
        table,
        mode=str(cfg.get("mode", "train")),
        mask_prob=float(cfg.get("mask_prob", 0.5)),
        seed=int(cfg.get("seed", 0)),
        min_confidence=str(cfg.get("min_confidence", "low")),
        jitter_scale=float(cfg.get("jitter_scale", 0.0)),
    )
