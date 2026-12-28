"""Opt-in reader-side gripper fixes, all disabled by default (legacy values byte-for-byte).

``master_gripper_check``
    Some robot episodes (mostly EX001, 2026-03..06) store ``master_*_gripper`` at a 0-1 scale
    (= raw reading / 4.5) while ``follow_*_gripper`` keeps the raw scale. Each hand is judged on
    the whole episode (or teleop-only frames when ``teleop_only_on_takeover`` is enabled): hit
    when ``p99.5(master) <= master_max`` and either ``p99.5(follow) >= follow_min_max`` or the
    through-origin slope of master on follow over frames with ``follow > follow_open`` (at least
    ``min_moving_frames``) lies in ``slope_range``. A hit is rescaled by ``scale`` on embodiments
    in ``rescale_embodiments`` and masked (NaN) elsewhere (``action: auto``); ``action: mask`` /
    ``rescale`` force one behaviour. Optional ``skip_end_effectors`` skips end-effectors such as
    ``gripper-G`` whose native master range is ``[0, 1]``. An optional explicit ``list`` (JSONL
    ``{json_path|episode, hand, action: mask|rescale|keep}``) overrides the rule for the hands
    it names.

``umi_gripper_mask``
    Per-hand list (JSONL / JSONL.gz ``{json_path|episode, hand, action, new_zero?, ...}``) from the
    visual gripper screening. ``action: mask_gripper`` sets every gripper column of that hand to
    NaN (prediction, proprio, physical-dynamics S/R and history rows all read the same arrays; NaN
    is treated like the existing missing-value masks). ``action: rezero`` supplies ``new_zero`` as
    a zero point for that hand (see below).

``rd_gripper_zero_table``
    Per-hand zero points (JSONL ``{json_path|episode, hand, zero, method?, confidence?}``) that
    replace the first-frame rule of ``rd_gripper_zero_offset`` for the hands they list. Zero
    resolution per hand: zero table -> ``umi_gripper_mask`` rezero entry -> ``fallback``
    (``first_frame_rule``: the configured ``rd_gripper_zero_offset`` rule, if enabled;
    ``none``: no zero correction). The zero is subtracted and values below 0 are clipped to 0
    (squeezing), before ``rd_gripper_scale``; it runs after the raw-column time shifts
    (``rd_raw_lag_fix`` / ``timesync``), on both the JSON and the NPY sidecar paths.

``master_follow_actions``
    Per (episode, hand) rows of the master-follow study (JSONL / JSONL.gz ``{json_path, side, action, st, ed,
    params?}``), applied in file order: ``mask_master_arm`` / ``mask_master_gripper`` / ``mask_both_grippers``
    set NaN, ``invert_master_gripper`` computes ``4.5 - master``, ``rescale_master_gripper`` multiplies the master
    gripper by the row's ``factor`` (top level or ``params.factor``), ``mask_follow_gripper`` sets NaN on the
    frame intervals of ``frames`` or ``params.frame_ranges``; ``mask_follow_arm`` sets every ``follow_<side>_*``
    column of the hand (position, rotation, gripper, joints ...) to NaN on those intervals and must give them
    explicitly (follow stream gaps; it does not decide the master gripper); ``handled_by_rule`` / ``keep`` /
    ``review`` only count. Intervals are absolute ``[a, b)`` frames of the raw episode; rows without ``frames`` /
    ``frame_ranges`` act on the catalog entry ``[st, ed)`` (whole episode without ``st`` / ``ed``).

``robot_gripper_zero_table``
    Per (robot, side, channel, date range) closed-gripper zero points of the robot (non-UMI) follower
    gripper (JSON with ``rows`` / ``excluded_windows`` / ``family_nominal_open``, or the CSV).
    A row applies when the robot id and topic date (``/<5 digits>/<YYYYMMDD>`` in the episode path),
    side, channel, embodiment and end effector match, ``|zero| >= min_abs_zero`` and the confidence
    is at least ``min_confidence``; never inside an excluded window. ``mode: subtract`` computes
    ``clip(v - zero, clip_min)``; ``pinned_two_point`` computes ``clip((v - zero) * o / (o - zero), clip_min)``
    with ``o`` the row's nominal open reading. Episodes whose type is an rd (UMI) type are untouched.

Every table loader accepts an optional ``table_sha256`` that must match the file.

Table keys are mount independent: the last three components of the episode directory
(device or robot / topic / episode), so ``/mount_a/x2umi_data/...`` and
``/mount_b/x2umi_data/...`` spellings match.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from wall_x.inference.dual_head._dataset.common.episode_identity import logical_path
from wall_x.inference.dual_head._dataset.common.lru_memo import WorkerLRUMemo

logger = logging.getLogger(__name__)

HANDS = ("left", "right")
NON_UMI_ROBOT_TYPES = frozenset({"ex_normal", "x2_normal"})

_TAKEOVER_SPANS_MEMO: WorkerLRUMemo[str, Tuple[Tuple[int, int], ...]] = WorkerLRUMemo(
    max_items=4096
)


def episode_key(path: str) -> str:
    """Mount-independent key of an episode directory (or of the action JSON inside it)."""
    p = str(path).rstrip("/")
    if p.endswith(".json"):
        p = os.path.dirname(p)
    parts = [x for x in p.split("/") if x]
    return "/".join(parts[-3:])


def _open_lines(path: str):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


_HAND_STR = {h: h for h in HANDS}  # one shared str object per hand


def load_hand_table(
    path: str, what: str, field: Optional[str] = None
) -> Dict[Tuple[str, str], Any]:
    """``{(episode_key, hand): row}`` from a JSONL(.gz) table; later rows win.

    With ``field`` only ``row.get(field)`` is kept per hand (same keys in the same order), so a multi-million
    row table is never held as row dicts.
    """
    if not path:
        raise ValueError(f"{what}: path is required when enabled")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{what}: table not found: {path}")
    out: Dict[Tuple[str, str], Any] = {}
    for row in _open_lines(path):
        ep = row.get("json_path") or row.get("episode") or row.get("path")
        hand = row.get("hand")
        if not ep or hand not in HANDS:
            raise ValueError(
                f"{what}: row needs json_path/episode and hand in {HANDS}: {row}"
            )
        out[(episode_key(ep), _HAND_STR[hand])] = (
            row if field is None else row.get(field)
        )
    return out


def _check_keys(cfg: Mapping[str, Any], allowed: set, what: str) -> None:
    extra = set(cfg) - allowed
    if extra:
        raise ValueError(
            f"{what}: unknown keys {sorted(extra)} (allowed: {sorted(allowed)})"
        )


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


def _hand_of(key: str) -> Optional[str]:
    for h in HANDS:
        if f"_{h}_" in f"_{key}_":
            return h
    return None


def load_episode_model_spans(episode_path: str) -> Tuple[Tuple[int, int], ...]:
    """Read ``model_Segment`` spans ``[(st, ed), ...]`` from ``<episode_path>/instruction.json`` (worker-bounded LRU)."""
    if not episode_path:
        return ()

    def _read() -> Tuple[Tuple[int, int], ...]:
        instr_path = os.path.join(episode_path, "instruction.json")
        if not os.path.isfile(instr_path):
            return ()
        try:
            with open(instr_path, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return ()
        if not isinstance(doc, Mapping):
            return ()
        seg = doc.get("model_Segment")
        if not isinstance(seg, list):
            return ()
        spans: List[Tuple[int, int]] = []
        for item in seg:
            if not isinstance(item, Mapping):
                continue
            st = item.get("start_frame", item.get("st"))
            ed = item.get("end_frame", item.get("ed"))
            try:
                s_i, e_i = int(st), int(ed)
            except (TypeError, ValueError):
                continue
            if e_i >= s_i:
                spans.append((max(s_i, 0), e_i))
        return tuple(spans)

    return _TAKEOVER_SPANS_MEMO.get_or_load(str(episode_path), _read)


def episode_model_mask(episode: Any, n_frames: int) -> Optional[np.ndarray]:
    """Boolean mask of length ``n_frames`` marking takeover ``model_Segment`` frames (``None`` if none)."""
    if n_frames <= 0:
        return None
    raw_spans = getattr(episode, "model_spans", None)
    if raw_spans:
        spans = []
        for item in raw_spans:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                spans.append((max(int(item[0]), 0), int(item[1])))
        spans_t = tuple(spans)
    else:
        ep_path = getattr(episode, "path", None) or ""
        spans_t = load_episode_model_spans(str(ep_path))
    if not spans_t:
        return None
    mask = np.zeros(n_frames, dtype=bool)
    for st, ed in spans_t:
        # instruction.json end_frame is inclusive in takeover annotations; clamp safely to [0, n_frames)
        lo = max(0, int(st))
        hi = min(n_frames, int(ed) + 1)
        if hi > lo:
            mask[lo:hi] = True
    return mask if mask.any() else None


# ---------------------------------------------------------------- end-effector promotion table (A2)
@dataclass
class EndEffectorPromotionTable:
    """Machine -> earliest ``YYYYMMDD`` date from which blank ``end_effector_type`` promotes to ``target_ee``."""

    min_date_by_robot: Dict[str, str] = field(default_factory=dict)
    target_ee: str = "gripper-G"
    identity: Dict[str, Any] = field(default_factory=dict)


_EEP_KEYS = {"enabled", "path", "target_ee", "table_sha256"}


def parse_end_effector_promotions(
    cfg: Optional[Any],
) -> Optional[EndEffectorPromotionTable]:
    if cfg is None or cfg is False:
        return None
    if isinstance(cfg, str):
        cfg = {"enabled": True, "path": cfg}
    if not isinstance(cfg, Mapping):
        raise TypeError(
            f"end_effector_promotion_table must be a path or mapping, got {type(cfg).__name__}"
        )
    _check_keys(cfg, _EEP_KEYS, "end_effector_promotion_table")
    if not bool(cfg.get("enabled", True)):
        return None
    path = os.fspath(cfg.get("path") or "")
    if not path:
        raise ValueError("end_effector_promotion_table: path is required when enabled")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"end_effector_promotion_table: table not found: {path}"
        )
    sha = check_table_sha256(
        path, cfg.get("table_sha256"), "end_effector_promotion_table"
    )
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    machines = raw.get("machines", raw) if isinstance(raw, Mapping) else {}
    min_dates: Dict[str, str] = {}
    if isinstance(machines, Mapping):
        for rid, val in machines.items():
            d_str = None
            if isinstance(val, str):
                d_str = val.strip()
            elif isinstance(val, Mapping):
                d_raw = (
                    val.get("strict_min_gripper_g_date")
                    or val.get("min_date")
                    or val.get("start_date")
                )
                if d_raw is not None:
                    d_str = str(d_raw).strip()
            if d_str and len(d_str) == 8 and d_str.isdigit():
                min_dates[str(rid).strip()] = d_str
    target_ee = str(cfg.get("target_ee", "gripper-G")).strip() or "gripper-G"
    return EndEffectorPromotionTable(
        min_date_by_robot=min_dates,
        target_ee=target_ee,
        identity={
            "enabled": True,
            "path": path,
            "table_sha256": sha,
            "target_ee": target_ee,
        },
    )


def resolve_effective_end_effector(
    episode: Any, promo: Optional[EndEffectorPromotionTable]
) -> Optional[str]:
    """Return ``episode.end_effector_type`` or promote blank end-effector when ``promo`` matches."""
    raw_ee = getattr(episode, "end_effector_type", None)
    norm = _norm_ee(raw_ee)
    if norm or promo is None:
        return raw_ee
    robot, date = robot_and_date(logical_path(episode) or "")
    if robot is None or date is None:
        return raw_ee
    min_date = promo.min_date_by_robot.get(robot)
    if min_date is not None and date >= min_date:
        return promo.target_ee
    return raw_ee


# ---------------------------------------------------------------- master gripper 0-1 scale
@dataclass
class MasterGripperCheck:
    episode_types: frozenset = frozenset({"ex_normal", "x2_normal"})
    master_max: float = 1.001
    follow_min_max: float = 1.3
    slope_range: Tuple[float, float] = (0.12, 0.32)
    follow_open: float = 0.3
    min_moving_frames: int = 20
    action: str = "auto"
    scale: float = 4.5
    rescale_embodiments: frozenset = frozenset({"EX001"})
    skip_end_effectors: frozenset = frozenset()
    teleop_only_on_takeover: bool = False
    overrides: Dict[Tuple[str, str], str] = field(default_factory=dict)


_MGC_KEYS = {
    "enabled",
    "episode_types",
    "master_max",
    "follow_min_max",
    "slope_range",
    "follow_open",
    "min_moving_frames",
    "action",
    "scale",
    "rescale_embodiments",
    "skip_end_effectors",
    "teleop_only_on_takeover",
    "list",
}


def parse_master_gripper_check(cfg: Optional[Any]) -> Optional[MasterGripperCheck]:
    if cfg is None or cfg is False:
        return None
    if cfg is True:
        cfg = {}
    if not isinstance(cfg, Mapping):
        raise TypeError(
            f"master_gripper_check must be a bool or a mapping, got {type(cfg).__name__}"
        )
    _check_keys(cfg, _MGC_KEYS, "master_gripper_check")
    if not bool(cfg.get("enabled", True)):
        return None
    c = MasterGripperCheck()
    if "episode_types" in cfg:
        c.episode_types = frozenset(cfg["episode_types"])
    for k in ("master_max", "follow_min_max", "follow_open", "scale"):
        if k in cfg:
            setattr(c, k, float(cfg[k]))
    if "min_moving_frames" in cfg:
        c.min_moving_frames = int(cfg["min_moving_frames"])
    if "slope_range" in cfg:
        lo, hi = cfg["slope_range"]
        c.slope_range = (float(lo), float(hi))
    if "rescale_embodiments" in cfg:
        c.rescale_embodiments = frozenset(cfg["rescale_embodiments"] or [])
    if "skip_end_effectors" in cfg:
        c.skip_end_effectors = frozenset(
            _norm_ee(x) for x in (cfg["skip_end_effectors"] or []) if _norm_ee(x)
        )
    if "teleop_only_on_takeover" in cfg:
        c.teleop_only_on_takeover = bool(cfg["teleop_only_on_takeover"])
    c.action = str(cfg.get("action", "auto"))
    if c.action not in ("auto", "mask", "rescale"):
        raise ValueError("master_gripper_check.action must be auto | mask | rescale")
    if c.scale <= 0:
        raise ValueError("master_gripper_check.scale must be > 0")
    if cfg.get("list"):
        for k, row in load_hand_table(cfg["list"], "master_gripper_check.list").items():
            act = str(row.get("action", "mask"))
            if act not in ("mask", "rescale", "keep"):
                raise ValueError(
                    f"master_gripper_check.list: action must be mask | rescale | keep: {row}"
                )
            c.overrides[k] = act
    return c


def judge_master_hand(
    master: np.ndarray, follow: Optional[np.ndarray], c: MasterGripperCheck
) -> Dict[str, Any]:
    """Features and verdict for one hand (whole episode or teleop subset)."""
    m = np.asarray(master, dtype=np.float64).reshape(-1)
    out: Dict[str, Any] = {"hit": False}
    if not np.isfinite(m).any():
        return out
    mmax = float(np.nanpercentile(m, 99.5))
    out["master_p995"] = mmax
    if follow is None:
        return out
    f = np.asarray(follow, dtype=np.float64).reshape(-1)
    n = min(len(f), len(m))
    f, m = f[:n], m[:n]
    if not np.isfinite(f).any():
        return out
    fmax = float(np.nanpercentile(f, 99.5))
    out["follow_p995"] = fmax
    ok = np.isfinite(f) & np.isfinite(m) & (f > c.follow_open)
    k = None
    if int(ok.sum()) >= c.min_moving_frames:
        den = float((f[ok] ** 2).sum())
        if den > 0:
            k = float((m[ok] * f[ok]).sum() / den)
            out["slope"] = k
    if mmax <= c.master_max and (
        fmax >= c.follow_min_max
        or (k is not None and c.slope_range[0] <= k <= c.slope_range[1])
    ):
        out["hit"] = True
    return out


def apply_master_gripper_check(
    episode: Any,
    action_data: Dict[str, np.ndarray],
    c: MasterGripperCheck,
    skip_hands: Optional[set] = None,
    effective_end_effector: Optional[str] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """``skip_hands``: hands decided by the master_follow_actions list (the list takes precedence); a rule hit on
    such a hand is reported as ``{"overridden_by_list": True}`` and leaves the values alone.
    """
    info: Dict[str, Any] = {}
    if getattr(episode, "episode_type", None) not in c.episode_types:
        return action_data, info
    key = episode_key(logical_path(episode))
    emb = getattr(episode, "embodiment_type", None)
    ee = _norm_ee(
        effective_end_effector
        if effective_end_effector is not None
        else getattr(episode, "end_effector_type", None)
    )
    ee_skipped = bool(c.skip_end_effectors) and ee in c.skip_end_effectors
    teleop_mask: Optional[np.ndarray] = None
    checked_takeover = False

    for hand in HANDS:
        mk, fk = f"master_{hand}_gripper", f"follow_{hand}_gripper"
        src = action_data.get(mk)
        if src is None or src.size == 0:
            continue
        act = c.overrides.get((key, hand))
        if act is None and ee_skipped:
            continue

        f_src = action_data.get(fk)
        judge_m = src
        judge_f = f_src
        if c.teleop_only_on_takeover and act is None:
            n_len = int(np.asarray(src).reshape(-1).shape[0])
            if not checked_takeover:
                checked_takeover = True
                m_mask = episode_model_mask(episode, n_len)
                if m_mask is not None:
                    teleop_mask = ~m_mask
            if teleop_mask is not None:
                if int(teleop_mask.sum()) < c.min_moving_frames:
                    verdict: Dict[str, Any] = {
                        "hit": False,
                        "skipped": "takeover_insufficient_teleop",
                    }
                else:
                    m_flat = np.asarray(src).reshape(-1)[: len(teleop_mask)]
                    f_flat = (
                        np.asarray(f_src).reshape(-1)[: len(teleop_mask)]
                        if f_src is not None
                        else None
                    )
                    judge_m = m_flat[teleop_mask[: len(m_flat)]]
                    judge_f = (
                        f_flat[teleop_mask[: len(f_flat)]]
                        if f_flat is not None
                        else None
                    )
                    verdict = judge_master_hand(judge_m, judge_f, c)
            else:
                verdict = judge_master_hand(judge_m, judge_f, c)
        else:
            verdict = judge_master_hand(judge_m, judge_f, c)

        if skip_hands and hand in skip_hands:
            if verdict["hit"]:
                info[hand] = {**verdict, "overridden_by_list": True, "action": "list"}
            continue
        if act is None:
            if not verdict["hit"]:
                continue
            act = (
                c.action
                if c.action != "auto"
                else ("rescale" if emb in c.rescale_embodiments else "mask")
            )
            verdict["source"] = "rule"
        else:
            verdict["source"] = "list"
        if act == "keep":
            continue
        arr = np.array(src, copy=True)
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32)
        if act == "rescale":
            arr = arr * np.asarray(c.scale, dtype=arr.dtype)
        else:
            arr[...] = np.nan
        action_data[mk] = arr
        verdict["action"] = act
        info[hand] = verdict
    return action_data, info


# ---------------------------------------------------------------- UMI per-hand mask list
@dataclass
class UmiGripperMask:
    # None means any UMI / open-source UMI dataset type (all types except NON_UMI_ROBOT_TYPES).
    dataset_types: Optional[frozenset] = None
    entries: Dict[Tuple[str, str], Dict[str, Any]] = field(default_factory=dict)
    identity: Dict[str, Any] = field(default_factory=dict)

    def applies_to(self, episode_type: Optional[str]) -> bool:
        if self.dataset_types is not None:
            return episode_type in self.dataset_types
        return episode_type not in NON_UMI_ROBOT_TYPES

    def rezero(self, key: str, hand: str) -> Optional[float]:
        row = self.entries.get((key, hand))
        if row and row.get("action") == "rezero" and row.get("new_zero") is not None:
            return float(row["new_zero"])
        return None


_UGM_KEYS = {"enabled", "path", "dataset_types", "table_sha256"}


def parse_umi_gripper_mask(cfg: Optional[Any]) -> Optional[UmiGripperMask]:
    if cfg is None or cfg is False:
        return None
    if not isinstance(cfg, Mapping):
        raise TypeError(f"umi_gripper_mask must be a mapping, got {type(cfg).__name__}")
    _check_keys(cfg, _UGM_KEYS, "umi_gripper_mask")
    if not bool(cfg.get("enabled", True)):
        return None
    path = os.fspath(cfg.get("path") or "")
    if not path:
        raise ValueError("umi_gripper_mask: path is required when enabled")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"umi_gripper_mask: table not found: {path}")
    sha = check_table_sha256(path, cfg.get("table_sha256"), "umi_gripper_mask")
    c = UmiGripperMask()
    if "dataset_types" in cfg and cfg["dataset_types"] is not None:
        c.dataset_types = frozenset(cfg["dataset_types"])
    c.entries = load_hand_table(path, "umi_gripper_mask")
    for row in c.entries.values():
        act = row.get("action")
        if act not in ("mask_gripper", "rezero"):
            raise ValueError(
                f"umi_gripper_mask: action must be mask_gripper | rezero: {row}"
            )
        if act == "rezero":
            if row.get("new_zero") is None or not np.isfinite(float(row["new_zero"])):
                raise ValueError(f"umi_gripper_mask: new_zero must be finite: {row}")
    c.identity = {"enabled": True, "path": path, "table_sha256": sha}
    if c.dataset_types is not None:
        c.identity["dataset_types"] = sorted(c.dataset_types)
    return c


def apply_umi_gripper_mask(
    episode: Any,
    action_data: Dict[str, np.ndarray],
    c: UmiGripperMask,
    gripper_keys: Any,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    info: Dict[str, Any] = {}
    if not c.applies_to(getattr(episode, "episode_type", None)):
        return action_data, info
    key = episode_key(logical_path(episode))
    for hand in HANDS:
        row = c.entries.get((key, hand))
        if not row or row.get("action") != "mask_gripper":
            continue
        masked = []
        for k in gripper_keys:
            if (
                _hand_of(k) != hand
                or k not in action_data
                or action_data[k] is None
                or action_data[k].size == 0
            ):
                continue
            arr = np.array(action_data[k], copy=True)
            if not np.issubdtype(arr.dtype, np.floating):
                arr = arr.astype(np.float32)
            arr[...] = np.nan
            action_data[k] = arr
            masked.append(k)
        if masked:
            info[hand] = {
                "action": "mask_gripper",
                "keys": masked,
                "issue": row.get("issue"),
            }
    return action_data, info


# ---------------------------------------------------------------- per-hand zero table
@dataclass
class ZeroTable:
    fallback: str = "first_frame_rule"
    zeros: Dict[Tuple[str, str], float] = field(default_factory=dict)
    identity: Dict[str, Any] = field(default_factory=dict)


_ZT_KEYS = {"enabled", "path", "fallback", "table_sha256"}


def parse_zero_table(cfg: Optional[Any]) -> Optional[ZeroTable]:
    if cfg is None or cfg is False:
        return None
    if not isinstance(cfg, Mapping):
        raise TypeError(
            f"rd_gripper_zero_table must be a mapping, got {type(cfg).__name__}"
        )
    _check_keys(cfg, _ZT_KEYS, "rd_gripper_zero_table")
    if not bool(cfg.get("enabled", True)):
        return None
    c = ZeroTable(fallback=str(cfg.get("fallback", "first_frame_rule")))
    if c.fallback not in ("first_frame_rule", "none"):
        raise ValueError(
            "rd_gripper_zero_table.fallback must be first_frame_rule | none"
        )
    path = os.fspath(cfg.get("path") or "")
    if not path:
        raise ValueError("rd_gripper_zero_table: path is required when enabled")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"rd_gripper_zero_table: table not found: {path}")
    sha = check_table_sha256(path, cfg.get("table_sha256"), "rd_gripper_zero_table")
    for k, z in load_hand_table(path, "rd_gripper_zero_table", field="zero").items():
        if z is None or not np.isfinite(float(z)):
            raise ValueError(
                f"rd_gripper_zero_table: row needs a finite zero: {k} zero={z!r}"
            )
        c.zeros[k] = float(z)
    c.identity = {
        "enabled": True,
        "path": path,
        "table_sha256": sha,
        "fallback": c.fallback,
    }
    return c


def resolve_zero(
    key: str,
    hand: Optional[str],
    table: Optional[ZeroTable],
    mask: Optional[UmiGripperMask],
) -> Tuple[Optional[float], str]:
    """Zero for one hand: (value, source). ``value is None`` -> use ``source`` = first_frame_rule | none."""
    if hand is not None:
        if table is not None and (key, hand) in table.zeros:
            return table.zeros[(key, hand)], "table"
        if mask is not None:
            z = mask.rezero(key, hand)
            if z is not None:
                return z, "mask_rezero"
    if table is not None:
        return None, table.fallback
    return None, "first_frame_rule"


# ---------------------------------------------------------------- robot (non-UMI) gripper zero table
_ROBOT_DATE_RE = re.compile(r"/(\d{5})/(\d{8})")
_CONF_RANK = {"low": 0, "medium": 1, "high": 2}
_RGZ_KEYS = {
    "enabled",
    "path",
    "channels",
    "mode",
    "min_abs_zero",
    "min_confidence",
    "clip_min",
    "table_sha256",
    "skip_master_episode_types",
    "skip_master_embodiments",
    "end_effector_promotion_table",
}


@dataclass
class RobotGripperZero:
    channels: frozenset = frozenset({"follow"})
    mode: str = "subtract"
    clip_min: float = 0.0
    skip_master_episode_types: frozenset = frozenset()
    skip_master_embodiments: frozenset = frozenset()
    ee_promotions: Optional[EndEffectorPromotionTable] = None
    # (robot_id, side, channel) -> sorted [(start, end, zero, embodiment, end_effector, nominal_open)]
    rows: Dict[
        Tuple[str, str, str], List[Tuple[str, str, float, str, str, Optional[float]]]
    ] = field(default_factory=dict)
    excluded: Dict[str, List[Tuple[str, str]]] = field(default_factory=dict)
    n_rows_loaded: int = 0
    n_rows_used: int = 0
    identity: Dict[str, Any] = field(default_factory=dict)


def robot_and_date(path: str) -> Tuple[Optional[str], Optional[str]]:
    m = _ROBOT_DATE_RE.search(str(path))
    return (m.group(1), m.group(2)) if m else (None, None)


def _norm_ee(v: Any) -> str:
    return (
        ""
        if v is None or (isinstance(v, float) and not np.isfinite(v))
        else str(v).strip()
    )


def _load_robot_zero_rows(
    path: str,
) -> Tuple[List[Mapping[str, Any]], List[Mapping[str, Any]], Dict[str, float]]:
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return (
            list(d.get("rows", [])),
            list(d.get("excluded_windows", [])),
            dict(d.get("family_nominal_open", {})),
        )
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f)), [], {}


def parse_robot_gripper_zero(cfg: Optional[Any]) -> Optional[RobotGripperZero]:
    if cfg is None or cfg is False:
        return None
    if not isinstance(cfg, Mapping):
        raise TypeError(
            f"robot_gripper_zero_table must be a mapping, got {type(cfg).__name__}"
        )
    _check_keys(cfg, _RGZ_KEYS, "robot_gripper_zero_table")
    if not bool(cfg.get("enabled", True)):
        return None
    path = os.fspath(cfg.get("path") or "")
    if not path:
        raise ValueError("robot_gripper_zero_table: path is required when enabled")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"robot_gripper_zero_table: table not found: {path}")
    sha = check_table_sha256(path, cfg.get("table_sha256"), "robot_gripper_zero_table")
    channels = frozenset(cfg.get("channels", ["follow"]))
    if not channels or not channels <= {"follow", "master"}:
        raise ValueError(
            "robot_gripper_zero_table.channels must be a non-empty subset of [follow, master]"
        )
    mode = str(cfg.get("mode", "subtract"))
    if mode not in ("subtract", "pinned_two_point"):
        raise ValueError(
            "robot_gripper_zero_table.mode must be subtract | pinned_two_point"
        )
    min_abs = float(cfg.get("min_abs_zero", 0.02))
    min_conf = str(cfg.get("min_confidence", "medium"))
    if min_conf not in _CONF_RANK:
        raise ValueError(
            f"robot_gripper_zero_table.min_confidence must be one of {sorted(_CONF_RANK)}"
        )
    skip_ep_types = frozenset(
        str(x) for x in (cfg.get("skip_master_episode_types") or [])
    )
    skip_embs = frozenset(str(x) for x in (cfg.get("skip_master_embodiments") or []))
    ee_promo = parse_end_effector_promotions(cfg.get("end_effector_promotion_table"))
    c = RobotGripperZero(
        channels=channels,
        mode=mode,
        clip_min=float(cfg.get("clip_min", 0.0)),
        skip_master_episode_types=skip_ep_types,
        skip_master_embodiments=skip_embs,
        ee_promotions=ee_promo,
        identity={
            "enabled": True,
            "path": path,
            "table_sha256": sha,
            "mode": mode,
            "channels": sorted(channels),
        },
    )
    rows, excl, fam = _load_robot_zero_rows(path)
    for r in rows:
        try:
            rid, side, ch = (
                str(r["robot_id"]),
                str(r["side"]),
                str(r.get("channel", "follow")),
            )
            start, end, zero = (
                str(r["start_date"]),
                str(r["end_date"]),
                float(r["zero"]),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"robot_gripper_zero_table: bad row {r}: {e}") from None
        if (
            side not in HANDS
            or not (len(start) == 8 and len(end) == 8 and start <= end)
            or not np.isfinite(zero)
        ):
            raise ValueError(f"robot_gripper_zero_table: bad row {r}")
        c.n_rows_loaded += 1
        if ch not in channels or abs(zero) < min_abs:
            continue
        if _CONF_RANK.get(str(r.get("confidence", "high")), 0) < _CONF_RANK[min_conf]:
            continue
        emb = str(r.get("embodiment") or "")
        o = r.get("nominal_open")
        o = (
            float(o)
            if o not in (None, "")
            else fam.get(f"{emb}|{r.get('family', 'hi')}")
        )
        if mode == "pinned_two_point" and (
            o is None or not np.isfinite(o) or o <= zero
        ):
            raise ValueError(
                f"robot_gripper_zero_table: pinned_two_point needs nominal_open > zero: {r}"
            )
        c.rows.setdefault((rid, side, ch), []).append(
            (start, end, zero, emb, _norm_ee(r.get("end_effector")), o)
        )
        c.n_rows_used += 1
    for k, v in c.rows.items():
        v.sort()
        by_tool: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
        for s0, e0, _z, emb, ee, _o in v:
            by_tool.setdefault((emb, ee), []).append((s0, e0))
        for tool, spans in by_tool.items():
            for (s0, e0), (s1, e1) in zip(spans, spans[1:]):
                if s1 <= e0:
                    raise ValueError(
                        f"robot_gripper_zero_table: overlapping intervals for {k} {tool}: "
                        f"{s0}-{e0} / {s1}-{e1}"
                    )
    for w in excl:
        c.excluded.setdefault(str(w["robot_id"]), []).append(
            (str(w["start_date"]), str(w["end_date"]))
        )
    return c


def lookup_robot_zero(
    c: RobotGripperZero,
    robot: str,
    date: str,
    side: str,
    channel: str,
    emb: str,
    ee: str,
) -> Optional[Tuple[float, Optional[float]]]:
    for s0, e0 in c.excluded.get(robot, ()):
        if s0 <= date <= e0:
            return None
    for s0, e0, z, remb, ree, o in c.rows.get((robot, side, channel), ()):
        if s0 <= date <= e0 and remb == emb and ree == ee:
            return z, o
    return None


def apply_robot_gripper_zero(
    episode: Any,
    action_data: Dict[str, np.ndarray],
    c: RobotGripperZero,
    rd_types: Any,
    skip_master_hands: Optional[set] = None,
    effective_end_effector: Optional[str] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Subtract the table zero from robot gripper columns (copies; NaN stays NaN). ``info`` maps
    ``"<channel>_<hand>"`` -> ``{zero, mode}``; ``{"miss": reason}`` when the episode cannot be keyed.
    """
    info: Dict[str, Any] = {}
    etype = getattr(episode, "episode_type", None)
    if etype in rd_types:
        return action_data, info
    robot, date = robot_and_date(logical_path(episode) or "")
    if robot is None:
        return action_data, {"miss": "no_robot_date"}
    emb = str(getattr(episode, "embodiment_type", None) or "")
    if effective_end_effector is None and c.ee_promotions is not None:
        effective_end_effector = resolve_effective_end_effector(
            episode, c.ee_promotions
        )
    ee = _norm_ee(
        effective_end_effector
        if effective_end_effector is not None
        else getattr(episode, "end_effector_type", None)
    )
    skip_master_all = (etype in c.skip_master_episode_types) or (
        emb in c.skip_master_embodiments
    )
    for ch in sorted(c.channels):
        if ch == "master" and skip_master_all:
            continue
        for hand in HANDS:
            if ch == "master" and skip_master_hands and hand in skip_master_hands:
                continue
            k = f"{ch}_{hand}_gripper"
            src = action_data.get(k)
            if src is None or src.size == 0:
                continue
            hit = lookup_robot_zero(c, robot, date, hand, ch, emb, ee)
            if hit is None:
                continue
            z, o = hit
            arr = np.array(src, copy=True)
            if not np.issubdtype(arr.dtype, np.floating):
                arr = arr.astype(np.float32)
            zz = np.asarray(z, dtype=arr.dtype)
            if c.mode == "subtract":
                arr = arr - zz
            else:
                oo = np.asarray(o, dtype=arr.dtype)
                arr = (arr - zz) * (oo / (oo - zz))
            arr = np.clip(arr, np.asarray(c.clip_min, dtype=arr.dtype), None)
            action_data[k] = arr
            info[f"{ch}_{hand}"] = {"zero": float(z), "mode": c.mode}
    return action_data, info


# ---------------------------------------------------------------- master-follow anomaly actions
MFA_ACTIONS = (
    "mask_master_arm",
    "mask_master_gripper",
    "invert_master_gripper",
    "rescale_master_gripper",
    "mask_follow_gripper",
    "mask_follow_arm",
    "mask_both_grippers",
    "handled_by_rule",
    "keep",
    "review",
)
MFA_NEED_FRAMES = ("mask_follow_gripper", "mask_follow_arm")
MFA_NOOP = ("handled_by_rule", "keep", "review")
# list actions that decide the master gripper of a hand: master_gripper_check is skipped for that hand
MFA_OVERRIDES_RULE = (
    "mask_master_arm",
    "mask_master_gripper",
    "invert_master_gripper",
    "rescale_master_gripper",
    "mask_both_grippers",
    "keep",
)
# list actions that actually modify or mask master gripper values (robot_gripper_zero skips master on these)
MFA_MODIFIES_MASTER_GRIPPER = (
    "mask_master_arm",
    "mask_master_gripper",
    "invert_master_gripper",
    "rescale_master_gripper",
    "mask_both_grippers",
)
INVERT_MAX = 4.5
_MFA_ROW_FIELDS = (
    "action",
    "category",
    "invert_max",
)  # row fields the apply step reads


@dataclass
class MasterFollowActions:
    """Per-arm actions from the master-follow study (JSONL / JSONL.gz rows ``{json_path, side|hand, category,
    action, factor?, invert_max?, frames?: [[st, ed], ...], evidence?}``; the legacy ``st`` / ``ed`` pair is read
    as one interval). Keys: the last three components of the episode directory + side.

    ``mask_master_arm``         every ``master_<side>_*`` column -> NaN (main-head master targets, PD R / M,
                                history commands)
    ``mask_master_gripper``     ``master_<side>_gripper`` -> NaN
    ``invert_master_gripper``   ``master_<side>_gripper`` -> ``invert_max - value`` (VR polarity; default 4.5)
    ``rescale_master_gripper``  ``master_<side>_gripper`` -> ``value * factor``
    ``mask_follow_gripper``     ``follow_<side>_gripper`` -> NaN on the given frames only (frozen follow reading;
                                observation gripper and PD S gripper; the master is untouched)
    ``mask_both_grippers``      master and follow gripper of that side -> NaN (poses kept)
    ``handled_by_rule`` / ``keep`` / ``review``  no change (counted)

    ``frames`` are half-open intervals on the episode's raw frame axis (the catalog frame index); without frames an
    action covers the whole episode (``mask_follow_gripper`` requires frames). Robot time shifts (timesync on the
    old camera link) run after this step and carry the NaN with them, widening an interval by at most one frame on
    its leading side; load-time shifts that already ran (UMI lag fix / UMI timesync) move the intervals by their
    shift range. A list action that decides the master gripper takes precedence over ``master_gripper_check`` for
    that hand (``MFA_OVERRIDES_RULE``)."""

    entries: Dict[Tuple[str, str], list] = field(default_factory=dict)
    bimanual_active_union_ptp_m: Optional[float] = None
    identity: Dict[str, Any] = field(default_factory=dict)


_MFA_KEYS = {"enabled", "path", "table_sha256", "bimanual_active_union_ptp_m"}


def _row_param(row: Mapping[str, Any], name: str) -> Any:
    """``row[name]``, else ``row["params"][name]`` (the full-scan list keeps per-row parameters under ``params``)."""
    v = row.get(name)
    if v is None and isinstance(row.get("params"), Mapping):
        v = row["params"].get(name)
    return v


def _row_intervals(row: Mapping[str, Any]) -> Optional[list]:
    """Absolute frame intervals: ``frames``, else ``params.frame_ranges``, else the catalog entry ``[st, ed)``."""
    fr = row.get("frames")
    if fr is None:
        fr = _row_param(row, "frame_ranges")
    if fr is None and row.get("st") is not None and row.get("ed") is not None:
        fr = [[row["st"], row["ed"]]]
    if fr is None:
        return None
    out = []
    for iv in fr:
        a, b = int(iv[0]), int(iv[1])
        if b <= a:
            raise ValueError(
                f"master_follow_actions: empty or reversed interval {iv} in {row}"
            )
        out.append((a, b))
    return out


def parse_master_follow_actions(cfg: Optional[Any]) -> Optional[MasterFollowActions]:
    if cfg is None or cfg is False:
        return None
    if not isinstance(cfg, Mapping):
        raise TypeError(
            f"master_follow_actions must be a mapping, got {type(cfg).__name__}"
        )
    _check_keys(cfg, _MFA_KEYS, "master_follow_actions")
    if not bool(cfg.get("enabled", True)):
        return None
    path = os.fspath(cfg.get("path") or "")
    if not path:
        raise ValueError("master_follow_actions: path is required when enabled")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"master_follow_actions: table not found: {path}")
    sha = check_table_sha256(path, cfg.get("table_sha256"), "master_follow_actions")
    ptp_raw = cfg.get("bimanual_active_union_ptp_m")
    ptp_m = float(ptp_raw) if ptp_raw is not None and ptp_raw is not False else None
    if ptp_m is not None and (not np.isfinite(ptp_m) or ptp_m <= 0):
        raise ValueError(
            "master_follow_actions.bimanual_active_union_ptp_m must be finite and > 0"
        )
    c = MasterFollowActions(
        bimanual_active_union_ptp_m=ptp_m,
        identity={"enabled": True, "path": path, "table_sha256": sha},
    )
    for row in _open_lines(path):
        ep = row.get("json_path") or row.get("episode") or row.get("path")
        hand = row.get("side") or row.get("hand")
        act = row.get("action")
        if not ep or hand not in HANDS or act not in MFA_ACTIONS:
            raise ValueError(
                f"master_follow_actions: row needs json_path, side in {HANDS} and action in "
                f"{MFA_ACTIONS}: {row}"
            )
        iv = _row_intervals(row)
        if act == "mask_follow_gripper" and not iv:
            raise ValueError(
                f"master_follow_actions: mask_follow_gripper needs frames: {row}"
            )
        if (
            act == "mask_follow_arm"
            and row.get("frames") is None
            and _row_param(row, "frame_ranges") is None
        ):
            # never the whole catalog entry by accident: the frames must be given explicitly
            raise ValueError(
                f"master_follow_actions: mask_follow_arm needs frames (or params.frame_ranges): {row}"
            )
        factor = None
        if act == "rescale_master_gripper":
            f = _row_param(row, "factor")
            if f is None or not np.isfinite(float(f)) or float(f) <= 0:
                raise ValueError(
                    f"master_follow_actions: rescale_master_gripper needs a factor > 0: {row}"
                )
            factor = float(f)
        kept = {
            k: row[k] for k in _MFA_ROW_FIELDS if k in row
        }  # evidence etc. are not needed at run time
        c.entries.setdefault((episode_key(ep), _HAND_STR[hand]), []).append(
            dict(kept, _iv=iv, _factor=factor)
        )
    return c


def master_follow_rule_overrides(episode: Any, c: Optional[MasterFollowActions]) -> set:
    """Hands of this episode whose master gripper the list decides (``master_gripper_check`` skips them)."""
    if c is None:
        return set()
    key = episode_key(logical_path(episode))
    return {
        h
        for h in HANDS
        if any(r["action"] in MFA_OVERRIDES_RULE for r in c.entries.get((key, h), ()))
    }


def master_follow_modified_master_hands(
    episode: Any, c: Optional[MasterFollowActions]
) -> set:
    """Hands whose master gripper values were modified or masked by ``master_follow_actions``."""
    if c is None:
        return set()
    key = episode_key(logical_path(episode))
    return {
        h
        for h in HANDS
        if any(
            r["action"] in MFA_MODIFIES_MASTER_GRIPPER
            for r in c.entries.get((key, h), ())
        )
    }


def _rows_mask(n: int, intervals: Optional[list], shift: Tuple[int, int]) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    if intervals is None:
        m[:] = True
        return m
    lo, hi = shift
    for a, b in intervals:
        a, b = max(a + lo, 0), min(b + hi, n)
        if b > a:
            m[a:b] = True
    return m


def _is_active_follow_arm(arr: Optional[np.ndarray], ptp_thr: float) -> bool:
    if arr is None or getattr(arr, "size", 0) == 0:
        return False
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    finite_rows = np.isfinite(a).all(axis=1)
    if int(finite_rows.sum()) < 10:
        return False
    valid = a[finite_rows]
    ptp = float(np.max(np.ptp(valid, axis=0)))
    return ptp > ptp_thr


def apply_master_follow_actions(
    episode: Any,
    action_data: Dict[str, np.ndarray],
    c: MasterFollowActions,
    load_shift: Tuple[int, int] = (0, 0),
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Apply the list rows of this episode in file order; ``load_shift`` = (floor of the smallest, ceil of the
    largest) frame shift already applied to the columns at load time (0, 0 for robots).
    """
    info: Dict[str, Any] = {}
    key = episode_key(logical_path(episode))
    masked_master_arm = False
    for hand in HANDS:
        rows = c.entries.get((key, hand))
        if not rows:
            continue
        done = []
        for row in rows:
            act = row["action"]
            if act in MFA_NOOP:
                done.append({"action": act})
                continue
            if act == "mask_master_arm":
                keys = [
                    k
                    for k in action_data
                    if k.startswith("master_") and _hand_of(k) == hand
                ]
                masked_master_arm = True
            elif act in (
                "mask_master_gripper",
                "invert_master_gripper",
                "rescale_master_gripper",
            ):
                keys = [
                    k
                    for k in action_data
                    if k.startswith("master_")
                    and _hand_of(k) == hand
                    and "gripper" in k
                ]
            elif act == "mask_follow_gripper":
                keys = [
                    k
                    for k in action_data
                    if k.startswith("follow_")
                    and _hand_of(k) == hand
                    and "gripper" in k
                ]
            elif act == "mask_follow_arm":
                keys = [
                    k
                    for k in action_data
                    if k.startswith("follow_") and _hand_of(k) == hand
                ]
            else:  # mask_both_grippers
                keys = [
                    k
                    for k in action_data
                    if k.startswith(("master_", "follow_"))
                    and _hand_of(k) == hand
                    and "gripper" in k
                ]
            touched = []
            for k in keys:
                v = action_data[k]
                if v is None or getattr(v, "size", 0) == 0:
                    continue
                arr = np.array(v, copy=True)
                if not np.issubdtype(arr.dtype, np.floating):
                    arr = arr.astype(np.float32)
                rows_m = _rows_mask(arr.shape[0], row["_iv"], load_shift)
                if act == "invert_master_gripper":
                    vmax = float(row.get("invert_max", INVERT_MAX))
                    arr[rows_m] = np.asarray(vmax, dtype=arr.dtype) - arr[rows_m]
                elif act == "rescale_master_gripper":
                    arr[rows_m] = arr[rows_m] * np.asarray(
                        row["_factor"], dtype=arr.dtype
                    )
                else:
                    arr[rows_m] = np.nan
                action_data[k] = arr
                touched.append(k)
            done.append(
                {
                    "action": act,
                    "keys": touched,
                    "category": row.get("category"),
                    **({"frames": row["_iv"]} if row["_iv"] is not None else {}),
                }
            )
        if done:
            info[hand] = done

    # Optional A5 active-bimanual master pose mask union: when one hand's master arm is masked on an
    # active bimanual trajectory, mask the corresponding frames of the other hand's master EEF pose too
    # so the main head never learns half-masked bimanual wrist motion.
    if masked_master_arm and c.bimanual_active_union_ptp_m is not None:
        fl_pos = action_data.get("follow_left_ee_cartesian_pos")
        fr_pos = action_data.get("follow_right_ee_cartesian_pos")
        if _is_active_follow_arm(
            fl_pos, c.bimanual_active_union_ptp_m
        ) and _is_active_follow_arm(fr_pos, c.bimanual_active_union_ptp_m):
            pose_keys = [
                k
                for k in action_data
                if k.startswith(("master_left_ee_", "master_right_ee_"))
                and ("cartesian_pos" in k or "rotation" in k)
                and action_data[k] is not None
                and getattr(action_data[k], "size", 0) > 0
            ]
            if pose_keys:
                n_min = min(int(np.asarray(action_data[k]).shape[0]) for k in pose_keys)
                if n_min > 0:
                    union_bad = np.zeros(n_min, dtype=bool)
                    for k in pose_keys:
                        arr_k = np.asarray(action_data[k])[:n_min].reshape(n_min, -1)
                        union_bad |= ~np.isfinite(arr_k).all(axis=1)
                    if union_bad.any():
                        for k in pose_keys:
                            arr_k = np.array(action_data[k], copy=True)
                            if not np.issubdtype(arr_k.dtype, np.floating):
                                arr_k = arr_k.astype(np.float32)
                            arr_k[:n_min][union_bad] = np.nan
                            action_data[k] = arr_k
                        info["bimanual_active_union"] = int(union_bad.sum())
    return action_data, info


def load_shift_range(lag_info: Optional[Mapping[str, Any]]) -> Tuple[int, int]:
    """(floor min, ceil max) of the frame shifts applied at load time (UMI lag fix / UMI timesync)."""
    import math

    if not lag_info or not lag_info.get("applied"):
        return 0, 0
    if lag_info.get("shift_frames"):
        vals = [
            float(v[0] if isinstance(v, (list, tuple)) else v)
            for v in lag_info["shift_frames"].values()
        ]
        return int(math.floor(min(vals))), int(math.ceil(max(vals)))
    lag = lag_info.get("lag")
    if lag is not None:
        return int(lag), int(lag)
    return 0, 0
