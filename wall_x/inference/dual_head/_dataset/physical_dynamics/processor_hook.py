"""ActionProcessor hook: build per-sample Physical Dynamics (or legacy Cerebellum) payloads.

Supports consolidated ``physical_dynamics`` configuration (including nested ``normalizer: {...}``
fields, multi-file stats overlays, ``exclude_master_stats_dataset_types``, ``ctrl_params``,
``g_keep_dims_by_dataset``) while maintaining 100% compatibility with legacy ``cerebellum`` configs.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from collections import OrderedDict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from wall_x.inference.dual_head._dataset.physical_dynamics.blocks import (
    PhysicalDynamicsBlockConfig,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.codec import R_REPRS
from wall_x.inference.dual_head._dataset.physical_dynamics.context_state import (
    normalize_g_keep_dims_by_dataset,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.ctrl_params import (
    parse_ctrl_params,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.normalizer import (
    M_SCALE_MODES,
    MasterNormalizer,
    MasterStatsNormalizer,
    PhysicalDynamicsNormalizer,
    has_flat_m_keys,
    has_flat_s_keys,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.outliers import (
    GuardMonitor,
    guard_config,
    mirror_masks,
    outlier_config,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.pipeline import (
    block_config_from_dict,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.tail import (
    tail_config,
)

logger = logging.getLogger(__name__)
DEFAULT_POSE_CMD_KEYS = {
    "left": "left_arm_cartesian_controller_pose_cmd",
    "right": "right_arm_cartesian_controller_pose_cmd",
}


def _env_first(*names: str, default: str = "") -> str:
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    return default


def _merge_dataset_tables(dst: Dict[str, Any], src: Mapping[str, Any]) -> None:
    for dt, val in src.items():
        if isinstance(val, (str, os.PathLike)):
            with open(val) as f:
                loaded = json.load(f)
            val = (
                loaded[dt]
                if isinstance(loaded, Mapping)
                and dt in loaded
                and isinstance(loaded[dt], Mapping)
                else loaded
            )
        if isinstance(dst.get(dt), dict) and isinstance(val, Mapping):
            dst_dt = dst[dt]
            for k, sub in val.items():
                if isinstance(dst_dt.get(k), dict) and isinstance(sub, Mapping):
                    dst_dt[k] = {**dst_dt[k], **copy.deepcopy(dict(sub))}
                else:
                    dst_dt[k] = copy.deepcopy(sub)
        else:
            dst[dt] = copy.deepcopy(val)


def _load_merged_json_tables(
    primary: Optional[Union[str, Sequence[str]]],
    extra_files: Optional[Sequence[str]] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    paths: List[str] = []
    if isinstance(primary, str) and primary:
        paths.append(primary)
    elif isinstance(primary, (list, tuple)):
        paths.extend((str(p) for p in primary if p))
    if extra_files:
        paths.extend((str(p) for p in extra_files if p))
    if not paths and (not overrides):
        return None
    merged: Dict[str, Any] = {}
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        _merge_dataset_tables(merged, data)
    if overrides:
        _merge_dataset_tables(merged, overrides)
    return merged


def master_stats_config(cfg: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Resolved ``master_stats`` block (r_repr master only), or None when absent / disabled."""
    if not cfg or not cfg.get("enabled", False):
        env_path = _env_first(
            "X2_PHYSICAL_DYNAMICS_MASTER_STATS_PATH",
            "X2_PD_MASTER_STATS_PATH",
            "X2_CEREBELLUM_MASTER_STATS_PATH",
        )
        if not env_path:
            return None
        env_mode = _env_first(
            "X2_PHYSICAL_DYNAMICS_MASTER_STATS_MODE",
            "X2_PD_MASTER_STATS_MODE",
            "X2_CEREBELLUM_MASTER_STATS_MODE",
            default="own",
        )
        if env_mode not in M_SCALE_MODES:
            raise ValueError(
                f"master_stats mode must be one of {M_SCALE_MODES}, got {env_mode!r}"
            )
        env_pose_raw = _env_first(
            "X2_PHYSICAL_DYNAMICS_MASTER_STATS_POSE_ONLY",
            "X2_PD_MASTER_STATS_POSE_ONLY",
            "X2_CEREBELLUM_MASTER_STATS_POSE_ONLY",
            default="1",
        )
        env_pose_only = env_pose_raw not in ("0", "false", "False")
        return {
            "path": env_path,
            "paths": [env_path],
            "overrides": None,
            "exclude_dataset_types": frozenset(),
            "mode": env_mode,
            "pose_only": env_pose_only,
        }
    allowed = {
        "enabled",
        "path",
        "paths",
        "overrides",
        "exclude_dataset_types",
        "mode",
        "pose_only",
    }
    unknown = set(cfg) - allowed
    if unknown:
        raise ValueError(f"master_stats: unknown keys {sorted(unknown)}")
    mode = str(cfg.get("mode", "own"))
    if mode not in M_SCALE_MODES:
        raise ValueError(
            f"master_stats.mode must be one of {M_SCALE_MODES}, got {mode!r}"
        )
    paths: List[str] = []
    if cfg.get("path"):
        paths.append(str(cfg["path"]))
    if cfg.get("paths"):
        paths.extend((str(p) for p in cfg["paths"] if p))
    if not paths and (not cfg.get("overrides")):
        raise ValueError("master_stats.path (or paths) is required")
    return {
        "path": paths[0] if paths else None,
        "paths": paths,
        "overrides": cfg.get("overrides"),
        "exclude_dataset_types": frozenset(
            (str(x) for x in cfg.get("exclude_dataset_types") or ())
        ),
        "mode": mode,
        "pose_only": bool(cfg.get("pose_only", True)),
    }


class PhysicalDynamicsSampler:
    """Holds Physical Dynamics (or legacy Cerebellum) config, statistics and bounded per-episode caches."""

    def __init__(
        self,
        config: Mapping[str, Any],
        default_propri_stats: Optional[Any] = None,
        action_masks: Optional[Mapping[str, Any]] = None,
    ):
        self.config = dict(config)
        norm_sub = dict(self.config.get("normalizer") or {})
        self.g_keep_dims_by_dataset = normalize_g_keep_dims_by_dataset(
            self.config.get("g_keep_dims_by_dataset")
        )
        self.block_cfg: PhysicalDynamicsBlockConfig = block_config_from_dict(
            self.config.get("blocks"), top_level=self.config
        )
        self.floors = dict(
            self.config.get("norm_floor")
            or self.config.get("floors")
            or norm_sub.get("norm_floor")
            or norm_sub.get("floors")
            or {}
        )
        self.grip_repr = str(self.config.get("grip_repr", "delta"))
        self.r_repr = str(self.config.get("r_repr", "residual"))
        if self.r_repr not in R_REPRS:
            raise ValueError(f"r_repr must be one of {R_REPRS}, got {self.r_repr!r}")
        self.history = str(
            self.config.get(
                "history_stats", norm_sub.get("history_stats", "independent")
            )
        )
        self.pose_cmd_keys = dict(self.config.get("pose_cmd_keys") or {})
        guc = self.config.get("grip_unit_check", {"enabled": True})
        self.grip_unit_check = dict(guc) if guc and guc.get("enabled", True) else None
        self._grip_off_cache: "OrderedDict[str, Dict[str, bool]]" = OrderedDict()
        self.tail_cfg = tail_config(self.config.get("tail"))
        self._tail_stats = _load_merged_json_tables(
            (
                (self.config.get("tail") or {}).get("stats_path")
                if self.tail_cfg
                else None
            ),
            (
                (self.config.get("tail") or {}).get("stats_files")
                if self.tail_cfg
                else None
            ),
        )
        propri_primary = (
            self.config.get("propri_stats_path")
            or norm_sub.get("propri_stats_path")
            or default_propri_stats
        )
        propri_extra = self.config.get("propri_stats_files") or norm_sub.get(
            "propri_stats_files"
        )
        propri_overrides = self.config.get("propri_stats_overrides") or norm_sub.get(
            "propri_stats_overrides"
        )
        self._propri = _load_merged_json_tables(
            propri_primary, propri_extra, propri_overrides
        )
        self.propri_by_end_effector = bool(
            self.config.get(
                "propri_by_end_effector", norm_sub.get("propri_by_end_effector", False)
            )
        )
        env_zc = _env_first(
            "X2_PHYSICAL_DYNAMICS_ZERO_CENTER_SMOOTH",
            "X2_PD_ZERO_CENTER_SMOOTH",
            "X2_CEREBELLUM_ZERO_CENTER_SMOOTH",
        )
        if "zero_center_smooth" in self.config:
            self.zero_center_smooth = bool(self.config["zero_center_smooth"])
        elif "zero_center_smooth" in norm_sub:
            self.zero_center_smooth = bool(norm_sub["zero_center_smooth"])
        else:
            self.zero_center_smooth = env_zc not in ("", "0", "false", "False")
        env_sp = _env_first(
            "X2_PHYSICAL_DYNAMICS_SMOOTH_PASSES",
            "X2_PD_SMOOTH_PASSES",
            "X2_CEREBELLUM_SMOOTH_PASSES",
            default="8",
        )
        if "smooth_passes" in self.config:
            self.smooth_passes = int(self.config["smooth_passes"])
        elif "smooth_passes" in norm_sub:
            self.smooth_passes = int(norm_sub["smooth_passes"])
        else:
            self.smooth_passes = int(env_sp)
        self.use_model_segments = bool(self.config.get("model_segments", True))
        self.raw_payload = bool(self.config.get("raw_payload", False))
        ra = self.config.get("history_rest_aug") or {}
        self.rest_aug_prob = float(ra.get("prob", 0.0))
        self.rest_aug_seed = int(ra.get("seed", 0))
        self.rest_aug_max_scale = float(ra.get("max_scale", 0.0))
        if not 0.0 <= self.rest_aug_prob <= 1.0:
            raise ValueError(
                f"history_rest_aug.prob must be in [0, 1], got {self.rest_aug_prob}"
            )
        if not 0.0 <= self.rest_aug_max_scale <= 1.0:
            raise ValueError(
                f"history_rest_aug.max_scale must be in [0, 1], got {self.rest_aug_max_scale}"
            )
        if self.rest_aug_prob > 0 and self.r_repr != "master":
            raise ValueError("history_rest_aug needs r_repr master")
        self.n_rest_aug = 0
        self.ctrl_params = parse_ctrl_params(self.config.get("ctrl_params"))
        stats_primary = self.config.get("stats_file") or norm_sub.get("stats_file")
        stats_extra = self.config.get("stats_files") or norm_sub.get("stats_files")
        stats_overrides = self.config.get("stats_overrides") or norm_sub.get(
            "stats_overrides"
        )
        if not stats_primary and (not stats_extra) and (not stats_overrides):
            stats_primary = (
                _env_first(
                    "X2_PHYSICAL_DYNAMICS_STATS_FILE",
                    "X2_PD_STATS_FILE",
                    "X2_CEREBELLUM_STATS_FILE",
                )
                or None
            )
        loaded_stats = _load_merged_json_tables(
            stats_primary, stats_extra, stats_overrides
        )
        self._stats: Dict[str, Any] = loaded_stats or {}
        if loaded_stats is not None:
            for _dt_v in self._stats.values():
                if isinstance(_dt_v, dict):
                    for _sub in (_dt_v, *_dt_v.values()):
                        if isinstance(_sub, dict):
                            for _rk in list(_sub.keys()):
                                for _pfx in (
                                    "pdm_follow_",
                                    "pdm_residual_",
                                    "cerebellum_follow_",
                                    "cerebellum_residual_",
                                ):
                                    if _rk.startswith(_pfx + "right_"):
                                        _lk = _rk.replace(
                                            _pfx + "right_", _pfx + "left_", 1
                                        )
                                        _sub.setdefault(_lk, _sub[_rk])
                                    elif _rk.startswith(_pfx + "left_"):
                                        _lk = _rk.replace(
                                            _pfx + "left_", _pfx + "right_", 1
                                        )
                                        _sub.setdefault(_lk, _sub[_rk])
            self._check_stats_command_side()
        elif not self.raw_payload:
            raise ValueError(
                "stats_file (or stats_files) is required (unless raw_payload)"
            )
        excl = self.config.get("residual_exclusions")
        self._excluded_topics = set()
        if excl:
            with open(excl) as f:
                self._excluded_topics = {
                    t["topic"].rstrip("/") for t in json.load(f).get("topics", [])
                }
        self._normalizers: Dict[Any, Optional[PhysicalDynamicsNormalizer]] = {}
        self._pose_cmd_cache: "OrderedDict[str, Dict[str, np.ndarray]]" = OrderedDict()
        self.n_missing_stats = 0
        self.outliers = outlier_config(self.config.get("outliers"))
        self.guard = guard_config(self.config.get("guard"))
        ms_raw = self.config.get("master_stats") or norm_sub.get("master_stats")
        if ms_raw is None:
            flat_ms_file = self.config.get("master_stats_file") or norm_sub.get(
                "master_stats_file"
            )
            flat_ms_files = self.config.get("master_stats_files") or norm_sub.get(
                "master_stats_files"
            )
            flat_ms_ov = self.config.get("master_stats_overrides") or norm_sub.get(
                "master_stats_overrides"
            )
            if flat_ms_file or flat_ms_files or flat_ms_ov:
                ms_raw = {
                    "enabled": True,
                    "path": flat_ms_file,
                    "paths": flat_ms_files,
                    "overrides": flat_ms_ov,
                    "mode": self.config.get(
                        "master_stats_mode", norm_sub.get("master_stats_mode", "own")
                    ),
                    "pose_only": self.config.get(
                        "master_stats_pose_only",
                        norm_sub.get("master_stats_pose_only", True),
                    ),
                }
        self.master_stats = master_stats_config(ms_raw)
        if self.master_stats and self.r_repr != "master":
            raise ValueError("master_stats needs r_repr: master")
        excl_ms = set(
            (
                str(x)
                for x in self.config.get("exclude_master_stats_dataset_types")
                or norm_sub.get("exclude_master_stats_dataset_types")
                or ()
            )
        )
        if self.master_stats:
            excl_ms |= set(self.master_stats.get("exclude_dataset_types") or ())
        self.exclude_master_stats_dataset_types = frozenset(excl_ms)
        self._m_stats = None
        if self.master_stats:
            self._m_stats = _load_merged_json_tables(
                self.master_stats["paths"], None, self.master_stats.get("overrides")
            )
            if self._m_stats:
                for _dt_v in self._m_stats.values():
                    if isinstance(_dt_v, dict):
                        for _sub in (_dt_v, *_dt_v.values()):
                            if isinstance(_sub, dict):
                                for _rk in list(_sub.keys()):
                                    for _pfx in ("pdm_master_", "cerebellum_master_"):
                                        if _rk.startswith(_pfx + "right_"):
                                            _lk = _rk.replace(
                                                _pfx + "right_", _pfx + "left_", 1
                                            )
                                            _sub.setdefault(_lk, _sub[_rk])
                                        elif _rk.startswith(_pfx + "left_"):
                                            _lk = _rk.replace(
                                                _pfx + "left_", _pfx + "right_", 1
                                            )
                                            _sub.setdefault(_lk, _sub[_rk])
                if self.exclude_master_stats_dataset_types:
                    for _ex_dt in self.exclude_master_stats_dataset_types:
                        self._m_stats.pop(_ex_dt, None)
        if isinstance(self._propri, dict) and self._propri:
            for _dt_k, _dt_p in self._propri.items():
                if not isinstance(_dt_p, dict):
                    continue
                _follow_only = _dt_k in self.exclude_master_stats_dataset_types
                for _sub in (_dt_p, *_dt_p.values()):
                    if not isinstance(_sub, dict):
                        continue
                    if _follow_only:
                        for _side in ("left", "right"):
                            _fk = f"follow_{_side}_gripper"
                            if _fk in _sub:
                                _sub[f"master_{_side}_gripper"] = copy.deepcopy(
                                    _sub[_fk]
                                )
                    for _role in ("follow", "master"):
                        _lg = f"{_role}_left_gripper"
                        _rg = f"{_role}_right_gripper"
                        if _lg not in _sub and _rg in _sub:
                            _sub[_lg] = copy.deepcopy(_sub[_rg])
                        elif _rg not in _sub and _lg in _sub:
                            _sub[_rg] = copy.deepcopy(_sub[_lg])
        self._action_masks = dict(action_masks or {})
        self._mirror = {}
        if self.outliers and self.outliers["mirror_action_masks"] and self.tail_cfg:
            self._mirror = mirror_masks(self._action_masks, self.tail_cfg["keys"])
        self._rules_cache: "OrderedDict[str, Any]" = OrderedDict()
        self._grip_limits: Dict[str, Dict[str, Any]] = {}
        self.monitor = None
        if self.outliers or self.guard:
            g = self.guard or {}
            self.monitor = GuardMonitor(
                log_every=g.get("log_every", 5000), events_path=g.get("events_path")
            )

    def _check_stats_command_side(self) -> None:
        meta = (self._stats.get("_metadata") or self._stats.get("metadata") or {}).get(
            "source_meta"
        ) or {}
        metas = (
            [meta]
            if "sr" in meta
            else [m for m in meta.values() if isinstance(m, dict) and "sr" in m]
        )
        for m in metas:
            sr = m.get("sr") or {}
            if "command_override" not in sr or bool(sr["command_override"]) == bool(
                self.pose_cmd_keys
            ):
                continue
            msg = f"physical_dynamics: statistics were computed with command_override={sr['command_override']} but pose_cmd_keys is {('set' if self.pose_cmd_keys else 'empty')}: the R command side differs between the statistics and training"
            if str(self.config.get("stats_consistency", "raise")) == "warn":
                logger.warning(msg)
            else:
                raise ValueError(msg)

    def normalizer_for(
        self, episode_type: str, end_effector_type: Optional[str]
    ) -> Optional[PhysicalDynamicsNormalizer]:
        key = (episode_type, end_effector_type or "")
        if key in self._normalizers:
            return self._normalizers[key]
        norm = None
        emb = self._stats.get(episode_type)
        if isinstance(emb, dict):
            ee = None
            flat = has_flat_s_keys(emb)
            if not flat:
                eet = end_effector_type or ""
                if not eet and len(emb) == 1:
                    ee = next(iter(emb))
                elif eet in emb:
                    ee = eet
                elif not eet and "gripper" in emb:
                    ee = "gripper"
                elif not eet and "gripper-H" in emb:
                    ee = "gripper-H"
            if flat or ee is not None:
                try:
                    norm = PhysicalDynamicsNormalizer(
                        self._stats,
                        propri_stats=self._propri,
                        embodiment=episode_type,
                        end_effector=ee,
                        floor=self.floors,
                        grip_repr=self.grip_repr,
                        history=self.history,
                        tail_stats=self._tail_stats,
                        tail_keys=(self.tail_cfg or {}).get("keys"),
                        tail_floor=(self.config.get("tail") or {}).get("floor"),
                        propri_by_end_effector=self.propri_by_end_effector,
                        zero_center_smooth=self.zero_center_smooth,
                        smooth_passes=self.smooth_passes,
                    )
                except (KeyError, ValueError) as exc:
                    logger.warning(
                        "physical_dynamics: statistics for embodiment=%r end_effector=%r unusable: %s",
                        episode_type,
                        end_effector_type,
                        exc,
                    )
        if norm is not None and self.r_repr == "master":
            full = np.arange(-self.block_cfg.L_max, self.block_cfg.H_max + 1)
            m_norm = None
            if (
                self._m_stats is not None
                and episode_type not in self.exclude_master_stats_dataset_types
            ):
                emb_m = self._m_stats.get(episode_type)
                if isinstance(emb_m, dict) and emb_m:
                    flat_m = has_flat_m_keys(emb_m)
                    eet = end_effector_type or ""
                    ee = (
                        None
                        if flat_m
                        else (
                            next(iter(emb_m))
                            if not eet and len(emb_m) == 1
                            else (
                                eet
                                if eet in emb_m
                                else (
                                    "gripper"
                                    if not eet and "gripper" in emb_m
                                    else (
                                        "gripper-H"
                                        if not eet and "gripper-H" in emb_m
                                        else None
                                    )
                                )
                            )
                        )
                    )
                    if flat_m or ee is not None:
                        try:
                            m_norm = MasterStatsNormalizer(
                                norm,
                                full,
                                self._m_stats,
                                episode_type,
                                end_effector=ee,
                                mode=self.master_stats["mode"],
                                pose_only=self.master_stats["pose_only"],
                                zero_center_smooth=self.zero_center_smooth,
                                smooth_passes=self.smooth_passes,
                            )
                        except (KeyError, ValueError) as exc:
                            logger.warning(
                                "physical_dynamics: master statistics for embodiment=%r end_effector=%r unusable (%s); M keeps the S statistics",
                                episode_type,
                                end_effector_type,
                                exc,
                            )
            if self.master_stats and end_effector_type and m_norm is None:
                raise ValueError(
                    f"Missing master statistics for {episode_type}/{end_effector_type}"
                )
            norm = m_norm if m_norm is not None else MasterNormalizer(norm, full)
        if norm is None:
            logger.warning(
                "physical_dynamics: no statistics for embodiment=%r end_effector=%r; samples of this kind carry no payload",
                episode_type,
                end_effector_type,
            )
        if norm is not None:
            norm.asset_scope = key
        self._normalizers[key] = norm
        return norm


CerebellumSampler = PhysicalDynamicsSampler
