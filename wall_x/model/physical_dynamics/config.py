"""Configuration schema and legacy normalization for Physical Dynamics."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

_CANONICAL_LEGACY_CONSTRAINTS: dict[str, Any] = {
    "token_layout": "dual",
    "s_param": "x",
    "r_param": "x",
    "loss_space": "x",
    "r_init": "copy_s",
    "r_input": "known",
    "r_gate_in": False,
    "r_gate_out": False,
    "compact_tokens": False,
    "field_norm": "share",
}


_CANONICAL_PD_KEYS: frozenset[str] = frozenset(
    {
        "enabled",
        "l_max",
        "h_max",
        "field_dim",
        "masked_token_compaction",
        "compact_sr_tokens",
        "drop_g_and_ctrl",
        "rot_loss_weight",
        "rot6d_loss_weight",
        "grip_loss_weight",
        "tip_loss_weight",
        "asym_pinch_mult",
        "asym_open_clearance_mult",
        "open_clearance_thresh",
        "dual_jaw_weight",
        "enable_ex001_monitor",
    }
)

_LEGACY_ALLOWED_EXTRA_KEYS: frozenset[str] = frozenset(
    {
        "L_max",
        "H_max",
        "blocks",
        "stats_path",
        "master_stats_path",
        "embodiment_dof_spec_path",
        "r_near_rows",
        "r_near_weight",
        "gate_lr_scale",
        "r_gate_in_init",
        "r_gate_out_init",
        "r_repr",
        "tasks",
        "horizons",
        *_CANONICAL_LEGACY_CONSTRAINTS.keys(),
    }
)


@dataclass(frozen=True)
class PhysicalDynamicsConfig:
    """Canonical configuration for the dual-field Physical Dynamics action head."""

    enabled: bool = False
    l_max: int = 4
    h_max: int = 32
    field_dim: int = 26
    masked_token_compaction: bool = True
    compact_sr_tokens: bool = False
    drop_g_and_ctrl: bool = False
    rot_loss_weight: float = 0.0
    rot6d_loss_weight: float = 1.0
    grip_loss_weight: float = 1.0
    tip_loss_weight: float = 0.0
    asym_pinch_mult: float = 1.0
    asym_open_clearance_mult: float = 1.0
    open_clearance_thresh: float = -0.50
    dual_jaw_weight: float = 0.0
    enable_ex001_monitor: bool = False

    def __post_init__(self) -> None:
        if self.l_max < 0:
            raise ValueError(f"physical_dynamics.l_max must be >= 0, got {self.l_max}")
        if self.compact_sr_tokens != self.drop_g_and_ctrl or (
            self.compact_sr_tokens and self.masked_token_compaction
        ):
            raise ValueError(
                "PD Clean requires compact S/R, no G or controller and no masked compaction"
            )
        if self.rot_loss_weight != 0.0 or self.rot6d_loss_weight != 1.0:
            raise ValueError("Unsupported rotation loss configuration")
        if self.h_max < 1:
            raise ValueError(f"physical_dynamics.h_max must be >= 1, got {self.h_max}")
        if self.field_dim < 1:
            raise ValueError(
                f"physical_dynamics.field_dim must be >= 1, got {self.field_dim}"
            )
        if self.grip_loss_weight < 0.0:
            raise ValueError(
                "physical_dynamics.grip_loss_weight must be >= 0.0, "
                f"got {self.grip_loss_weight}"
            )
        if self.tip_loss_weight < 0.0:
            raise ValueError(
                "physical_dynamics.tip_loss_weight must be >= 0.0, "
                f"got {self.tip_loss_weight}"
            )
        if self.dual_jaw_weight < 0.0:
            raise ValueError(
                "physical_dynamics.dual_jaw_weight must be >= 0.0, "
                f"got {self.dual_jaw_weight}"
            )

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any],
        *,
        allow_legacy_keys: bool = False,
    ) -> PhysicalDynamicsConfig:
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"physical_dynamics config must be a mapping, got {type(raw).__name__}"
            )
        allowed = (
            _CANONICAL_PD_KEYS | _LEGACY_ALLOWED_EXTRA_KEYS
            if allow_legacy_keys
            else _CANONICAL_PD_KEYS
        )
        unknown = sorted(set(raw.keys()) - allowed)
        if unknown:
            raise ValueError(f"Unsupported physical_dynamics config keys: {unknown}")
        _validate_legacy_ablation_fields(raw)
        blocks = raw.get("blocks")
        blocks_map = blocks if isinstance(blocks, Mapping) else {}
        l_max = raw.get(
            "l_max",
            raw.get("L_max", blocks_map.get("l_max", blocks_map.get("L_max", 4))),
        )
        h_max = raw.get(
            "h_max",
            raw.get("H_max", blocks_map.get("h_max", blocks_map.get("H_max", 32))),
        )
        return cls(
            enabled=bool(raw.get("enabled", False)),
            l_max=int(l_max),
            h_max=int(h_max),
            field_dim=int(raw.get("field_dim", 26)),
            compact_sr_tokens=bool(raw.get("compact_sr_tokens", False)),
            drop_g_and_ctrl=bool(raw.get("drop_g_and_ctrl", False)),
            rot_loss_weight=float(raw.get("rot_loss_weight", 0.0)),
            rot6d_loss_weight=float(raw.get("rot6d_loss_weight", 1.0)),
            masked_token_compaction=bool(raw.get("masked_token_compaction", True)),
            grip_loss_weight=float(
                1.0 if raw.get("grip_loss_weight") is None else raw["grip_loss_weight"]
            ),
            tip_loss_weight=float(
                0.0 if raw.get("tip_loss_weight") is None else raw["tip_loss_weight"]
            ),
            asym_pinch_mult=float(
                1.0 if raw.get("asym_pinch_mult") is None else raw["asym_pinch_mult"]
            ),
            asym_open_clearance_mult=float(
                1.0
                if raw.get("asym_open_clearance_mult") is None
                else raw["asym_open_clearance_mult"]
            ),
            open_clearance_thresh=float(
                -0.50
                if raw.get("open_clearance_thresh") is None
                else raw["open_clearance_thresh"]
            ),
            dual_jaw_weight=float(
                0.0 if raw.get("dual_jaw_weight") is None else raw["dual_jaw_weight"]
            ),
            enable_ex001_monitor=bool(raw.get("enable_ex001_monitor", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        full = asdict(self)
        optional_defaults = {
            "tip_loss_weight": 0.0,
            "asym_pinch_mult": 1.0,
            "asym_open_clearance_mult": 1.0,
            "open_clearance_thresh": -0.50,
            "dual_jaw_weight": 0.0,
            "enable_ex001_monitor": False,
        }
        return {
            k: v
            for k, v in full.items()
            if k not in optional_defaults or v != optional_defaults[k]
        }


def _validate_legacy_ablation_fields(raw: Mapping[str, Any]) -> None:
    if not bool(raw.get("enabled", False)):
        return
    for key, expected in _CANONICAL_LEGACY_CONSTRAINTS.items():
        if key not in raw or raw[key] is None:
            continue
        actual = raw[key]
        if isinstance(expected, bool):
            actual_norm = bool(actual)
        else:
            actual_norm = str(actual)
        if actual_norm != expected:
            raise ValueError(
                f"Physical Dynamics only supports canonical v20 {key}={expected!r}, "
                f"got {actual!r}"
            )
    r_near_rows = int(raw.get("r_near_rows", 0) or 0)
    r_near_weight = float(raw.get("r_near_weight", 1.0) or 1.0)
    if r_near_rows > 0 and r_near_weight != 1.0:
        raise ValueError(
            "Physical Dynamics does not support legacy near-row weighting "
            f"(r_near_rows={r_near_rows}, r_near_weight={r_near_weight})"
        )


def normalize_physical_dynamics_mapping(
    raw: PhysicalDynamicsConfig | Mapping[str, Any] | None = None,
    *,
    legacy_cerebellum: PhysicalDynamicsConfig | Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Normalize a canonical ``physical_dynamics`` or legacy ``cerebellum`` mapping."""
    target = raw if raw is not None else legacy_cerebellum
    if target is None:
        return None
    if isinstance(target, PhysicalDynamicsConfig):
        return target.to_dict()
    if not isinstance(target, Mapping):
        raise TypeError(
            "physical_dynamics config must be a mapping or PhysicalDynamicsConfig, "
            f"got {type(target).__name__}"
        )
    cfg = PhysicalDynamicsConfig.from_mapping(target, allow_legacy_keys=True)
    return cfg.to_dict()


def resolve_physical_dynamics_config(source: Any) -> PhysicalDynamicsConfig:
    """Resolve ``PhysicalDynamicsConfig`` from a model/text/VLA config or mapping."""
    if source is None:
        return PhysicalDynamicsConfig()
    if isinstance(source, PhysicalDynamicsConfig):
        return source
    if isinstance(source, Mapping):
        if "physical_dynamics" in source or "cerebellum" in source:
            raw = source.get("physical_dynamics")
            if raw is None:
                raw = source.get("cerebellum")
            norm = normalize_physical_dynamics_mapping(raw)
            return (
                PhysicalDynamicsConfig(**norm)
                if norm is not None
                else PhysicalDynamicsConfig()
            )
        norm = normalize_physical_dynamics_mapping(source)
        return (
            PhysicalDynamicsConfig(**norm)
            if norm is not None
            else PhysicalDynamicsConfig()
        )

    vla_cfg = getattr(source, "vla_config", None)
    if vla_cfg is None:
        text_cfg = getattr(source, "text_config", None)
        vla_cfg = (
            getattr(text_cfg, "vla_config", None) if text_cfg is not None else None
        )
    target = vla_cfg if vla_cfg is not None else source

    raw = getattr(target, "physical_dynamics", None)
    if raw is None:
        raw = getattr(target, "cerebellum", None)
    norm = normalize_physical_dynamics_mapping(raw)
    if norm is None:
        return PhysicalDynamicsConfig()
    if not norm.get("enable_ex001_monitor", False) and bool(
        getattr(target, "enable_ex001_monitor", False)
    ):
        norm = dict(norm)
        norm["enable_ex001_monitor"] = True
    return PhysicalDynamicsConfig(**norm)


def physical_dynamics_enabled(source: Any) -> bool:
    """Return True iff Physical Dynamics is enabled on *source*."""
    return resolve_physical_dynamics_config(source).enabled


def effective_grip_loss_weight(source: Any = None) -> float:
    """Return the active gripper loss multiplier, honoring env overrides when set."""
    for env_key in ("WALLX_PD_GRIP_LOSS_WEIGHT", "WALLX_CB_GRIP_LOSS_WEIGHT"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            return float(env_val)
    return resolve_physical_dynamics_config(source).grip_loss_weight
