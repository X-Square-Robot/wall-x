"""Cross-repo compatibility layer for the Physical Dynamics Module (PD) and legacy ``cb_*`` / ``cerebellum``."""

from __future__ import annotations

import importlib
import inspect
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch

ROLE_ABSENT = 0
ROLE_KNOWN = 1
ROLE_GEN = 2
N_ROLES = 3
ROLE_KNOWN_ID = 1
KIND_G = 0
X_PRED_CLAMP = 0.05
G_DIM = 39

_ATTR_FALLBACKS = {
    "l_max": ("pd_l_max", "pd_L_max", "cb_L_max", "cb_l_max"),
    "L_max": ("pd_L_max", "pd_l_max", "cb_L_max", "cb_l_max"),
    "h_max": ("pd_h_max", "pd_H_max", "cb_H_max", "cb_h_max"),
    "H_max": ("pd_H_max", "pd_h_max", "cb_H_max", "cb_h_max"),
}


def pd_env(
    pd_name: str, cb_name: Optional[str] = None, default: Optional[str] = None
) -> Optional[str]:
    """Read ``pd_name`` from ``os.environ``, falling back to legacy ``cb_name`` and ``default``."""
    val = os.environ.get(pd_name)
    if val is not None:
        return val
    if cb_name is not None:
        val = os.environ.get(cb_name)
        if val is not None:
            return val
    return default


def pd_env_bool(
    pd_name: str, cb_name: Optional[str] = None, default: bool = False
) -> bool:
    raw = pd_env(pd_name, cb_name, None)
    if raw is None or raw.strip() == "":
        return bool(default)
    return raw.strip().lower() not in ("0", "false", "off", "no")


def pd_env_int(pd_name: str, cb_name: Optional[str] = None, default: int = 0) -> int:
    raw = pd_env(pd_name, cb_name, None)
    if raw is None or raw.strip() == "":
        return int(default)
    return int(raw)


def _cfg_to_dict(cfg: Any) -> Optional[Dict[str, Any]]:
    if cfg is None:
        return None
    if isinstance(cfg, Mapping):
        return dict(cfg)
    if hasattr(cfg, "__dict__") or hasattr(cfg, "enabled"):
        out: Dict[str, Any] = {}
        for k in (
            "enabled",
            "l_max",
            "L_max",
            "h_max",
            "H_max",
            "blocks",
            "field_dim",
            "masked_token_compaction",
            "grip_loss_weight",
            "r_param",
            "s_param",
            "loss_space",
            "token_layout",
            "r_input",
            "r_init",
        ):
            if hasattr(cfg, k):
                out[k] = getattr(cfg, k)
        return out
    return None


@dataclass(frozen=True)
class ResolvedPdVlaConfig:
    """Resolved VLA-level Physical Dynamics config fields used by wall_x.inference.dual_head._reference serving."""

    enabled: bool = False
    l_max: int = 4
    h_max: int = 32
    field_dim: int = 26


def _extract_raw_pd_vla_obj(model_or_vla_cfg: Any) -> Any:
    if model_or_vla_cfg is None:
        return None
    cur = model_or_vla_cfg
    if (
        not isinstance(cur, Mapping)
        and hasattr(cur, "config")
        and not hasattr(cur, "vla_config")
        and not hasattr(cur, "text_config")
    ):
        cur = getattr(cur, "config", None)
    if cur is None:
        return None

    vla = None
    if isinstance(cur, Mapping):
        vla = cur.get("vla_config")
        if vla is None and isinstance(cur.get("text_config"), Mapping):
            vla = cur["text_config"].get("vla_config")
    else:
        vla = getattr(cur, "vla_config", None)
        if vla is None:
            text_cfg = getattr(cur, "text_config", None)
            if text_cfg is not None:
                vla = getattr(text_cfg, "vla_config", None)

    target = vla if vla is not None else cur
    if isinstance(target, Mapping):
        raw_pd = target.get("physical_dynamics")
        raw_cb = target.get("cerebellum")
    else:
        raw_pd = getattr(target, "physical_dynamics", None)
        raw_cb = getattr(target, "cerebellum", None)

    pd_dict = _cfg_to_dict(raw_pd)
    cb_dict = _cfg_to_dict(raw_cb)
    if pd_dict is not None and pd_dict.get("enabled", False):
        return raw_pd
    if cb_dict is not None and cb_dict.get("enabled", False):
        return raw_cb
    if raw_pd is not None:
        return raw_pd
    if raw_cb is not None:
        return raw_cb

    direct = _cfg_to_dict(target)
    if direct is not None and any(
        k in direct for k in ("l_max", "L_max", "h_max", "H_max", "field_dim")
    ):
        return target
    return None


def get_pd_vla_config(model_or_vla_cfg: Any) -> Optional[Dict[str, Any]]:
    """Extract normalized ``physical_dynamics`` (or legacy ``cerebellum``) config dict from model/config/vla_config."""
    raw = _extract_raw_pd_vla_obj(model_or_vla_cfg)
    return _cfg_to_dict(raw)


def resolve_pd_vla_config(model_or_vla_cfg: Any) -> Optional[Any]:
    """Resolve ``PhysicalDynamicsConfig`` (or ``ResolvedPdVlaConfig``) when VLA PD config is present."""
    raw = _extract_raw_pd_vla_obj(model_or_vla_cfg)
    if raw is None:
        return None
    raw_dict = _cfg_to_dict(raw)
    if raw_dict is None:
        return None
    try:
        from wall_x.model.physical_dynamics.config import (
            PhysicalDynamicsConfig,
            resolve_physical_dynamics_config,
        )

        if isinstance(raw, PhysicalDynamicsConfig):
            return raw
        return resolve_physical_dynamics_config({"physical_dynamics": raw_dict})
    except (ImportError, TypeError, ValueError):
        blocks = raw_dict.get("blocks")
        blocks_map = blocks if isinstance(blocks, Mapping) else {}
        l_max = raw_dict.get(
            "l_max",
            raw_dict.get("L_max", blocks_map.get("l_max", blocks_map.get("L_max", 4))),
        )
        h_max = raw_dict.get(
            "h_max",
            raw_dict.get("H_max", blocks_map.get("h_max", blocks_map.get("H_max", 32))),
        )
        field_dim = raw_dict.get("field_dim", 26)
        return ResolvedPdVlaConfig(
            enabled=bool(raw_dict.get("enabled", False)),
            l_max=int(l_max),
            h_max=int(h_max),
            field_dim=int(26 if field_dim is None else field_dim),
        )


def validate_pd_vla_field_dim(pd_vla_cfg: Any, expected_field_dim: int = 26) -> None:
    """Fail clearly when a checkpoint's ``field_dim`` mismatches wall_x.inference.dual_head._reference native 26-DOF PD serving."""
    if pd_vla_cfg is None:
        return
    field_dim = int(getattr(pd_vla_cfg, "field_dim", expected_field_dim))
    if field_dim != int(expected_field_dim):
        raise ValueError(
            f"wall_x.inference.dual_head._reference native {expected_field_dim}-DOF physical_dynamics serving requires "
            f"vla_config.physical_dynamics.field_dim == {expected_field_dim}, got field_dim={field_dim}"
        )


def apply_pd_vla_config_backfill(
    pd_cfg: Mapping[str, Any], pd_vla_cfg: Any
) -> Dict[str, Any]:
    """Backfill ``L_max`` / ``H_max`` from ``pd_vla_cfg`` when ``data_config.yml`` omits explicit overrides."""
    out = dict(pd_cfg)
    if pd_vla_cfg is None:
        return out
    blocks_raw = out.get("blocks")
    blocks = dict(blocks_raw) if isinstance(blocks_raw, Mapping) else {}
    has_l = any(k in out for k in ("l_max", "L_max")) or any(
        k in blocks for k in ("l_max", "L_max")
    )
    has_h = any(k in out for k in ("h_max", "H_max")) or any(
        k in blocks for k in ("h_max", "H_max")
    )
    if not has_l and getattr(pd_vla_cfg, "l_max", None) is not None:
        out["L_max"] = int(pd_vla_cfg.l_max)
    if not has_h and getattr(pd_vla_cfg, "h_max", None) is not None:
        h_max = int(pd_vla_cfg.h_max)
        out["H_max"] = h_max
        if "horizons" not in blocks and h_max != 32:
            horizons = [h for h in (8, 16, 32) if h <= h_max]
            if h_max not in horizons:
                horizons.append(h_max)
            blocks["horizons"] = horizons
            if "horizon_probs" not in blocks and horizons:
                blocks["horizon_probs"] = [1.0 / len(horizons)] * len(horizons)
            out["blocks"] = blocks
    return out


def physical_dynamics_enabled(model_or_vla_cfg: Any) -> bool:
    cfg = get_pd_vla_config(model_or_vla_cfg)
    return bool(cfg and cfg.get("enabled", False))


cerebellum_enabled = physical_dynamics_enabled


def get_pd_processor_cfg(params: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Read ``physical_dynamics`` (or legacy ``cerebellum``) block from Dataset V2 processor params."""
    if not isinstance(params, Mapping):
        return {}
    pd_cfg = params.get("physical_dynamics")
    cb_cfg = params.get("cerebellum")
    if isinstance(pd_cfg, Mapping) and (
        pd_cfg.get("enabled") or not isinstance(cb_cfg, Mapping)
    ):
        return dict(pd_cfg)
    if isinstance(cb_cfg, Mapping):
        return dict(cb_cfg)
    return dict(pd_cfg) if isinstance(pd_cfg, Mapping) else {}


_MISSING = object()


def pd_attr(ap: Any, suffix: str, default: Any = _MISSING) -> Any:
    """Resolve ``ap.pd_<suffix>`` with fallback to ``ap.cb_<suffix>``."""
    names = _ATTR_FALLBACKS.get(suffix, (f"pd_{suffix}", f"cb_{suffix}"))
    for name in names:
        if hasattr(ap, name):
            return getattr(ap, name)
    if default is not _MISSING:
        return default
    raise AttributeError(
        f"{type(ap).__name__!r} has neither pd_{suffix} nor cb_{suffix}"
    )


def is_pd_dual(ap: Any) -> bool:
    """Return whether ``ap`` uses the dual ``(S, R)`` token layout (canonical True for ``pd_w1_R``)."""
    val = pd_attr(ap, "dual", None)
    if val is not None:
        return bool(val)
    return hasattr(ap, "pd_w1_R")


def pd_r_input(ap: Any) -> str:
    """Return R-input gating mode on ``ap`` (canonical ``'known'`` when ``pd_w1_R`` is attached)."""
    val = pd_attr(ap, "r_input", None)
    if val is not None:
        return str(val)
    return "known" if hasattr(ap, "pd_w1_R") else "all"


def block_l_max(cfg: Any) -> int:
    for name in ("l_max", "L_max"):
        if hasattr(cfg, name):
            return int(getattr(cfg, name))
        if isinstance(cfg, Mapping) and name in cfg:
            return int(cfg[name])
    blocks = (
        cfg.get("blocks") if isinstance(cfg, Mapping) else getattr(cfg, "blocks", None)
    )
    if blocks is not None:
        for name in ("l_max", "L_max"):
            if hasattr(blocks, name):
                return int(getattr(blocks, name))
            if isinstance(blocks, Mapping) and name in blocks:
                return int(blocks[name])
    return 4


def block_h_max(cfg: Any) -> int:
    for name in ("h_max", "H_max"):
        if hasattr(cfg, name):
            return int(getattr(cfg, name))
        if isinstance(cfg, Mapping) and name in cfg:
            return int(cfg[name])
    blocks = (
        cfg.get("blocks") if isinstance(cfg, Mapping) else getattr(cfg, "blocks", None)
    )
    if blocks is not None:
        for name in ("h_max", "H_max"):
            if hasattr(blocks, name):
                return int(getattr(blocks, name))
            if isinstance(blocks, Mapping) and name in blocks:
                return int(blocks[name])
    return 32


def pd_suffix(key: str) -> Optional[str]:
    if key.startswith("pd_"):
        return key[3:]
    if key.startswith("cb_"):
        return key[3:]
    return None


def rekey_prefix(mapping: Mapping[str, Any], prefix: str = "pd_") -> Dict[str, Any]:
    """Convert all ``pd_*`` / ``cb_*`` keys in ``mapping`` to ``<prefix><suffix>`` (``pd_*`` takes precedence)."""
    out: Dict[str, Any] = {}
    for src_prefix in ("cb_", "pd_"):
        for k, v in mapping.items():
            if k.startswith(src_prefix):
                out[prefix + k[3:]] = v
    return out


def to_pd_dict(mapping: Mapping[str, Any]) -> Dict[str, Any]:
    return rekey_prefix(mapping, "pd_")


def to_cb_dict(mapping: Mapping[str, Any]) -> Dict[str, Any]:
    return rekey_prefix(mapping, "cb_")


def pop_pd_tensors(batch: Dict[str, Any]) -> Dict[str, Any]:
    """Pop all ``pd_*`` and ``cb_*`` keys (excluding internal ``_pd_*`` / ``_cb_*`` markers) and return ``pd_*`` dict."""
    raw: Dict[str, Any] = {}
    for k in list(batch.keys()):
        if k.startswith("pd_") or k.startswith("cb_"):
            raw[k] = batch.pop(k)
    return to_pd_dict(raw)


def is_pd_tensor_key(key: str) -> bool:
    return key.startswith("pd_") or key.startswith("cb_")


# ---------------------------------------------------------------------- dataset_v2 bridges


def import_dataset_pd_submodule(sub: str):
    for pkg in (
        "wall_x.inference.dual_head._dataset.physical_dynamics",
        "wall_x.inference.dual_head._dataset.cerebellum",
    ):
        try:
            return importlib.import_module(f"{pkg}.{sub}")
        except ImportError:
            continue
    raise ImportError(
        f"Neither wall_x.inference.dual_head._dataset.physical_dynamics.{sub} nor .cerebellum.{sub} is importable"
    )


def get_block_config_cls():
    mod = import_dataset_pd_submodule("blocks")
    return getattr(mod, "PhysicalDynamicsBlockConfig", None) or getattr(
        mod, "CerebellumBlockConfig"
    )


def get_sampler_cls():
    mod = import_dataset_pd_submodule("processor_hook")
    return getattr(mod, "PhysicalDynamicsSampler", None) or getattr(
        mod, "CerebellumSampler"
    )


def build_hook_from_data_config(path: str, pd_vla_cfg: Any = None):
    import yaml

    sampler_cls = get_sampler_cls()
    ds = yaml.safe_load(open(path, encoding="utf-8"))["dataset"]
    act_params = ((ds.get("processors") or {}).get("action") or {}).get("params") or {}
    pd_cfg = apply_pd_vla_config_backfill(get_pd_processor_cfg(act_params), pd_vla_cfg)
    propri = ((ds.get("globals") or {}).get("normalizer_config") or {}).get(
        "stats_file"
    )
    return sampler_cls(pd_cfg, default_propri_stats=propri)


def collate_pd(
    payloads, normalizer, cfg, rng, *, prefix: str = "pd_", **kwargs
) -> Dict[str, Any]:
    mod = import_dataset_pd_submodule("collate")
    fn = getattr(mod, "collate_physical_dynamics", None) or getattr(
        mod, "collate_cerebellum"
    )
    raw = fn(payloads, normalizer, cfg, rng, **kwargs)
    return rekey_prefix(raw, prefix=prefix)


def mask_g_context(payload: Dict[str, Any], keep_dims) -> None:
    """Apply optional per-dataset G-context masking (twilight 25ccc15d)."""
    for pkg in (
        "wall_x.inference.dual_head._dataset.physical_dynamics",
        "wall_x.inference.dual_head._dataset.cerebellum",
    ):
        try:
            mod = importlib.import_module(f"{pkg}.context_state")
            mod.mask_g_context(payload, keep_dims)
            return
        except ImportError:
            continue
    if keep_dims is None:
        return
    keep = np.zeros(G_DIM, dtype=bool)
    keep[list(keep_dims)] = True
    payload["G_mask"] = np.asarray(payload["G_mask"], dtype=bool) & keep
    payload["G_n"] = np.where(payload["G_mask"], payload["G_n"], 0.0)


# ---------------------------------------------------------------------- wall_x bridges & layout helpers


def _try_wallx_pkg():
    for pkg, is_pd in (
        ("wall_x.model.physical_dynamics", True),
        ("wall_x.model.cerebellum", False),
    ):
        try:
            fwd = importlib.import_module(f"{pkg}.forward")
            lay = importlib.import_module(f"{pkg}.layout")
            rows = importlib.import_module(f"{pkg}.rows")
            smp = importlib.import_module(f"{pkg}.sample")
            return pkg, is_pd, fwd, lay, rows, smp
        except ImportError:
            continue
    return None


def _adapt_dict_for_wallx(pd_dict: Mapping[str, Any], is_pd: bool) -> Dict[str, Any]:
    return to_pd_dict(pd_dict) if is_pd else to_cb_dict(pd_dict)


def _check_tensor(cond: torch.Tensor, msg: str) -> None:
    if cond.is_cuda:
        torch._assert_async(cond, msg)
    elif not bool(cond):
        raise ValueError(msg)


def _action_spans(
    action_mask: torch.Tensor, action_rows: torch.Tensor, n_rows: int
) -> torch.Tensor:
    am = action_mask[action_rows].bool()
    counts = am.sum(dim=1)
    _check_tensor(
        (counts == n_rows).all(),
        f"physical_dynamics: action rows do not carry {n_rows} action tokens each",
    )
    S = am.shape[1]
    ar = torch.arange(S, device=am.device).expand_as(am)
    first = torch.where(am, ar, torch.full_like(ar, S)).min(dim=1).values
    last = torch.where(am, ar, torch.full_like(ar, -1)).max(dim=1).values
    _check_tensor(
        ((last - first + 1) == n_rows).all(),
        "physical_dynamics: action tokens of a row are not contiguous",
    )
    return first


def _block_bounds(block_id: torch.Tensor, known: torch.Tensor, n_blocks: int):
    n, R = block_id.shape
    dev = block_id.device
    r = torch.arange(R, device=dev).unsqueeze(0).expand(n, R)
    safe = block_id.clamp(min=0).long()
    big = torch.full((n, n_blocks), R, device=dev, dtype=torch.long)
    valid = block_id >= 0
    s_blk = big.clone().scatter_reduce(1, safe, torch.where(valid, r, R), reduce="amin")
    e_blk = torch.zeros((n, n_blocks), device=dev, dtype=torch.long).scatter_reduce(
        1, safe, torch.where(valid, r + 1, 0), reduce="amax"
    )
    open_row = valid & ~known
    u_blk = big.clone().scatter_reduce(
        1, safe, torch.where(open_row, r, R), reduce="amin"
    )
    u_blk = torch.minimum(u_blk, e_blk)
    return s_blk.gather(1, safe), e_blk.gather(1, safe), u_blk.gather(1, safe)


def layout_args(
    pd_or_cb: Mapping[str, torch.Tensor], dual: bool = False
) -> Dict[str, Any]:
    pkg_info = _try_wallx_pkg()
    if pkg_info is not None:
        _, is_pd, fwd, _, _, _ = pkg_info
        params = inspect.signature(fwd.layout_args).parameters
        if "dual" in params:
            return fwd.layout_args(_adapt_dict_for_wallx(pd_or_cb, is_pd), dual=dual)
        if dual:
            return fwd.layout_args(_adapt_dict_for_wallx(pd_or_cb, is_pd))
    pd = to_pd_dict(pd_or_cb)
    lay = dict(
        block_id=pd["pd_block_id"],
        known=pd["pd_known"],
        key_hidden=pd["pd_key_hidden"],
        row_valid=pd["pd_row_valid"],
        pos=pd["pd_pos"],
        n_blocks=int(pd["pd_block_tau"].shape[1]),
    )
    if dual:
        rv = pd["pd_row_valid"].bool()
        has_r = (
            rv
            & (pd["pd_kind"] != KIND_G)
            & (pd["pd_role"][..., 1].long() != ROLE_ABSENT)
        )
        for k in ("block_id", "known", "key_hidden", "pos"):
            lay[k] = lay[k].repeat_interleave(2, dim=1)
        lay["row_valid"] = torch.stack([rv, has_r], dim=-1).flatten(1)
    return lay


def apply_positions(
    position_ids: torch.Tensor, action_mask: torch.Tensor, lay: Dict[str, Any]
) -> torch.Tensor:
    pkg_info = _try_wallx_pkg()
    if pkg_info is not None:
        _, _, fwd, _, _, _ = pkg_info
        return fwd.apply_positions(position_ids, action_mask, lay)
    dev = position_ids.device
    n_rows = int(lay["block_id"].shape[0])
    has = action_mask.any(dim=1)
    _check_tensor(
        has.sum() == n_rows, "physical_dynamics: batch action rows do not match pd rows"
    )
    rows = torch.argsort((~has).to(torch.int8), stable=True)[:n_rows]
    R = int(lay["block_id"].shape[1])
    starts = _action_spans(action_mask, rows, R)
    out = position_ids.clone()
    pd_pos = lay["pos"].to(dev)
    idx = starts[:, None] + torch.arange(R, device=starts.device)[None, :]
    row_grid = rows[:, None].expand(n_rows, R)
    base = position_ids[:, rows, starts]
    out[:, row_grid, idx] = base[:, :, None] + pd_pos.to(position_ids.dtype)[None]
    return out


def apply_mask(
    startend: torch.Tensor, action_mask: torch.Tensor, lay: Dict[str, Any]
) -> torch.Tensor:
    pkg_info = _try_wallx_pkg()
    if pkg_info is not None:
        _, _, fwd, _, _, _ = pkg_info
        return fwd.apply_mask(startend, action_mask, lay)
    dev = startend.device
    n_rows = int(lay["block_id"].shape[0])
    has = action_mask.any(dim=1)
    _check_tensor(
        has.sum() == n_rows, "physical_dynamics: batch action rows do not match pd rows"
    )
    action_rows = torch.argsort((~has).to(torch.int8), stable=True)[:n_rows]
    R = int(lay["block_id"].shape[1])
    starts = _action_spans(action_mask, action_rows, R)
    out = startend.clone()
    S = startend.shape[2]
    block_id = lay["block_id"].to(dev)
    known = lay["known"].to(dev).bool()
    key_hidden = lay["key_hidden"].to(dev).bool()
    row_valid = lay["row_valid"].to(dev).bool()
    s, e, u = _block_bounds(block_id, known, lay["n_blocks"])
    off = starts[:, None].long()
    lts = torch.where(known, torch.where(key_hidden, u, e), e) + off
    ute = torch.where(known, s, u) + off
    rv = row_valid & (block_id >= 0)
    lts = torch.where(rv, lts, torch.zeros_like(lts))
    ute = torch.where(rv, ute, torch.full_like(ute, S))
    cols = off + torch.arange(R, device=starts.device)[None, :]
    rows = action_rows[:, None].expand(n_rows, R)
    out[rows, 0, cols, 0] = lts.to(out.dtype)
    out[rows, 0, cols, 1] = ute.to(out.dtype)
    return out


def dense_from_startend(startend: torch.Tensor) -> torch.Tensor:
    pkg_info = _try_wallx_pkg()
    if pkg_info is not None:
        _, _, _, lay_mod, _, _ = pkg_info
        return lay_mod.dense_from_startend(startend)
    LTS = startend[:, 0, :, 0].long()
    UTE = startend[:, 0, :, 1].long()
    S = LTS.shape[1]
    q = torch.arange(S, device=LTS.device).view(1, S, 1)
    return (q >= UTE.unsqueeze(1)) & (q < LTS.unsqueeze(1))


def wallx_r_param(vla_config: Any) -> str:
    pkg_info = _try_wallx_pkg()
    if pkg_info is not None:
        _, _, fwd, _, _, _ = pkg_info
        if hasattr(fwd, "r_param"):
            return fwd.r_param(vla_config)
    cfg = get_pd_vla_config(vla_config) or {}
    if "r_param" in cfg:
        return str(cfg["r_param"])
    return str(
        getattr(
            vla_config,
            "physical_dynamics_r_param",
            getattr(vla_config, "cerebellum_r_param", "x"),
        )
    )


def wallx_s_param(vla_config: Any) -> str:
    pkg_info = _try_wallx_pkg()
    if pkg_info is not None:
        _, _, fwd, _, _, _ = pkg_info
        if hasattr(fwd, "s_param"):
            return fwd.s_param(vla_config)
    cfg = get_pd_vla_config(vla_config) or {}
    if "s_param" in cfg:
        return str(cfg["s_param"])
    return "x" if getattr(vla_config, "use_x_pred", True) else "v"


def wallx_embed(
    ap: Any,
    pd_or_cb: Mapping[str, torch.Tensor],
    z: torch.Tensor,
    tau: torch.Tensor,
    device,
):
    pkg_info = _try_wallx_pkg()
    if pkg_info is None:
        raise ImportError(
            "wall_x.model.physical_dynamics (or .cerebellum) is required for embed()"
        )
    _, is_pd, fwd, _, _, _ = pkg_info
    return fwd.embed(ap, _adapt_dict_for_wallx(pd_or_cb, is_pd), z, tau, device)


def wallx_output_heads(ap: Any, hidden: torch.Tensor):
    pkg_info = _try_wallx_pkg()
    if pkg_info is None:
        raise ImportError(
            "wall_x.model.physical_dynamics (or .cerebellum) is required for output_heads()"
        )
    _, _, _, _, rows_mod, _ = pkg_info
    return rows_mod.output_heads(ap, hidden)


def wallx_phi_and_time_path():
    pkg_info = _try_wallx_pkg()
    if pkg_info is None:
        raise ImportError(
            "wall_x.model.physical_dynamics (or .cerebellum) is required for _phi/_time_path"
        )
    _, _, _, _, rows_mod, _ = pkg_info
    return rows_mod._phi, rows_mod._time_path


def wallx_inner_batch(model: Any, batch: Dict[str, Any]) -> Dict[str, Any]:
    pkg_info = _try_wallx_pkg()
    clean = {k: v for k, v in batch.items() if not is_pd_tensor_key(k)}
    if pkg_info is not None:
        _, _, _, _, _, smp_mod = pkg_info
        return smp_mod._inner_batch(model, clean)
    drop = {
        "labels",
        "action_chunk",
        "dof_mask",
        "sample_time",
        "flow_loss_mask",
        "logits_to_keep",
    }
    params = inspect.signature(model.model.forward).parameters
    named = {
        k for k, p in params.items() if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
    }
    return {
        k: v
        for k, v in clean.items()
        if k not in drop and (k in named or k == "positional_masks")
    }


def wallx_sample(
    model: Any,
    batch: Dict[str, Any],
    nfe: int = 10,
    generator: Optional[torch.Generator] = None,
    last_step_xhat: Optional[bool] = None,
    noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    pkg_info = _try_wallx_pkg()
    if pkg_info is None:
        raise ImportError(
            "wall_x.model.physical_dynamics (or .cerebellum) is required for sample()"
        )
    _, is_pd, _, _, _, smp_mod = pkg_info
    b = dict(batch)
    pd_part = pop_pd_tensors(b)
    b.update(_adapt_dict_for_wallx(pd_part, is_pd))
    return smp_mod.sample(
        model,
        b,
        nfe=nfe,
        generator=generator,
        last_step_xhat=last_step_xhat,
        noise=noise,
    )


def wallx_model_pd_kwargs(
    model: Any, h: torch.Tensor, cond: torch.Tensor, layout: Dict[str, Any]
) -> Dict[str, Any]:
    """Select ``pd_*`` or ``cb_*`` keyword arguments accepted by ``model.model.forward``."""
    params = inspect.signature(model.model.forward).parameters
    if "pd_action_embeds" in params:
        return {"pd_action_embeds": h, "pd_adarms_cond": cond, "pd_layout": layout}
    if "cb_action_embeds" in params:
        return {"cb_action_embeds": h, "cb_adarms_cond": cond, "cb_layout": layout}
    pkg_info = _try_wallx_pkg()
    if pkg_info is not None and pkg_info[1]:
        return {"pd_action_embeds": h, "pd_adarms_cond": cond, "pd_layout": layout}
    return {"cb_action_embeds": h, "cb_adarms_cond": cond, "cb_layout": layout}
