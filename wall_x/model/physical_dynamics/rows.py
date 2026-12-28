"""Physical Dynamics dual-token row embeddings, output heads, and checkpoint remapping.

Canonical v20 formulation on the Qwen3.5 AdaRMS ActionProcessor:
- Dual token layout: 2 tokens per row at shared mRoPE position (even token ``2r`` = Follow ``S``
  or ``G`` context row, odd token ``2r + 1`` = Residual/Master ``R``), each with its own AdaRMS
  time condition via ``time_embed -> time_mlp_in -> time_mlp_out``.
- ``x``-prediction on both ``S`` and ``R`` heads (``use_x_pred=True, use_x_loss=True``).
- ``r_input='known'``: ``pd_w1_R([z_R ; mask_R])`` enters only rows where ``role_R == KNOWN``.
- ``r_init='copy_s'`` without gates: all ``pd_*`` weights initialize to zero after ``post_init()``,
  and ``copy_s_into_state_dict`` copies ``w1 -> pd_w1_R`` and ``action_proj_back -> pd_out_R``
  when warm-starting from a single-head checkpoint that carries neither ``pd_*`` nor ``cb_*``.
- Transparent legacy checkpoint compatibility: ``cb_<suffix> -> pd_<suffix>`` on both model
  ``state_dict`` and DMuon / FSDP2 optimizer ``state_dict`` FQN keys.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from wall_x.model.physical_dynamics.config import (
    PhysicalDynamicsConfig,
    resolve_physical_dynamics_config,
)

DEFAULT_FIELD_DIM = 26
ROLE_ABSENT = 0
ROLE_KNOWN = 1
ROLE_GEN = 2
N_ROLES = 3
N_TASKS = 4
N_KINDS = 4
N_CTRL = 3
N_FIELDS = 2
G_DIM = 39
KIND_G = 0
PD_PARAM_NAMES: tuple[str, ...] = (
    "pd_w1_R",
    "pd_out_R",
    "pd_role",
    "pd_task",
    "pd_offset",
    "pd_kind",
    "pd_g",
    "pd_ctrl",
    "pd_field",
)
PD_TABLE_NAMES: tuple[str, ...] = (
    "pd_role",
    "pd_task",
    "pd_offset",
    "pd_kind",
    "pd_ctrl",
    "pd_field",
)
LEGACY_CB_TO_PD_MAP: dict[str, str] = {
    f"cb_{name[3:]}": name for name in PD_PARAM_NAMES
}
LEGACY_OBSOLETE_CB_MODULES: tuple[str, ...] = (
    "cb_time_delta",
    "cb_gate_in_R",
    "cb_gate_out_R",
)
_COPY_S_PAIRS: tuple[tuple[str, str], ...] = (
    ("action_processor.w1.weight", "action_processor.pd_w1_R.weight"),
    ("action_processor.action_proj_back.weight", "action_processor.pd_out_R.weight"),
)


def remap_legacy_cb_key(key: str) -> str | None:
    """Remap a legacy ``cb_*`` parameter FQN to canonical ``pd_*``, or ``None`` if obsolete."""
    if not isinstance(key, str):
        return key
    for obs in LEGACY_OBSOLETE_CB_MODULES:
        if (
            key.startswith(f"{obs}.")
            or f".action_processor.{obs}." in key
            or f".action_preprocessor.{obs}." in key
            or key.startswith(f"action_processor.{obs}.")
            or key.startswith(f"action_preprocessor.{obs}.")
        ):
            return None
    for old_mod, new_mod in LEGACY_CB_TO_PD_MAP.items():
        if key.startswith(f"{old_mod}."):
            return f"{new_mod}.{key[len(old_mod) + 1 :]}"
        for ap_name in ("action_processor", "action_preprocessor"):
            needle = f"{ap_name}.{old_mod}."
            if needle in key:
                return key.replace(needle, f"{ap_name}.{new_mod}.", 1)
    return key


def remap_legacy_cb_state_dict(
    state_dict: dict[str, Any], log_fn: Callable[[str], None] | None = None
) -> dict[str, Any]:
    """Return a state dict with legacy ``cb_*`` keys transparently renamed to ``pd_*``."""
    if not state_dict:
        return state_dict
    out: dict[str, Any] = {}
    remapped = 0
    dropped = 0
    for key, val in state_dict.items():
        mapped = remap_legacy_cb_key(key)
        if mapped is None:
            dropped += 1
        elif mapped == key:
            out[key] = val
    for key, val in state_dict.items():
        mapped = remap_legacy_cb_key(key)
        if mapped is not None and mapped != key:
            if mapped not in out:
                out[mapped] = val
            remapped += 1
    if log_fn is not None and (remapped or dropped):
        log_fn(
            f"[PhysicalDynamics] Remapped {remapped} legacy cb_* key(s) -> pd_* (dropped {dropped} obsolete pre-v20 key(s))."
        )
    return out


def _install_ap_load_pre_hook(ap: nn.Module) -> None:
    if getattr(ap, "_pd_load_pre_hook_registered", False):
        return

    def _pre_hook(
        state_dict: dict[str, Any],
        prefix: str,
        _local_metadata: dict[str, Any],
        _strict: bool,
        _missing_keys: list[str],
        _unexpected_keys: list[str],
        _error_msgs: list[str],
    ) -> None:
        for key in list(state_dict.keys()):
            if not key.startswith(prefix):
                continue
            rel = key[len(prefix) :]
            if any((rel.startswith(f"{obs}.") for obs in LEGACY_OBSOLETE_CB_MODULES)):
                state_dict.pop(key, None)
                continue
            for old_mod, new_mod in LEGACY_CB_TO_PD_MAP.items():
                if rel.startswith(f"{old_mod}."):
                    new_key = f"{prefix}{new_mod}.{rel[len(old_mod) + 1 :]}"
                    val = state_dict.pop(key)
                    if new_key not in state_dict:
                        state_dict[new_key] = val
                    break

    ap._register_load_state_dict_pre_hook(_pre_hook)
    ap._pd_load_pre_hook_registered = True


def attach_physical_dynamics(
    ap: nn.Module,
    cfg: PhysicalDynamicsConfig | dict[str, Any] | None = None,
    *,
    l_max: int | None = None,
    h_max: int | None = None,
    field_dim: int | None = None,
) -> nn.Module:
    """Attach the 9 canonical ``pd_*`` modules onto an AdaRMS ``ActionProcessor``."""
    pd_cfg = (
        resolve_physical_dynamics_config(cfg)
        if cfg is not None
        else PhysicalDynamicsConfig(enabled=True)
    )
    L = int(pd_cfg.l_max if l_max is None else l_max)
    H_max = int(pd_cfg.h_max if h_max is None else h_max)
    D = int(pd_cfg.field_dim if field_dim is None else field_dim)
    if not getattr(ap.config, "proj_with_mask", True):
        raise ValueError(
            "Physical Dynamics requires proj_with_mask=True (w1 expects [value ; mask])"
        )
    if not getattr(ap.config, "use_adarms", False):
        raise ValueError(
            "Physical Dynamics requires the AdaRMS action expert (use_adarms=True)"
        )
    if int(ap.action_dim) != D:
        raise ValueError(
            f"Physical Dynamics field_dim={D} must match action_processor.action_dim={ap.action_dim}"
        )
    H = int(ap.action_hidden_size)
    ap.pd_l_max = L
    ap.pd_h_max = H_max
    ap.pd_field_dim = D
    ap.pd_dual = True
    ap.pd_r_input = "known"
    ap.pd_r_init = "copy_s"
    ap.pd_w1_R = nn.Linear(2 * D, H, bias=False)
    ap.pd_out_R = nn.Linear(H, D, bias=False)
    ap.pd_role = nn.Linear(2 * N_ROLES, H, bias=False)
    ap.pd_task = nn.Embedding(N_TASKS, H)
    ap.pd_offset = nn.Embedding(L + H_max + 1, H)
    ap.pd_kind = nn.Embedding(N_KINDS, H)
    ap.pd_compact_sr_tokens = pd_cfg.compact_sr_tokens
    if not pd_cfg.drop_g_and_ctrl:
        ap.pd_g = nn.Linear(2 * G_DIM, H, bias=False)
        ap.pd_ctrl = nn.Embedding(N_CTRL, H)
    ap.pd_field = nn.Embedding(N_FIELDS, H)
    reset_physical_dynamics_parameters(ap)
    _install_ap_load_pre_hook(ap)
    return ap


@torch.no_grad()
def reset_physical_dynamics_parameters(ap: nn.Module) -> None:
    """Zero-initialize all ``pd_*`` parameter weights."""
    for name in PD_PARAM_NAMES:
        mod = getattr(ap, name, None)
        if mod is not None and hasattr(mod, "weight"):
            mod.weight.zero_()


def find_physical_dynamics_processor(model: nn.Module) -> nn.Module | None:
    """Return the ``ActionProcessor`` carrying Physical Dynamics parameters, or ``None``."""
    raw = model
    while hasattr(raw, "module"):
        raw = raw.module
    for mod in raw.modules():
        if hasattr(mod, "pd_field") and hasattr(mod, "pd_w1_R"):
            return mod
    return None


def copy_s_into_state_dict(
    state_dict: dict[str, Any], ap: nn.Module | None
) -> list[str]:
    """Warm-start ``pd_w1_R`` / ``pd_out_R`` from ``w1`` / ``action_proj_back`` when absent.

    Must be called AFTER ``remap_legacy_cb_state_dict`` so legacy ``cb_w1_R`` / ``cb_out_R``
    weights are preserved rather than overwritten by ``w1`` / ``action_proj_back``.
    """
    if ap is None or getattr(ap, "pd_r_init", None) != "copy_s":
        return []
    added: list[str] = []
    for src_sfx, dst_sfx in _COPY_S_PAIRS:
        alt_src_sfx = src_sfx.replace("action_processor.", "action_preprocessor.")
        alt_dst_sfx = dst_sfx.replace("action_processor.", "action_preprocessor.")
        if any((k.endswith(dst_sfx) or k.endswith(alt_dst_sfx) for k in state_dict)):
            continue
        src_keys = [k for k in state_dict if k.endswith(src_sfx)]
        (matched_sfx, target_sfx) = (src_sfx, dst_sfx)
        if not src_keys:
            src_keys = [k for k in state_dict if k.endswith(alt_src_sfx)]
            (matched_sfx, target_sfx) = (alt_src_sfx, alt_dst_sfx)
        if len(src_keys) != 1:
            raise KeyError(
                f"Physical Dynamics copy_s warm-start requires one '*{src_sfx}' key in checkpoint, found {len(src_keys)}"
            )
        dst_key = src_keys[0][: -len(matched_sfx)] + target_sfx
        state_dict[dst_key] = state_dict[src_keys[0]].clone()
        added.append(dst_key)
    return added


def physical_dynamics_param_names(ap_prefix: str = "action_processor.") -> list[str]:
    """Parameter-name substrings for the Physical Dynamics / action-head LR group."""
    return [ap_prefix + "pd_", ap_prefix + "w1.", ap_prefix + "action_proj_back."]


def _autocast_fp32(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float32)
    return nullcontext()


def _phi(ap: nn.Module, tau: torch.Tensor) -> torch.Tensor:
    (B, R) = tau.shape
    emb = ap.time_embed(tau.reshape(-1).float())
    return emb.reshape(B, R, emb.shape[-1]).to(torch.float32)


def _time_path(ap: nn.Module, phi: torch.Tensor) -> torch.Tensor:
    t = phi.to(dtype=ap.time_mlp_in.weight.dtype)
    t = ap.act_fn(ap.time_mlp_in(t))
    return ap.act_fn(ap.time_mlp_out(t))


def embed_rows(
    ap: nn.Module,
    z: torch.Tensor,
    active: torch.Tensor,
    tau: torch.Tensor,
    role: torch.Tensor,
    kind: torch.Tensor,
    offset: torch.Tensor,
    task: torch.Tensor,
    G: torch.Tensor,
    G_mask: torch.Tensor,
    ctrl: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute dual-token Physical Dynamics embeddings and AdaRMS conditions ``[B, 2*R, H]``.

    Every submodule on ``ap`` executes once per forward pass (even when ``B == 0``) so
    FSDP2 / Pure-DMuon collectives remain strictly aligned across heterogeneous DP ranks.
    """
    with _autocast_fp32(z.device):
        (B, R) = role.shape[:2]
        wdt = ap.w1.weight.dtype
        zS = torch.cat([z[:, :, 0], active[:, :, 0].to(z.dtype)], dim=-1).to(wdt)
        zR = torch.cat([z[:, :, 1], active[:, :, 1].to(z.dtype)], dim=-1).to(
            ap.pd_w1_R.weight.dtype
        )
        s_in = ap.w1(zS)
        r_in = ap.pd_w1_R(zR)
        r_in = r_in * (role[..., 1] == ROLE_KNOWN).unsqueeze(-1).to(r_in.dtype)
        phi_flat = _phi(ap, tau.reshape(B, 2 * R).float())
        phi = phi_flat.reshape(B, R, 2, phi_flat.shape[-1])
        cond = _time_path(ap, phi)
        oh = F.one_hot(role.long().clamp(0, N_ROLES - 1), N_ROLES)
        zero = torch.zeros_like(oh[..., 0, :])
        role_in = torch.stack(
            [
                torch.cat([oh[..., 0, :], zero], dim=-1),
                torch.cat([zero, oh[..., 1, :]], dim=-1),
            ],
            dim=2,
        )
        e_role = ap.pd_role(role_in.to(ap.pd_role.weight.dtype))
        off_idx = (offset.long() + int(ap.pd_l_max)).clamp(
            0, ap.pd_offset.num_embeddings - 1
        )
        e_task = ap.pd_task(task.long())
        e_kind = ap.pd_kind(kind.long())
        common = e_task + ap.pd_offset(off_idx) + e_kind
        field = ap.pd_field(
            torch.arange(N_FIELDS, device=role.device).expand(B, R, N_FIELDS)
        )
        h = (
            torch.stack([s_in, r_in.to(s_in.dtype)], dim=2)
            + e_role
            + common.unsqueeze(2)
            + field
        )
        g_in = torch.cat([G, G_mask.to(G.dtype)], dim=-1).to(ap.pd_g.weight.dtype)
        h_g = ap.pd_g(g_in)[:, None, :] + ap.pd_ctrl(ctrl.long()) + e_kind + e_task
        h_S = torch.where((kind == KIND_G)[..., None], h_g, h[:, :, 0])
        h = torch.stack([h_S, h[:, :, 1]], dim=2)
    return (h.flatten(1, 2), cond.flatten(1, 2))


def output_heads(
    ap: nn.Module, h_rows: torch.Tensor, *, pd=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project dense or compact dual-token hidden states ``[B, T, >=H]`` to ``(x_S, x_R)`` each ``[B, R, D]`` fp32."""
    with _autocast_fp32(h_rows.device):
        x = h_rows[..., : ap.action_hidden_size].to(torch.float32)
        if ap.pd_compact_sr_tokens:
            # Both projections operate on the same compact stream. Scatter each
            # field into physical rows so the Euler update stays in row space.
            row = pd["pd_tok_row"].long().clamp_min(0)
            field = pd["pd_tok_field"]
            valid = pd["pd_tok_valid"]
            outputs = []
            for index, head in enumerate((ap.action_proj_back, ap.pd_out_R)):
                projected = head(x.to(head.weight.dtype)).float()
                mask = (valid & (field == index)).unsqueeze(-1)
                dense = projected.new_zeros(
                    (*pd["pd_role"].shape[:2], projected.size(-1))
                )
                outputs.append(
                    dense.scatter_add(
                        1, row.unsqueeze(-1).expand_as(projected), projected * mask
                    )
                )
            return outputs[0], outputs[1]
        x = x.reshape(*x.shape[:-2], x.shape[-2] // 2, 2, x.shape[-1])
        (x_S_in, x_R_in) = (x[..., 0, :], x[..., 1, :])
        out_S = ap.action_proj_back(x_S_in.to(ap.action_proj_back.weight.dtype)).float()
        out_R = ap.pd_out_R(x_R_in.to(ap.pd_out_R.weight.dtype)).float()
    return (out_S, out_R)


def embed_compact(ap, pd, z, tau):
    """Construct PD Clean tokens for active state and command slots only."""
    with _autocast_fp32(z.device):
        row = pd["pd_tok_row"].long().clamp_min(0)
        field = pd["pd_tok_field"].long()
        batch = torch.arange(z.shape[0], device=z.device)[:, None]
        slots = batch, row, field
        values = z[slots]
        active = pd["pd_dim_valid"][slots]
        role = pd["pd_role"][slots].long()
        features = torch.cat((values, active.to(values.dtype)), dim=-1)
        state = ap.w1(features.to(ap.w1.weight.dtype))
        command = ap.pd_w1_R(features.to(ap.pd_w1_R.weight.dtype))
        # Generated R receives time and role conditioning, not a known command.
        command = command * (role == ROLE_KNOWN).unsqueeze(-1)
        is_state = (field == 0).unsqueeze(-1)
        values = torch.where(is_state, state, command.to(state.dtype))
        cond = _time_path(ap, _phi(ap, tau[slots].float()))
        one_hot = F.one_hot(role, N_ROLES)
        zeros = torch.zeros_like(one_hot)
        roles = torch.where(
            is_state, torch.cat((one_hot, zeros), -1), torch.cat((zeros, one_hot), -1)
        )
        offset = pd["pd_offset"][batch, row].long() + ap.pd_l_max
        hidden = (
            values
            + ap.pd_role(roles.to(ap.pd_role.weight.dtype))
            + ap.pd_task(pd["pd_task"][batch, row].long())
            + ap.pd_offset(offset)
            + ap.pd_kind(pd["pd_kind"][batch, row].long())
            + ap.pd_field(field)
        )
        return hidden * pd["pd_tok_valid"].unsqueeze(-1), cond
