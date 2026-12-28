"""Physical Dynamics glue for Qwen3.5 VLA forward, layout rewrite, and loss."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Mapping
from typing import Any

import torch

from wall_x.model.physical_dynamics.config import (
    effective_grip_loss_weight,
    resolve_physical_dynamics_config,
)
from wall_x.model.physical_dynamics.layout import (
    action_spans,
    check,
    flow_positions,
    flow_startend,
    packed_action_spans,
)
from wall_x.model.physical_dynamics.loss import (
    aggregate,
    channel_entries,
    dataset_channel_entries,
    field_block_loss,
    mean_valid_samples,
    per_task_logs,
    row6d_to_R_torch,
    row6d_valid_torch,
    x_hat_fields,
)
from wall_x.model.physical_dynamics.rows import (
    DEFAULT_FIELD_DIM,
    G_DIM,
    KIND_G,
    ROLE_ABSENT,
    ROLE_GEN,
    ROLE_KNOWN,
    embed_compact,
    embed_rows,
    output_heads,
)
from wall_x.utils.constant import is_action_dataset_name

logger = logging.getLogger(__name__)

PD_BATCH_SUFFIXES: tuple[str, ...] = (
    "values",
    "role",
    "dim_valid",
    "label",
    "block_id",
    "row_valid",
    "known",
    "key_hidden",
    "kind",
    "offset",
    "task",
    "pos",
    "block_tau",
    "block_weight",
    "block_task",
    "G",
    "G_mask",
    "ctrl",
    "block_H",
)

_DS_WARNED = [False]
_GRIP_LOGGED = [False]


def extract_pd_batch(
    batch_or_kwargs: dict[str, Any],
    *,
    pop: bool = False,
) -> dict[str, Any]:
    """Extract ``pd_*`` tensors in O(1) zero-copy, falling back to legacy ``cb_*`` keys."""
    out: dict[str, Any] = {}
    keys = list(batch_or_kwargs.keys())
    for k in keys:
        if k.startswith("pd_"):
            val = batch_or_kwargs.pop(k) if pop else batch_or_kwargs[k]
            if val is not None:
                out[k] = val
    for k in keys:
        if k.startswith("cb_"):
            val = batch_or_kwargs.pop(k) if pop else batch_or_kwargs[k]
            if val is not None:
                pd_key = "pd_" + k[3:]
                if pd_key not in out:
                    out[pd_key] = val
    return out


def empty_pd(
    device: torch.device, field_dim: int = DEFAULT_FIELD_DIM
) -> dict[str, torch.Tensor]:
    """Build a 0-sample, 1-padded-row PD batch so VQA-only DP ranks run identical modules."""
    D = int(field_dim)

    def z(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros(*shape, dtype=dtype, device=device)

    return {
        "pd_values": z(0, 1, 2, D),
        "pd_role": z(0, 1, 2, dtype=torch.long),
        "pd_dim_valid": z(0, 1, 2, D, dtype=torch.bool),
        "pd_label": z(0, 1, 2, D, dtype=torch.bool),
        "pd_block_id": z(0, 1, dtype=torch.long),
        "pd_row_valid": z(0, 1, dtype=torch.bool),
        "pd_known": z(0, 1, dtype=torch.bool),
        "pd_key_hidden": z(0, 1, dtype=torch.bool),
        "pd_kind": z(0, 1, dtype=torch.long),
        "pd_offset": z(0, 1, dtype=torch.long),
        "pd_task": z(0, 1, dtype=torch.long),
        "pd_pos": z(0, 1, dtype=torch.long),
        "pd_block_tau": z(0, 1),
        "pd_block_weight": z(0, 1),
        "pd_block_task": z(0, 1, dtype=torch.long),
        "pd_G": z(0, G_DIM),
        "pd_G_mask": z(0, G_DIM, dtype=torch.bool),
        "pd_ctrl": z(0, 1, dtype=torch.long),
        "pd_block_H": z(0, 1, dtype=torch.long),
    }


def row_tau(pd: Mapping[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    """Compute per-(row, field) flow time ``[n, R, 2]``: known -> 1, gen -> block_tau, absent -> 0."""
    role = pd["pd_role"].to(device).long()
    bid = pd["pd_block_id"].to(device).long().clamp(min=0)
    btau = pd["pd_block_tau"].to(device).float().gather(1, bid).unsqueeze(-1)
    return torch.where(
        role == ROLE_KNOWN,
        torch.ones_like(btau),
        torch.where(role == ROLE_GEN, btau, torch.zeros_like(btau)),
    )


def embed(
    ap,
    pd: Mapping[str, torch.Tensor],
    z: torch.Tensor,
    tau: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute dense or compact dual-token embeddings and AdaRMS conditions ``[n, T, H]``."""
    if ap.pd_compact_sr_tokens:
        return embed_compact(ap, pd, z, tau)
    dv = pd["pd_dim_valid"].to(device).bool()
    role = pd["pd_role"].to(device).long()
    bid = pd["pd_block_id"].to(device).long().clamp(min=0)
    ctrl = pd["pd_ctrl"].to(device).long().gather(1, bid)
    return embed_rows(
        ap,
        z,
        dv,
        tau,
        role,
        pd["pd_kind"].to(device),
        pd["pd_offset"].to(device),
        pd["pd_task"].to(device),
        pd["pd_G"].to(device).float(),
        pd["pd_G_mask"].to(device),
        ctrl,
    )


def prepare(
    ap,
    pd: Mapping[str, torch.Tensor],
    device: torch.device,
    generator: torch.Generator | None = None,
    *,
    pre_state: Mapping[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Sample flow noise, build ``z``, and embed dual tokens for training / validation."""
    pd_norm = extract_pd_batch(dict(pd), pop=False) if "pd_values" not in pd else pd
    if pre_state is not None:
        h, cond = embed(ap, pd_norm, pre_state["z"], pre_state["tau"], device)
        return h, cond, dict(pre_state)
    x = pd_norm["pd_values"].to(device).float()
    dv = pd_norm["pd_dim_valid"].to(device).bool()
    role = pd_norm["pd_role"].to(device).long()
    tau = row_tau(pd_norm, device)
    eps = torch.randn(x.shape, device=device, dtype=x.dtype, generator=generator)
    gen = (role == ROLE_GEN).unsqueeze(-1) & dv
    known = (role == ROLE_KNOWN).unsqueeze(-1) & dv
    t = tau.unsqueeze(-1)
    z = torch.where(
        gen,
        (1.0 - t) * eps + t * x,
        torch.where(known, x, torch.zeros_like(x)),
    )
    h, cond = embed(ap, pd_norm, z, tau, device)
    state = {"x": x, "z": z, "tau": tau, "role": role, "dv": dv}
    return h, cond, state


def r_param(vla_config: Any = None) -> str:
    """Return the canonical prediction parameterization for the R head ('x')."""
    del vla_config
    return "x"


def s_param(vla_config: Any = None) -> str:
    """Return the prediction parameterization for the S head ('x' when use_x_pred=True)."""
    if vla_config is None:
        return "x"
    if isinstance(vla_config, Mapping):
        return "x" if bool(vla_config.get("use_x_pred", True)) else "v"
    return "x" if bool(getattr(vla_config, "use_x_pred", True)) else "v"


def layout_args(pd: Mapping[str, torch.Tensor], dual: bool = True) -> dict[str, Any]:
    """Build dual-token layout metadata for FlashMask / SDPA and mRoPE position rewrites."""
    if not dual:
        raise NotImplementedError(
            "Physical Dynamics canonical architecture only supports dual=True token layout"
        )
    pd_norm = extract_pd_batch(dict(pd), pop=False) if "pd_block_id" not in pd else pd
    rv = pd_norm["pd_row_valid"].bool()
    if "pd_tok_row" in pd_norm:
        row = pd_norm["pd_tok_row"].long().clamp_min(0)
        valid = pd_norm["pd_tok_valid"].bool()

        def gather(name, fill=0):
            values = pd_norm["pd_" + name].gather(1, row)
            return values.masked_fill(~valid, fill)

        return {
            "block_id": gather("block_id", -1),
            "known": gather("known").bool(),
            "key_hidden": gather("key_hidden").bool(),
            "pos": gather("pos"),
            "row_valid": valid,
            "n_blocks": pd_norm["pd_block_tau"].size(1),
        }
    has_r = (
        rv
        & (pd_norm["pd_kind"] != KIND_G)
        & (pd_norm["pd_role"][..., 1].long() != ROLE_ABSENT)
    )
    return {
        "block_id": pd_norm["pd_block_id"].repeat_interleave(2, dim=1),
        "known": pd_norm["pd_known"].repeat_interleave(2, dim=1),
        "key_hidden": pd_norm["pd_key_hidden"].repeat_interleave(2, dim=1),
        "pos": pd_norm["pd_pos"].repeat_interleave(2, dim=1),
        "row_valid": torch.stack([rv, has_r], dim=-1).flatten(1),
        "n_blocks": int(pd_norm["pd_block_tau"].shape[1]),
    }


def pack_action_stream(
    tensor: torch.Tensor,
    lens: torch.Tensor,
) -> torch.Tensor:
    """Pack ``[n_rows, r_tokens, H]`` into ``[1, sum(lens), H]`` for packed sequences."""
    lens_list = lens.detach().cpu().tolist()
    H = tensor.shape[-1]
    if not lens_list:
        return tensor.new_zeros((1, 0, H)) + 0.0 * tensor.sum()
    pieces = [tensor[j, : int(length)] for j, length in enumerate(lens_list)]
    return torch.cat(pieces, dim=0).unsqueeze(0)


def unpack_action_stream(
    packed: torch.Tensor,
    lens: torch.Tensor,
    n_rows: int,
    r_tokens: int,
) -> torch.Tensor:
    """Unpack ``[1, sum(lens), H]`` back into ``[n_rows, r_tokens, H]``."""
    H = packed.shape[-1]
    out = packed.new_zeros((n_rows, r_tokens, H))
    lens_list = lens.detach().cpu().tolist()
    if not lens_list:
        # Preserve autograd connection on 0-row VQA packed batches.
        return out + 0.0 * packed.sum()
    flat = packed.squeeze(0)
    cursor = 0
    for j, length in enumerate(lens_list):
        length = int(length)
        out[j, :length] = flat[cursor : cursor + length]
        cursor += length
    return out


def _action_rows(action_mask: torch.Tensor, n_rows: int) -> torch.Tensor:
    has = action_mask.any(dim=1)
    check(
        has.sum() == n_rows,
        "physical_dynamics: batch rows carrying action tokens do not match pd rows",
    )
    if n_rows == 0:
        return torch.zeros((0,), dtype=torch.long, device=action_mask.device)
    return torch.argsort((~has).to(torch.int8), stable=True)[:n_rows]


def apply_mask(
    startend: torch.Tensor,
    action_mask: torch.Tensor,
    lay: Mapping[str, Any],
    *,
    pack_seq_lens=None,
) -> torch.Tensor:
    """Rewrite FlashMask ``startend`` columns on Physical Dynamics flow tokens."""
    dev = startend.device
    n_rows = int(lay["block_id"].shape[0])
    r_tokens = int(lay["block_id"].shape[1])
    packed_spans = lay.get("packed_spans")
    if packed_spans is None and pack_seq_lens is not None:
        packed_spans = packed_action_spans(
            action_mask,
            pack_seq_lens,
            n_rows=n_rows,
            r_tokens=r_tokens,
            row_valid=lay["row_valid"],
        )
    if packed_spans is not None:
        rows, starts, lens = packed_spans
        return flow_startend(
            startend,
            starts.to(dev),
            rows.to(dev),
            lay["block_id"].to(dev),
            lay["known"].to(dev),
            lay["key_hidden"].to(dev),
            lay["row_valid"].to(dev),
            lay["n_blocks"],
            lens=lens.to(dev),
        )
    rows = _action_rows(action_mask, n_rows)
    starts = action_spans(action_mask, rows, r_tokens)
    return flow_startend(
        startend,
        starts,
        rows,
        lay["block_id"].to(dev),
        lay["known"].to(dev),
        lay["key_hidden"].to(dev),
        lay["row_valid"].to(dev),
        lay["n_blocks"],
    )


def apply_positions(
    position_ids: torch.Tensor,
    action_mask: torch.Tensor,
    lay: Mapping[str, Any],
    *,
    pack_seq_lens=None,
) -> torch.Tensor:
    """Rewrite mRoPE ``position_ids`` on Physical Dynamics flow tokens."""
    dev = position_ids.device
    n_rows = int(lay["block_id"].shape[0])
    r_tokens = int(lay["block_id"].shape[1])
    packed_spans = lay.get("packed_spans")
    if packed_spans is None and pack_seq_lens is not None:
        packed_spans = packed_action_spans(
            action_mask,
            pack_seq_lens,
            n_rows=n_rows,
            r_tokens=r_tokens,
            row_valid=lay["row_valid"],
        )
    if packed_spans is not None:
        rows, starts, lens = packed_spans
        return flow_positions(
            position_ids,
            starts.to(dev),
            rows.to(dev),
            lay["pos"].to(dev),
            lens=lens.to(dev),
        )
    rows = _action_rows(action_mask, n_rows)
    starts = action_spans(action_mask, rows, r_tokens)
    return flow_positions(position_ids, starts, rows, lay["pos"].to(dev))


_EX_ZERO_VX_NORM = -0.447741
_EX_ZERO_WZ_NORM = -0.004196
_EX_VX_HALF_SPAN_MMS = 409.446


def _populate_ex001_monitor_channels(
    *,
    ch_sum: dict[str, torch.Tensor],
    ch_cnt: dict[str, torch.Tensor],
    x_S: torch.Tensor,
    x_R: torch.Tensor,
    state: Mapping[str, torch.Tensor],
    pd_norm: Mapping[str, torch.Tensor],
    act_names: list[str] | None,
) -> None:
    """Populate sync-free EX001 diagnostic ``(sum, count)`` channels."""
    with torch.no_grad():
        dev = x_S.device
        x_gt = state["x"].detach().float()
        B = int(x_gt.shape[0])
        if B <= 0 or x_gt.shape[-1] < 26:
            return
        if act_names is not None and len(act_names) == B:
            is_ex_fam = torch.tensor(
                [str(dn).split("/", 1)[0] == "ex_normal" for dn in act_names],
                device=dev,
                dtype=torch.bool,
            )
        else:
            is_ex_fam = torch.zeros((B,), device=dev, dtype=torch.bool)

        dv_s = state["dv"][:, :, 0, :]
        lbl_s = pd_norm["pd_label"][:, :, 0, :].to(dev).bool()
        gen_s = (state["role"][:, :, 0] == ROLE_GEN) & (
            pd_norm["pd_block_id"].to(dev) >= 0
        )
        sup_s = gen_s.unsqueeze(-1) & dv_s & lbl_s

        has_body = dv_s[:, :, 20:26].any(dim=(1, 2))
        is_ex26 = is_ex_fam & has_body
        is_exdesk20 = is_ex_fam & (~has_body)

        ch_sum["physical_dynamics/ex001_26d_batch_share_flow"] = is_ex26.to(
            torch.float32
        ).sum()
        ch_cnt["physical_dynamics/ex001_26d_batch_share_flow"] = torch.tensor(
            float(B), device=dev, dtype=torch.float32
        )

        x_hat = x_hat_fields(
            x_S.detach(), x_R.detach(), state["z"].detach(), state["tau"].detach()
        )[:, :, 0, :].float()
        x_clean = torch.where(sup_s, x_gt[:, :, 0, :], torch.zeros_like(x_hat))
        sq_s = torch.where(sup_s, (x_hat - x_clean) ** 2, torch.zeros_like(x_hat))

        ex26_arm_m = sup_s[:, :, :20] & is_ex26[:, None, None]
        desk_arm_m = sup_s[:, :, :20] & is_exdesk20[:, None, None]
        ch_sum["physical_dynamics/ex001_26d_arm20_flow"] = torch.where(
            ex26_arm_m, sq_s[:, :, :20], 0.0
        ).sum()
        ch_cnt["physical_dynamics/ex001_26d_arm20_flow"] = ex26_arm_m.to(
            torch.float32
        ).sum()
        ch_sum["physical_dynamics/ex_desktop_20d_arm20_flow"] = torch.where(
            desk_arm_m, sq_s[:, :, :20], 0.0
        ).sum()
        ch_cnt["physical_dynamics/ex_desktop_20d_arm20_flow"] = desk_arm_m.to(
            torch.float32
        ).sum()

        vel_cols = (20, 22)
        zero_vel_norm = torch.tensor(
            [_EX_ZERO_VX_NORM, _EX_ZERO_WZ_NORM], device=dev, dtype=x_clean.dtype
        )
        vel_dev_abs = torch.where(
            sup_s[:, :, vel_cols],
            (x_clean[:, :, vel_cols] - zero_vel_norm).abs(),
            0.0,
        )
        row_max_vel = vel_dev_abs.amax(dim=(1, 2))
        is_ex26_static = is_ex26 & (row_max_vel < 0.04)
        is_ex26_mobile = is_ex26 & (row_max_vel >= 0.10)

        st_vel_m = sup_s[:, :, vel_cols] & is_ex26_static[:, None, None]
        mb_vel_m = sup_s[:, :, vel_cols] & is_ex26_mobile[:, None, None]
        ch_sum["physical_dynamics/ex001_static_base_hold_flow"] = torch.where(
            st_vel_m, sq_s[:, :, vel_cols], 0.0
        ).sum()
        ch_cnt["physical_dynamics/ex001_static_base_hold_flow"] = st_vel_m.to(
            torch.float32
        ).sum()

        st_vx_m = sup_s[:, :, 20] & is_ex26_static[:, None]
        vx_err_mms = (x_hat[:, :, 20] - x_clean[:, :, 20]).abs() * _EX_VX_HALF_SPAN_MMS
        ch_sum["physical_dynamics/ex001_static_base_err_mms_flow"] = torch.where(
            st_vx_m, vx_err_mms, 0.0
        ).sum()
        ch_cnt["physical_dynamics/ex001_static_base_err_mms_flow"] = st_vx_m.to(
            torch.float32
        ).sum()

        ch_sum["physical_dynamics/ex001_mobile_cmdvel_flow"] = torch.where(
            mb_vel_m, sq_s[:, :, vel_cols], 0.0
        ).sum()
        ch_cnt["physical_dynamics/ex001_mobile_cmdvel_flow"] = mb_vel_m.to(
            torch.float32
        ).sum()

        lh_m = sup_s[:, :, 23:26] & is_ex26[:, None, None]
        ch_sum["physical_dynamics/ex001_lift_head_flow"] = torch.where(
            lh_m, sq_s[:, :, 23:26], 0.0
        ).sum()
        ch_cnt["physical_dynamics/ex001_lift_head_flow"] = lh_m.to(torch.float32).sum()

        p_m = sup_s[:, :, 25] & is_ex26_static[:, None] & (x_clean[:, :, 25] > -0.45)
        neg_p_viol = p_m & (x_hat[:, :, 25] < -0.68)
        ch_sum["physical_dynamics/ex001_pred_neg_pitch_rate_flow"] = neg_p_viol.to(
            torch.float32
        ).sum()
        ch_cnt["physical_dynamics/ex001_pred_neg_pitch_rate_flow"] = p_m.to(
            torch.float32
        ).sum()

        gt_nL = torch.linalg.norm(x_clean[:, :, 0:3], dim=-1)
        ht_nL = torch.linalg.norm(x_hat[:, :, 0:3], dim=-1)
        gt_nR = torch.linalg.norm(x_clean[:, :, 10:13], dim=-1)
        ht_nR = torch.linalg.norm(x_hat[:, :, 10:13], dim=-1)
        gt_nM = torch.maximum(gt_nL, gt_nR)
        ht_nM = torch.where(gt_nL >= gt_nR, ht_nL, ht_nR)
        mov_m = (
            gen_s & is_ex26[:, None] & sup_s[:, :, 0] & sup_s[:, :, 10] & (gt_nM > 0.10)
        )
        ratio = (ht_nM / gt_nM.clamp(min=0.10)).clamp(0.0, 2.5)
        ch_sum["physical_dynamics/ex001_arm_amp_ratio_flow"] = torch.where(
            mov_m, ratio, 0.0
        ).sum()
        ch_cnt["physical_dynamics/ex001_arm_amp_ratio_flow"] = mov_m.to(
            torch.float32
        ).sum()


def loss(
    ap,
    action_hidden: torch.Tensor,
    state: Mapping[str, torch.Tensor],
    pd: Mapping[str, torch.Tensor],
    *,
    dataset_names=None,
    grip_loss_weight: float | None = None,
    vla_config=None,
    src_tags: list[str] | None = None,
    denoms_override: Mapping[str, torch.Tensor] | None = None,
):
    """Compute canonical Physical Dynamics x-space flow loss, optional geometric coupling, and channel logs."""
    pd_norm = extract_pd_batch(dict(pd), pop=False) if "pd_block_tau" not in pd else pd
    dev = action_hidden.device
    pd_cfg = resolve_physical_dynamics_config(vla_config)
    field_den_ov = (
        denoms_override.get("pd_field_den")
        if isinstance(denoms_override, Mapping)
        else None
    )
    if grip_loss_weight is None:
        grip_loss_weight = effective_grip_loss_weight(vla_config)
    else:
        grip_loss_weight = float(grip_loss_weight)

    if (
        isinstance(src_tags, list)
        and isinstance(dataset_names, list)
        and len(src_tags) == len(dataset_names)
        and any(src_tags)
    ):
        dataset_names = [
            (
                st
                if (
                    st
                    and dn
                    in ("ex_normal", "robotwin30_arx5", "rd_normal", "desktop_flexiv")
                )
                else dn
            )
            for dn, st in zip(dataset_names, src_tags)
        ]

    x_S, x_R = output_heads(ap, action_hidden, pd=pd_norm)
    K = int(pd_norm["pd_block_tau"].shape[1])
    lbl = pd_norm["pd_label"].to(dev).bool()
    bid = pd_norm["pd_block_id"].to(dev)
    args = (
        x_S,
        x_R,
        state["z"],
        state["x"],
        state["tau"],
        state["role"],
        state["dv"],
        lbl,
        bid,
        K,
    )
    bw = pd_norm["pd_block_weight"].to(dev)
    sums, cnts, sq = field_block_loss(*args, grip_loss_weight=1.0)
    flow_loss, logs = aggregate(sums, cnts, bw, field_den_override=field_den_ov)
    logs["pd_flow_loss_x"] = flow_loss.detach()

    sup = (
        (state["role"] == ROLE_GEN).unsqueeze(-1)
        & state["dv"]
        & lbl
        & (bid >= 0).unsqueeze(-1).unsqueeze(-1)
    )
    arm_w = pd_norm.get("pd_v22_arm_w")
    grip_stats: list[torch.Tensor] = []
    use_asym = pd_cfg.asym_pinch_mult != 1.0 or pd_cfg.asym_open_clearance_mult != 1.0
    wsums, wcnts = None, None
    if grip_loss_weight != 1.0:
        wsums, wcnts, _ = field_block_loss(
            *args,
            grip_loss_weight=grip_loss_weight,
            arm_w=arm_w,
            asym_pinch_mult=pd_cfg.asym_pinch_mult,
            asym_open_clearance_mult=pd_cfg.asym_open_clearance_mult,
            open_clearance_thresh=pd_cfg.open_clearance_thresh,
            grip_stats_out=grip_stats if use_asym else None,
        )
        flow_loss, _ = aggregate(wsums, wcnts, bw, field_den_override=field_den_ov)
        logs["pd_flow_loss_grip_weighted"] = flow_loss.detach()
        if not _GRIP_LOGGED[0]:
            _GRIP_LOGGED[0] = True
            logger.info(
                "[PhysicalDynamics] grip_loss_weight=%s (asym_pinch=%s, asym_open=%s) active on cols (9, 19); "
                "unweighted pd_flow_loss_x=%.6f, weighted flow_loss=%.6f",
                grip_loss_weight,
                pd_cfg.asym_pinch_mult,
                pd_cfg.asym_open_clearance_mult,
                float(logs["pd_flow_loss_x"].item()),
                float(flow_loss.detach().item()),
            )
    elif arm_w is not None and torch.is_tensor(arm_w):
        sums_sw, cnts_sw, _ = field_block_loss(*args, grip_loss_weight=1.0, arm_w=arm_w)
        flow_loss, _ = aggregate(sums_sw, cnts_sw, bw, field_den_override=field_den_ov)

    logs.update(per_task_logs(sums, cnts, pd_norm["pd_block_task"].to(dev)))
    ch_sum, ch_cnt = channel_entries(
        sums,
        cnts,
        pd_norm["pd_block_task"].to(dev),
        pd_norm["pd_block_H"].to(dev),
        sq=sq,
        sup=sup,
        wsums=wsums,
        wcnts=wcnts,
    )
    if use_asym:
        if len(grip_stats) == 6:
            ch_sum["physical_dynamics/asym_pinch_grip_flow"] = grip_stats[0]
            ch_cnt["physical_dynamics/asym_pinch_grip_flow"] = grip_stats[1]
            ch_sum["physical_dynamics/asym_pinch_uc_flow"] = grip_stats[2]
            ch_cnt["physical_dynamics/asym_pinch_uc_flow"] = grip_stats[3]
            ch_sum["physical_dynamics/asym_open_oc_flow"] = grip_stats[4]
            ch_cnt["physical_dynamics/asym_open_oc_flow"] = grip_stats[5]
        else:
            z0 = torch.zeros((), device=dev, dtype=torch.float32)
            ch_sum["physical_dynamics/asym_pinch_grip_flow"] = z0
            ch_cnt["physical_dynamics/asym_pinch_grip_flow"] = z0
            ch_sum["physical_dynamics/asym_pinch_uc_flow"] = z0
            ch_cnt["physical_dynamics/asym_pinch_uc_flow"] = z0
            ch_sum["physical_dynamics/asym_open_oc_flow"] = z0
            ch_cnt["physical_dynamics/asym_open_oc_flow"] = z0

    # Optional geometric coupling losses (virtual 3D fingertip + dual-jaw 3D span)
    need_tip = (
        pd_cfg.tip_loss_weight > 0.0
        and "pd_v22_arm_lo" in pd_norm
        and "pd_v22_arm_span" in pd_norm
        and "pd_v22_d_tcp" in pd_norm
    )
    need_jaw = (
        pd_cfg.dual_jaw_weight > 0.0
        and "pd_v22_arm_lo" in pd_norm
        and "pd_v22_arm_span" in pd_norm
        and "pd_v22_d_tcp" in pd_norm
    )
    if need_tip or need_jaw:
        x_hat = x_hat_fields(x_S, x_R, state["z"], state["tau"])
        x_gt = state["x"]
        d_tcp = torch.nan_to_num(
            pd_norm["pd_v22_d_tcp"].to(dev).float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        arm_lo = torch.nan_to_num(
            pd_norm["pd_v22_arm_lo"].to(dev).float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        arm_span = torch.nan_to_num(
            pd_norm["pd_v22_arm_span"].to(dev).float(), nan=1.0, posinf=1.0, neginf=1.0
        )
        r_is_pose = pd_norm.get("pd_v22_r_is_pose")
        r_pose_mask = (
            r_is_pose.to(dev).bool()
            if r_is_pose is not None
            else torch.ones(d_tcp.shape[0], device=dev, dtype=torch.bool)
        )
        # Mask invalid/unsupervised positions BEFORE any arithmetic or geometry ops so
        # NaN/±Inf in masked dims never leak 0.0 * NaN = NaN gradients in backward.
        sup_arm = sup[..., :20] & (bid >= 0).unsqueeze(-1).unsqueeze(-1)
        x_hat_arm_raw = x_hat[..., :20].float()
        x_hat_arm = torch.where(sup_arm, x_hat_arm_raw, torch.zeros_like(x_hat_arm_raw))
        x_gt_arm_raw = x_gt[..., :20].float()
        x_gt_arm = torch.nan_to_num(
            torch.where(sup_arm, x_gt_arm_raw, torch.zeros_like(x_gt_arm_raw)),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        raw_hat = (x_hat_arm + 1.0) * 0.5 * arm_span + arm_lo
        raw_gt = (x_gt_arm + 1.0) * 0.5 * arm_span + arm_lo

        if need_tip:
            has_lever = d_tcp.abs().sum(dim=-1) > 1e-6
            valid_row_tip = (bid >= 0) & has_lever.unsqueeze(1)
            lever_vec = d_tcp[:, None, None, :]
            tip_sq_sum = torch.zeros((bid.shape[0],), device=dev, dtype=torch.float32)
            tip_cnt = torch.zeros((bid.shape[0],), device=dev, dtype=torch.float32)
            tip_mm_sum = torch.zeros((), device=dev, dtype=torch.float32)
            tip_arms = torch.zeros((), device=dev, dtype=torch.float32)

            for arm_i, (p_st, r_st) in enumerate(((0, 3), (10, 13))):
                gt_rot_valid = row6d_valid_torch(raw_gt[..., r_st : r_st + 6])
                arm_sup = (
                    sup[..., p_st : p_st + 9].all(dim=-1)
                    & valid_row_tip.unsqueeze(-1)
                    & gt_rot_valid
                )
                arm_sup = arm_sup.clone()
                arm_sup[:, :, 1] = arm_sup[:, :, 1] & r_pose_mask.unsqueeze(1)
                arm_sup_u = arm_sup.unsqueeze(-1)

                p_hat_raw = raw_hat[..., p_st : p_st + 3]
                p_gt_raw = raw_gt[..., p_st : p_st + 3]
                r_hat_raw = raw_hat[..., r_st : r_st + 6]
                r_gt_raw = raw_gt[..., r_st : r_st + 6]
                p_hat = torch.where(arm_sup_u, p_hat_raw, torch.zeros_like(p_hat_raw))
                p_gt = torch.where(arm_sup_u, p_gt_raw, torch.zeros_like(p_gt_raw))
                R_hat = row6d_to_R_torch(
                    torch.where(arm_sup_u, r_hat_raw, torch.zeros_like(r_hat_raw))
                )
                R_gt = row6d_to_R_torch(
                    torch.where(arm_sup_u, r_gt_raw, torch.zeros_like(r_gt_raw))
                )

                off_hat = (R_hat * lever_vec.unsqueeze(-2)).sum(dim=-1)
                off_gt = (R_gt * lever_vec.unsqueeze(-2)).sum(dim=-1)
                tip_diff_m = (p_hat + off_hat) - (p_gt + off_gt)
                half_pos_span = (0.5 * arm_span[..., p_st : p_st + 3]).clamp(min=2.5e-3)
                tip_norm_sq = torch.where(
                    arm_sup, ((tip_diff_m / half_pos_span) ** 2).sum(dim=-1), 0.0
                )

                m_f = arm_sup.to(torch.float32)
                m_f_w = m_f
                if (
                    arm_w is not None
                    and torch.is_tensor(arm_w)
                    and arm_w.shape[:2] == m_f.shape[:2]
                ):
                    aw_i = torch.nan_to_num(
                        arm_w[:, :, arm_i : arm_i + 1].to(
                            device=dev, dtype=torch.float32
                        ),
                        nan=1.0,
                        posinf=1.0,
                        neginf=1.0,
                    )
                    m_f_w = m_f * aw_i
                tip_sq_sum = tip_sq_sum + (tip_norm_sq * m_f_w).sum((1, 2))
                tip_cnt = tip_cnt + m_f.sum((1, 2)) * 3.0
                with torch.no_grad():
                    err_mm = torch.where(
                        arm_sup,
                        torch.linalg.norm(tip_diff_m.detach(), dim=-1) * 1000.0,
                        0.0,
                    )
                    tip_mm_sum = tip_mm_sum + (err_mm * m_f).sum()
                    tip_arms = tip_arms + m_f.sum()

            # Explicit denominators belong to a caller-managed reduction.
            override = (
                denoms_override.get("tip_cnt")
                if isinstance(denoms_override, Mapping)
                else None
            )
            if override is None:
                tip_loss = mean_valid_samples(tip_sq_sum, tip_cnt)
            else:
                den = override.to(dev)
                tip_loss = torch.where(
                    den > 0, tip_sq_sum.sum() / den.clamp(min=1.0), 0.0
                )
            tip_loss = tip_loss.to(flow_loss.dtype)
            tip_sq_sum, tip_cnt = tip_sq_sum.sum(), tip_cnt.sum()
            has_tip = tip_cnt > 0
            tip_err_mm = torch.where(
                has_tip,
                tip_mm_sum / tip_arms.clamp(min=1.0),
                torch.zeros((), device=dev, dtype=torch.float32),
            )
            flow_loss = flow_loss + float(pd_cfg.tip_loss_weight) * tip_loss
            logs["pd_tip_loss"] = tip_loss.detach()
            logs["pd_tip_err_mm"] = tip_err_mm.detach()
            ch_sum["physical_dynamics/tip_loss_flow"] = tip_sq_sum.detach().to(
                dtype=torch.float32
            )
            ch_cnt["physical_dynamics/tip_loss_flow"] = tip_cnt.detach().to(
                dtype=torch.float32
            )
            ch_sum["physical_dynamics/tip_err_mm_flow"] = tip_mm_sum.detach().to(
                dtype=torch.float32
            )
            ch_cnt["physical_dynamics/tip_err_mm_flow"] = tip_arms.detach().to(
                dtype=torch.float32
            )

        if need_jaw:
            dx_lever = d_tcp[:, 0]
            h_max_jaw = torch.where(
                dx_lever > 0.20,
                torch.full_like(dx_lever, 0.042),
                torch.where(
                    dx_lever > 0.15,
                    torch.full_like(dx_lever, 0.038),
                    torch.zeros_like(dx_lever),
                ),
            )
            has_jaw = h_max_jaw > 1e-6
            valid_row_jaw = (bid >= 0) & has_jaw.unsqueeze(1)
            h_max_view = h_max_jaw[:, None, None]
            jaw_sq_sum = torch.zeros((), device=dev, dtype=torch.float32)
            jaw_cnt = torch.zeros((), device=dev, dtype=torch.float32)
            jaw_mm_sum = torch.zeros((), device=dev, dtype=torch.float32)
            jaw_arms = torch.zeros((), device=dev, dtype=torch.float32)

            for arm_i, (p_st, r_st, g_col) in enumerate(((0, 3, 9), (10, 13, 19))):
                gt_rot_valid = row6d_valid_torch(raw_gt[..., r_st : r_st + 6])
                arm_sup = (
                    sup[..., p_st : p_st + 10].all(dim=-1)
                    & valid_row_jaw.unsqueeze(-1)
                    & gt_rot_valid
                )
                arm_sup = arm_sup.clone()
                arm_sup[:, :, 1] = arm_sup[:, :, 1] & r_pose_mask.unsqueeze(1)
                arm_sup_u = arm_sup.unsqueeze(-1)

                r_hat_raw = raw_hat[..., r_st : r_st + 6]
                r_gt_raw = raw_gt[..., r_st : r_st + 6]
                R_hat = row6d_to_R_torch(
                    torch.where(arm_sup_u, r_hat_raw, torch.zeros_like(r_hat_raw))
                )
                R_gt = row6d_to_R_torch(
                    torch.where(arm_sup_u, r_gt_raw, torch.zeros_like(r_gt_raw))
                )

                xg_hat_raw = x_hat_arm[..., g_col]
                xg_hat_n = torch.where(
                    arm_sup, xg_hat_raw, torch.zeros_like(xg_hat_raw)
                )
                xg_gt_raw = torch.nan_to_num(
                    x_gt[..., g_col].float(), nan=-1.0, posinf=-1.0, neginf=-1.0
                )
                xg_gt_n = torch.where(
                    arm_sup, xg_gt_raw, torch.full_like(xg_gt_raw, -1.0)
                )
                u_hat = ((xg_hat_n.clamp(-1.0, 1.05) + 1.0) * 0.5).clamp(0.0, 1.025)
                u_gt = ((xg_gt_n + 1.0) * 0.5).clamp(0.0, 1.0)

                h_hat_m = u_hat * h_max_view
                h_gt_m = u_gt * h_max_view
                ey_world_hat = R_hat[..., :, 1]
                ey_world_gt = R_gt[..., :, 1]

                span_diff_m = (
                    h_hat_m.unsqueeze(-1) * ey_world_hat
                    - h_gt_m.unsqueeze(-1) * ey_world_gt
                )
                half_pos_span = (0.5 * arm_span[..., p_st : p_st + 3]).clamp(min=2.5e-3)
                jaw_norm_sq = torch.where(
                    arm_sup, ((span_diff_m / half_pos_span) ** 2).sum(dim=-1), 0.0
                )

                m_f = arm_sup.to(torch.float32)
                m_f_w = m_f
                if (
                    arm_w is not None
                    and torch.is_tensor(arm_w)
                    and arm_w.shape[:2] == m_f.shape[:2]
                ):
                    aw_i = torch.nan_to_num(
                        arm_w[:, :, arm_i : arm_i + 1].to(
                            device=dev, dtype=torch.float32
                        ),
                        nan=1.0,
                        posinf=1.0,
                        neginf=1.0,
                    )
                    m_f_w = m_f * aw_i
                jaw_sq_sum = jaw_sq_sum + (jaw_norm_sq * m_f_w).sum()
                jaw_cnt = jaw_cnt + m_f.sum() * 3.0
                with torch.no_grad():
                    err_mm = torch.where(
                        arm_sup,
                        torch.linalg.norm(span_diff_m.detach(), dim=-1) * 1000.0,
                        0.0,
                    )
                    jaw_mm_sum = jaw_mm_sum + (err_mm * m_f).sum()
                    jaw_arms = jaw_arms + m_f.sum()

            jaw_den = (
                denoms_override["jaw_cnt"].to(dev)
                if (
                    isinstance(denoms_override, Mapping)
                    and denoms_override.get("jaw_cnt") is not None
                )
                else jaw_cnt
            )
            has_j = jaw_den > 0.0
            jaw_loss = torch.where(
                has_j,
                jaw_sq_sum / jaw_den.clamp(min=1.0),
                torch.zeros((), device=dev, dtype=torch.float32),
            ).to(flow_loss.dtype)
            jaw_err_mm = torch.where(
                has_j,
                jaw_mm_sum / jaw_arms.clamp(min=1.0),
                torch.zeros((), device=dev, dtype=torch.float32),
            )
            flow_loss = flow_loss + float(pd_cfg.dual_jaw_weight) * jaw_loss
            logs["pd_jaw_span_loss"] = jaw_loss.detach()
            logs["pd_jaw_span_err_mm"] = jaw_err_mm.detach()
            ch_sum["physical_dynamics/jaw_span_loss_flow"] = jaw_sq_sum.detach().to(
                dtype=torch.float32
            )
            ch_cnt["physical_dynamics/jaw_span_loss_flow"] = jaw_cnt.detach().to(
                dtype=torch.float32
            )
            ch_sum["physical_dynamics/jaw_span_err_mm_flow"] = jaw_mm_sum.detach().to(
                dtype=torch.float32
            )
            ch_cnt["physical_dynamics/jaw_span_err_mm_flow"] = jaw_arms.detach().to(
                dtype=torch.float32
            )

        ch_sum["physical_dynamics/total_flow_obj_flow"] = flow_loss.detach().to(
            dtype=torch.float32
        )
        ch_cnt["physical_dynamics/total_flow_obj_flow"] = torch.ones(
            (), device=dev, dtype=torch.float32
        )

    act_names: list[str] | None = None
    if dataset_names is not None and int(sums.shape[0]) > 0:
        act_names = [n for n in dataset_names if is_action_dataset_name(n)]
        if len(act_names) == int(sums.shape[0]):
            ds_sum, ds_cnt = dataset_channel_entries(sums, cnts, act_names)
            ch_sum.update(ds_sum)
            ch_cnt.update(ds_cnt)
        elif not _DS_WARNED[0]:
            _DS_WARNED[0] = True
            warnings.warn(
                f"physical_dynamics: {len(act_names)} action dataset names for "
                f"{int(sums.shape[0])} rows; per-dataset channels skipped"
            )

    if pd_cfg.enable_ex001_monitor:
        _populate_ex001_monitor_channels(
            ch_sum=ch_sum,
            ch_cnt=ch_cnt,
            x_S=x_S,
            x_R=x_R,
            state=state,
            pd_norm=pd_norm,
            act_names=act_names,
        )

    if denoms_override is not None:
        flow_loss = flow_loss + 0.0 * action_hidden.sum()

    return flow_loss, logs, ch_sum, ch_cnt
