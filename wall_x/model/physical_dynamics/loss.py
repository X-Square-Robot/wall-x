"""Physical Dynamics field-wise x-prediction loss, share-normalized aggregation, and channel logs."""

from __future__ import annotations

import torch

ROLE_GEN = 2
X_PRED_CLAMP = 0.05
GRIP_COLS: tuple[int, int] = (
    9,
    19,
)  # left_gripper (9) and right_gripper (19) in the >=20-D container
PD_HORIZONS: tuple[int, ...] = (8, 16, 32)
PD_TASKS: tuple[str, ...] = ("A", "B", "C", "D")


def x_hat_fields(
    x_S: torch.Tensor,
    x_R: torch.Tensor,
    z: torch.Tensor | None = None,
    tau: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stack canonical x-predicted Follow and Residual/Master fields ``[B, R, 2, D]``."""
    del z, tau
    return torch.stack([x_S, x_R], dim=2)


def velocity_fields(
    x_S: torch.Tensor,
    x_R: torch.Tensor,
    z: torch.Tensor,
    tau: torch.Tensor,
    clamp: float = X_PRED_CLAMP,
) -> torch.Tensor:
    """Convert x-predicted ``(x_S, x_R)`` into Euler ODE velocities ``[B, R, 2, D]``."""
    v_S = (x_S - z[:, :, 0]) / torch.clamp(1.0 - tau[..., 0:1], min=clamp)
    v_R = (x_R - z[:, :, 1]) / torch.clamp(1.0 - tau[..., 1:2], min=clamp)
    return torch.stack([v_S, v_R], dim=2)


def row6d_valid_torch(r6: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Return boolean mask ``[...]`` indicating non-degenerate row-major 6D rotation vectors."""
    r0 = r6[..., 0:3]
    r1 = r6[..., 3:6]
    n0_sq = (r0 * r0).sum(dim=-1)
    n1_sq = (r1 * r1).sum(dim=-1)
    cr = torch.linalg.cross(r0, r1, dim=-1)
    cr_sq = (cr * cr).sum(dim=-1)
    return (
        torch.isfinite(r6).all(dim=-1) & (n0_sq > eps) & (n1_sq > eps) & (cr_sq > eps)
    )


def row6d_to_R_torch(r6: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable Gram-Schmidt orthonormalization of row-major 6D rotation ``[..., 6] -> [..., 3, 3]``."""
    a0 = r6[..., 0:3].float()
    a1 = r6[..., 3:6].float()
    b0 = a0 / (a0.pow(2).sum(dim=-1, keepdim=True) + eps).sqrt()
    proj = (b0 * a1).sum(dim=-1, keepdim=True) * b0
    u1 = a1 - proj
    b1 = u1 / (u1.pow(2).sum(dim=-1, keepdim=True) + eps).sqrt()
    b2 = torch.linalg.cross(b0, b1, dim=-1)
    return torch.stack([b0, b1, b2], dim=-2)


def field_block_loss(
    x_S: torch.Tensor,
    x_R: torch.Tensor,
    z: torch.Tensor,
    x: torch.Tensor,
    tau: torch.Tensor,
    role: torch.Tensor,
    dim_valid: torch.Tensor,
    label: torch.Tensor,
    block_id: torch.Tensor,
    n_blocks: int,
    *,
    grip_loss_weight: float = 1.0,
    arm_w: torch.Tensor | None = None,
    asym_pinch_mult: float = 1.0,
    asym_open_clearance_mult: float = 1.0,
    open_clearance_thresh: float = -0.50,
    grip_stats_out: list | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-(sample, block, field) x-space squared error sums and element counts."""
    sup = (
        (role == ROLE_GEN).unsqueeze(-1)
        & dim_valid
        & label
        & (block_id >= 0).unsqueeze(-1).unsqueeze(-1)
    )
    x_hat = x_hat_fields(x_S, x_R, z, tau)
    x_hat_clean = torch.where(sup, x_hat, torch.zeros_like(x_hat))
    x_clean = torch.where(sup, x, torch.zeros_like(x))
    sq = (x_hat_clean - x_clean) ** 2
    sq = torch.where(sup, sq, torch.zeros_like(sq))

    has_arm_w = (
        arm_w is not None
        and torch.is_tensor(arm_w)
        and arm_w.shape[:2] == sq.shape[:2]
        and sq.shape[-1] >= 20
    )
    use_asym = grip_loss_weight != 1.0 and (
        asym_pinch_mult != 1.0 or asym_open_clearance_mult != 1.0
    )

    if not has_arm_w and not use_asym:
        if grip_loss_weight != 1.0:
            w_col = torch.ones(sq.shape[-1], device=sq.device, dtype=sq.dtype)
            for col in GRIP_COLS:
                if col < sq.shape[-1]:
                    w_col[col] = float(grip_loss_weight)
            per_row_field = (sq * w_col).sum(-1)
        else:
            per_row_field = sq.sum(-1)
    else:
        w_elem = torch.ones_like(sq)
        if has_arm_w:
            aw_dev = arm_w.to(device=sq.device, dtype=sq.dtype)
            w_elem[..., 0:9] = (
                aw_dev[:, :, 0:1].unsqueeze(-2).expand_as(w_elem[..., 0:9])
            )
            w_elem[..., 10:19] = (
                aw_dev[:, :, 1:2].unsqueeze(-2).expand_as(w_elem[..., 10:19])
            )
            if aw_dev.shape[-1] >= 3 and sq.shape[-1] >= 23:
                w_elem[..., 20:21] = (
                    aw_dev[:, :, 2:3].unsqueeze(-2).expand_as(w_elem[..., 20:21])
                )
                w_elem[..., 22:23] = (
                    aw_dev[:, :, 2:3].unsqueeze(-2).expand_as(w_elem[..., 22:23])
                )

        base_gw = float(grip_loss_weight)
        if not use_asym:
            for col in GRIP_COLS:
                if col < sq.shape[-1]:
                    w_elem[..., col] = base_gw
        else:
            valid_data = (
                (role == ROLE_GEN).unsqueeze(-1)
                & dim_valid
                & label
                & (block_id >= 0).unsqueeze(-1).unsqueeze(-1)
            )
            pinch_gw = float(grip_loss_weight * asym_pinch_mult)
            open_gw = float(grip_loss_weight * asym_open_clearance_mult)
            x_det = x.detach()
            xh_det = x_hat.detach()
            pinch_grip_sq_sum = torch.zeros((), device=sq.device, dtype=torch.float32)
            pinch_grip_cnt = torch.zeros((), device=sq.device, dtype=torch.float32)
            pinch_uc_sq_sum = torch.zeros((), device=sq.device, dtype=torch.float32)
            pinch_uc_cnt = torch.zeros((), device=sq.device, dtype=torch.float32)
            open_oc_sq_sum = torch.zeros((), device=sq.device, dtype=torch.float32)
            open_oc_cnt = torch.zeros((), device=sq.device, dtype=torch.float32)
            valid_blk_g = (block_id >= 0).unsqueeze(-1)

            for c in GRIP_COLS:
                if c >= sq.shape[-1]:
                    continue
                xg = x_det[..., c]
                xhg = xh_det[..., c]
                under_close = xhg > xg
                over_close = xhg < xg
                tight_target = xg < -0.70
                preload = (
                    valid_data[:, :, 0, c]
                    & valid_data[:, :, 1, c]
                    & (xg[:, :, 1] < xg[:, :, 0] - 0.05)
                )
                active_pinch = tight_target | preload.unsqueeze(-1)
                uc_trig = active_pinch & under_close
                open_target = (xg > float(open_clearance_thresh)) & (~active_pinch)
                oc_trig = open_target & over_close

                wc = torch.full_like(xg, base_gw, dtype=sq.dtype)
                if asym_pinch_mult != 1.0:
                    wc = torch.where(
                        uc_trig, torch.full_like(xg, pinch_gw, dtype=sq.dtype), wc
                    )
                if asym_open_clearance_mult != 1.0:
                    wc = torch.where(
                        oc_trig, torch.full_like(xg, open_gw, dtype=sq.dtype), wc
                    )
                w_elem[..., c] = wc

                if grip_stats_out is not None:
                    with torch.no_grad():
                        sg_c = sup[..., c] & valid_blk_g
                        sq_c = sq[..., c].detach().float()
                        pinch_grip_sq_sum = (
                            pinch_grip_sq_sum
                            + torch.where(sg_c, sq_c * wc.detach().float(), 0.0).sum()
                        )
                        pinch_grip_cnt = pinch_grip_cnt + sg_c.to(torch.float32).sum()
                        uc_c = sg_c & uc_trig
                        pinch_uc_sq_sum = (
                            pinch_uc_sq_sum + torch.where(uc_c, sq_c, 0.0).sum()
                        )
                        pinch_uc_cnt = pinch_uc_cnt + uc_c.to(torch.float32).sum()
                        oc_c = sg_c & oc_trig
                        open_oc_sq_sum = (
                            open_oc_sq_sum + torch.where(oc_c, sq_c, 0.0).sum()
                        )
                        open_oc_cnt = open_oc_cnt + oc_c.to(torch.float32).sum()

            if grip_stats_out is not None:
                grip_stats_out[:] = [
                    pinch_grip_sq_sum,
                    pinch_grip_cnt,
                    pinch_uc_sq_sum,
                    pinch_uc_cnt,
                    open_oc_sq_sum,
                    open_oc_cnt,
                ]
        per_row_field = (sq * w_elem).sum(-1)
    cnt_row_field = sup.sum(-1).to(sq.dtype)

    B = block_id.shape[0]
    bid = block_id.long().clamp(min=0)
    valid = (block_id >= 0).to(sq.dtype).unsqueeze(-1)
    sums = torch.zeros(B, n_blocks, 2, device=sq.device, dtype=sq.dtype)
    cnts = torch.zeros_like(sums)
    idx = bid.unsqueeze(-1).expand(-1, -1, 2)
    sums.scatter_add_(1, idx, per_row_field * valid)
    cnts.scatter_add_(1, idx, cnt_row_field * valid)
    return sums, cnts, sq


def aggregate(
    sums: torch.Tensor,
    cnts: torch.Tensor,
    block_weight: torch.Tensor,
    *,
    field_den_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Aggregate ``sums`` / ``cnts`` ``[B, K, 2]`` using canonical ``field_norm='share'``."""
    field_mean = sums / cnts.clamp(min=1.0)
    has_f = (cnts > 0).to(sums.dtype)
    n_f = has_f.sum(-1)
    has_b = (n_f > 0).to(sums.dtype)
    w = block_weight.to(sums.dtype) * has_b
    fw = (
        (w / w.sum(-1, keepdim=True).clamp(min=1e-12)).unsqueeze(-1)
        * has_f
        / n_f.clamp(min=1.0).unsqueeze(-1)
    )
    has_s = (w.sum(-1) > 0).to(sums.dtype)

    share = fw.sum(1)  # [B, 2]
    both = ((share[:, 0] > 0) & (share[:, 1] > 0)).to(sums.dtype)
    nb = both.sum()
    rho = torch.where(
        nb > 0,
        (share * both[:, None]).sum(0) / nb.clamp(min=1.0),
        share.sum(0) / has_s.sum().clamp(min=1.0),
    )
    field_den = share.sum(0).clamp(min=1e-12) / rho.clamp(min=1e-12)
    eff_den = (
        field_den_override.to(device=sums.device, dtype=sums.dtype)
        if field_den_override is not None
        else field_den
    )
    loss = ((fw * field_mean).sum(dim=(0, 1)) / eff_den).sum()

    with torch.no_grad():
        tot = cnts.sum(dim=(0, 1)).clamp(min=1.0)
        wshare = fw.sum(dim=(0, 1)) / field_den
        logs = {
            "pd_flow_loss_S": (sums[..., 0].sum() / tot[0]).detach(),
            "pd_flow_loss_R": (sums[..., 1].sum() / tot[1]).detach(),
            "pd_supervised_S": cnts[..., 0].sum().detach(),
            "pd_supervised_R": cnts[..., 1].sum().detach(),
            "pd_wshare_S": wshare[0].detach(),
            "pd_wshare_R": wshare[1].detach(),
        }
    return loss, logs


def per_task_logs(
    sums: torch.Tensor,
    cnts: torch.Tensor,
    block_task: torch.Tensor,
    names: tuple[str, ...] = PD_TASKS,
) -> dict[str, torch.Tensor]:
    """Mean field loss per task ``A..D`` (diagnostics only)."""
    out: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for t, name in enumerate(names):
            m = (block_task == t).unsqueeze(-1).to(sums.dtype)
            s = (sums * m).sum(dim=(0, 1))
            c = (cnts * m).sum(dim=(0, 1))
            for f, fn in enumerate(("S", "R")):
                if c[f] > 0:
                    out[f"pd_loss_{name}_{fn}"] = (s[f] / c[f]).detach()
    return out


def dataset_channel_entries(
    sums: torch.Tensor,
    cnts: torch.Tensor,
    dataset_names: list[str],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Per-dataset ``(sum, count)`` entries for trainer channel logging."""
    out_sum: dict[str, torch.Tensor] = {}
    out_cnt: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        names = list(dataset_names)
        for name in sorted(set(names)):
            m = torch.tensor(
                [n == name for n in names], device=sums.device, dtype=sums.dtype
            ).view(-1, 1)
            for f, fn in enumerate(("S", "R")):
                out_sum[f"{name}_pd{fn}_flow"] = (sums[..., f] * m).sum()
                out_cnt[f"{name}_pd{fn}_flow"] = (cnts[..., f] * m).sum()
            out_sum[f"{name}_flow"] = (
                out_sum[f"{name}_pdS_flow"] + out_sum[f"{name}_pdR_flow"]
            )
            out_cnt[f"{name}_flow"] = (
                out_cnt[f"{name}_pdS_flow"] + out_cnt[f"{name}_pdR_flow"]
            )
    return out_sum, out_cnt


def channel_entries(
    sums: torch.Tensor,
    cnts: torch.Tensor,
    block_task: torch.Tensor,
    block_H: torch.Tensor,
    *,
    horizons: tuple[int, ...] = PD_HORIZONS,
    sq: torch.Tensor | None = None,
    sup: torch.Tensor | None = None,
    wsums: torch.Tensor | None = None,
    wcnts: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Fixed-key ``physical_dynamics/*`` ``(sum, count)`` entries aligned across all DP ranks."""
    out_sum: dict[str, torch.Tensor] = {}
    out_cnt: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for f, fn in enumerate(("S", "R")):
            out_sum[f"physical_dynamics/flow_{fn}"] = sums[..., f].sum()
            out_cnt[f"physical_dynamics/flow_{fn}"] = cnts[..., f].sum()
            for t, tn in enumerate(PD_TASKS):
                m = (block_task == t).to(sums.dtype)
                out_sum[f"physical_dynamics/task_{tn}_{fn}"] = (sums[..., f] * m).sum()
                out_cnt[f"physical_dynamics/task_{tn}_{fn}"] = (cnts[..., f] * m).sum()
            for h in horizons:
                m = (block_H == h).to(sums.dtype)
                out_sum[f"physical_dynamics/H{h}_{fn}"] = (sums[..., f] * m).sum()
                out_cnt[f"physical_dynamics/H{h}_{fn}"] = (cnts[..., f] * m).sum()
        out_sum["physical_dynamics/flow_1x_aligned_flow"] = sums.sum()
        out_cnt["physical_dynamics/flow_1x_aligned_flow"] = cnts.sum()

        if sq is not None and sup is not None:
            # Both arms use [XYZ, row-major rotation 6D, grip]. field_block_loss
            # has already zeroed every unsupervised element of sq.
            if sq.shape[-1] >= 20:
                arm_sq = sq[..., :20].unflatten(-1, (2, 10))
                arm_sup = sup[..., :20].unflatten(-1, (2, 10))
                for part, cols in (
                    ("position", slice(0, 3)),
                    ("rotation", slice(3, 9)),
                ):
                    errors = arm_sq[..., cols].sum((0, 1, 3, 4), dtype=torch.float32)
                    counts = arm_sup[..., cols].sum((0, 1, 3, 4), dtype=torch.float32)
                    for f, fn in enumerate(("S", "R")):
                        key = f"physical_dynamics/{part}_{fn}_flow"
                        out_sum[key] = errors[f]
                        out_cnt[key] = counts[f]
            grip_cols = [c for c in GRIP_COLS if c < sq.shape[-1]]
            if grip_cols:
                sq_g = sq[..., grip_cols]
                sup_g = sup[..., grip_cols].to(sq.dtype)
                for f, fn in enumerate(("S", "R")):
                    out_sum[f"physical_dynamics/grip_only_{fn}_flow"] = sq_g[
                        :, :, f
                    ].sum()
                    out_cnt[f"physical_dynamics/grip_only_{fn}_flow"] = sup_g[
                        :, :, f
                    ].sum()
                out_sum["physical_dynamics/grip_only_flow"] = sq_g.sum()
                out_cnt["physical_dynamics/grip_only_flow"] = sup_g.sum()

        if wsums is not None and wcnts is not None:
            for f, fn in enumerate(("S", "R")):
                out_sum[f"physical_dynamics/flow_{fn}_grip_weighted_flow"] = wsums[
                    ..., f
                ].sum()
                out_cnt[f"physical_dynamics/flow_{fn}_grip_weighted_flow"] = wcnts[
                    ..., f
                ].sum()
            out_sum["physical_dynamics/flow_grip_weighted_flow"] = wsums.sum()
            out_cnt["physical_dynamics/flow_grip_weighted_flow"] = wcnts.sum()
    return out_sum, out_cnt


def mean_valid_samples(sums, counts):
    """Each supervised example receives one vote, regardless of its horizon."""
    valid = counts > 0
    return torch.where(
        valid, sums / counts.clamp(min=1), 0.0
    ).sum() / valid.sum().clamp(min=1)
