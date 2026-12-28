"""Length-sorted sub-microbatch splitting with exact full-batch loss denominators."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any

import torch

from wall_x.model.physical_dynamics.forward import (
    ROLE_GEN,
    extract_pd_batch,
)
from wall_x.model.physical_dynamics.forward import (
    prepare as pd_prepare,
)
from wall_x.model.physical_dynamics.loss import row6d_valid_torch

_LOGGED_SUB_CFG = [False]


def compute_pd_field_den(
    cnts: torch.Tensor,
    block_weight: torch.Tensor,
) -> torch.Tensor:
    """Precompute canonical ``field_norm='share'`` denominator ``[2]``."""
    dtype = torch.float32
    cnts_f = cnts.to(dtype)
    has_f = (cnts_f > 0).to(dtype)
    n_f = has_f.sum(-1)
    has_b = (n_f > 0).to(dtype)
    w = block_weight.to(dtype) * has_b
    fw = (
        (w / w.sum(-1, keepdim=True).clamp(min=1e-12)).unsqueeze(-1)
        * has_f
        / n_f.clamp(min=1.0).unsqueeze(-1)
    )
    has_s = (w.sum(-1) > 0).to(dtype)
    share = fw.sum(1)
    both = ((share[:, 0] > 0) & (share[:, 1] > 0)).to(dtype)
    nb = both.sum()
    rho = torch.where(
        nb > 0,
        (share * both[:, None]).sum(0) / nb.clamp(min=1.0),
        share.sum(0) / has_s.sum().clamp(min=1.0),
    )
    return share.sum(0).clamp(min=1e-12) / rho.clamp(min=1e-12)


def precompute_full_pd_denoms(
    pd_norm: Mapping[str, torch.Tensor],
    pd_state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Compute exact full-batch ``(pd_field_den, tip_cnt, jaw_cnt)`` on ``pd_norm``."""
    dev = pd_state["x"].device
    role = pd_state["role"]
    dv = pd_state["dv"]
    lbl = pd_norm["pd_label"].to(dev).bool()
    bid = pd_norm["pd_block_id"].to(dev)
    n_blocks = int(pd_norm["pd_block_tau"].shape[1])
    bw = pd_norm["pd_block_weight"].to(dev).float()

    sup = (role == ROLE_GEN).unsqueeze(-1) & dv & lbl
    cnt_row_field = sup.sum(-1).to(torch.float32)

    b_act = int(bid.shape[0])
    valid = (bid >= 0).to(torch.float32).unsqueeze(-1)
    cnts = torch.zeros(b_act, n_blocks, 2, device=dev, dtype=torch.float32)
    idx = bid.long().clamp(min=0).unsqueeze(-1).expand(-1, -1, 2)
    cnts.scatter_add_(1, idx, cnt_row_field * valid)

    pd_field_den = compute_pd_field_den(cnts, bw)

    tip_cnt = torch.zeros((), device=dev, dtype=torch.float32)
    jaw_cnt = torch.zeros((), device=dev, dtype=torch.float32)
    if (
        "pd_v22_d_tcp" in pd_norm
        and "pd_v22_arm_lo" in pd_norm
        and "pd_v22_arm_span" in pd_norm
    ):
        d_tcp = pd_norm["pd_v22_d_tcp"].to(dev).float()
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
        raw_gt = (
            torch.nan_to_num(
                pd_state["x"][..., :20].float(), nan=0.0, posinf=0.0, neginf=0.0
            )
            + 1.0
        ) * 0.5 * arm_span + arm_lo

        has_lever = d_tcp.abs().sum(dim=-1) > 1e-6
        valid_tip_row = (bid >= 0) & has_lever.unsqueeze(1)
        has_jaw = d_tcp[:, 0] > 0.15
        valid_jaw_row = (bid >= 0) & has_jaw.unsqueeze(1)

        for p_st, r_st in ((0, 3), (10, 13)):
            gt_rot_valid = row6d_valid_torch(raw_gt[..., r_st : r_st + 6])
            tip_sup = (
                sup[..., p_st : p_st + 9].all(dim=-1)
                & valid_tip_row.unsqueeze(-1)
                & gt_rot_valid
            )
            tip_sup = tip_sup.clone()
            tip_sup[:, :, 1] = tip_sup[:, :, 1] & r_pose_mask.unsqueeze(1)
            tip_cnt = tip_cnt + tip_sup.to(torch.float32).sum() * 3.0

            jaw_sup = (
                sup[..., p_st : p_st + 10].all(dim=-1)
                & valid_jaw_row.unsqueeze(-1)
                & gt_rot_valid
            )
            jaw_sup = jaw_sup.clone()
            jaw_sup[:, :, 1] = jaw_sup[:, :, 1] & r_pose_mask.unsqueeze(1)
            jaw_cnt = jaw_cnt + jaw_sup.to(torch.float32).sum() * 3.0

    return {
        "pd_field_den": pd_field_den.detach(),
        "tip_cnt": tip_cnt.detach(),
        "jaw_cnt": jaw_cnt.detach(),
    }


def partition_length_sorted_subbatches(
    seq_lens: list[int],
    is_action_row: list[bool],
    k_sub: int,
) -> list[list[int]]:
    """Partition ``B`` sample indices into ``k_sub`` length-sorted sub-batches."""
    b_len = len(seq_lens)
    if k_sub <= 1 or b_len <= 1:
        return [list(range(b_len))]
    k_eff = min(k_sub, b_len)
    order = sorted(range(b_len), key=lambda r: (seq_lens[r], r))

    chunks: list[list[int]] = []
    base = b_len // k_eff
    rem = b_len % k_eff
    pos = 0
    for s in range(k_eff):
        sz = base + (1 if s < rem else 0)
        chunks.append(order[pos : pos + sz])
        pos += sz

    total_act = sum(1 for x in is_action_row if x)
    if total_act >= k_eff:
        for s in range(k_eff):
            if any(is_action_row[r] for r in chunks[s]):
                continue
            best_d = None
            best_dist = 10**9
            for d in range(k_eff):
                if d == s:
                    continue
                if sum(1 for r in chunks[d] if is_action_row[r]) >= 2:
                    dist = abs(d - s)
                    if dist < best_dist:
                        best_dist = dist
                        best_d = d
            if best_d is not None:
                donor_acts = [r for r in chunks[best_d] if is_action_row[r]]
                donor_r = donor_acts[-1] if best_d < s else donor_acts[0]
                swap_vqa = chunks[s][0] if best_d < s else chunks[s][-1]
                chunks[best_d][chunks[best_d].index(donor_r)] = swap_vqa
                chunks[s][chunks[s].index(swap_vqa)] = donor_r
    return chunks


def slice_subbatch(
    full_batch: dict[str, Any],
    rows: list[int],
    *,
    full_B: int,
    action_row_to_compact: dict[int, int],
    n_act_full: int,
    img_ranges_per_sample: list[tuple[int, int]] | None,
    patch_ranges_per_img: list[tuple[int, int]] | None,
    action_token_id: int,
    enable_col_trim: bool = True,
    row_col_bounds: list[tuple[int, int]] | None = None,
) -> tuple[dict[str, Any], list[int], int, int]:
    """Slice ``full_batch`` to ``rows`` and optionally trim pure-pad columns."""
    dev = full_batch["input_ids"].device
    row_idx_t = torch.tensor(rows, device=dev, dtype=torch.long)
    row_set = set(rows)
    row_map = {old_r: new_r for new_r, old_r in enumerate(rows)}

    input_ids_sub = full_batch["input_ids"].index_select(0, row_idx_t)
    S_full = int(input_ids_sub.shape[1])

    col_start, col_end = 0, S_full
    if enable_col_trim and S_full > 64 and row_col_bounds is not None:
        first_c, last_c = S_full, 0
        for r in rows:
            fc_r, lc_r = row_col_bounds[r]
            if fc_r < first_c:
                first_c = fc_r
            if lc_r > last_c:
                last_c = lc_r
        if first_c < last_c:
            # Keep >= 4 leading pad tokens for shifted CE and GatedDeltaNet conv1d(kernel=4)
            c_st = max(0, first_c - 4) if first_c > 0 else 0
            c_ed = last_c
            span = max(64, ((c_ed - c_st + 7) // 8) * 8)
            if span < S_full:
                if c_ed - span >= 0:
                    col_start = c_ed - span
                    col_end = c_ed
                else:
                    col_start = 0
                    col_end = min(S_full, span)

    act_compact_indices = [
        action_row_to_compact[r] for r in rows if r in action_row_to_compact
    ]
    act_idx_t = (
        torch.tensor(act_compact_indices, device=dev, dtype=torch.long)
        if act_compact_indices
        else None
    )

    sub: dict[str, Any] = {}
    vision_skip = {
        "pixel_values",
        "image_grid_thw",
        "pixel_values_history",
        "image_grid_thw_history",
        "history_image_mask",
        "num_history_per_image",
        "_images_per_sample",
    }

    indexed_compact_keys: dict[str, tuple[list[int], torch.Tensor]] = {}
    for k, v in full_batch.items():
        if (
            k.startswith("_")
            and k.endswith("_sample_indices")
            and isinstance(v, (list, tuple))
        ):
            kept_pos = [pos for pos, r in enumerate(v) if int(r) in row_set]
            sub[k] = [row_map[int(v[pos])] for pos in kept_pos]
            indexed_compact_keys[k] = (
                list(v),
                torch.tensor(kept_pos, device=dev, dtype=torch.long),
            )

    seq_2d_keys = {
        "input_ids",
        "attention_mask",
        "labels",
        "moe_token_types",
        "mm_token_type_ids",
        "_state_ar_loss_token_mask",
    }

    for k, v in full_batch.items():
        if k in vision_skip or (k.startswith("_") and k.endswith("_sample_indices")):
            continue
        if k == "positional_masks" and isinstance(v, dict):
            pm_sub = {}
            for pk, pv in v.items():
                if torch.is_tensor(pv) and pv.ndim >= 2 and pv.shape[0] == full_B:
                    pv_s = pv.index_select(0, row_idx_t)
                    if pv_s.shape[1] == S_full and (col_start > 0 or col_end < S_full):
                        pv_s = pv_s[:, col_start:col_end]
                    pm_sub[pk] = pv_s
                else:
                    pm_sub[pk] = pv
            sub[k] = pm_sub
            continue

        if k.startswith(("pd_", "cb_")):
            if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == n_act_full:
                if act_idx_t is not None and len(act_compact_indices) > 0:
                    sub[k] = v.index_select(0, act_idx_t)
            continue

        if k in (
            "action_chunk",
            "dof_mask",
            "flow_loss_mask",
            "sample_time",
            "v22_plain_arm_w",
        ):
            if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == n_act_full:
                sub[k] = (
                    v.index_select(0, act_idx_t)
                    if (act_idx_t is not None and len(act_compact_indices) > 0)
                    else None
                )
                continue

        if k in ("proprioception", "agent_pos_mask"):
            idx_key = f"_{k}_sample_indices"
            if idx_key in indexed_compact_keys and torch.is_tensor(v):
                orig_rows, kp_t = indexed_compact_keys[idx_key]
                if v.shape[0] == len(orig_rows):
                    sub[k] = v.index_select(0, kp_t) if kp_t.numel() > 0 else None
                    continue

        if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == full_B:
            vs = v.index_select(0, row_idx_t)
            if (
                k in seq_2d_keys
                and vs.ndim == 2
                and vs.shape[1] == S_full
                and (col_start > 0 or col_end < S_full)
            ):
                vs = vs[:, col_start:col_end]
            elif (
                k == "position_ids"
                and vs.shape[-1] == S_full
                and (col_start > 0 or col_end < S_full)
            ):
                vs = vs[..., col_start:col_end]
            sub[k] = vs
        elif isinstance(v, list) and len(v) == full_B:
            sub[k] = [v[r] for r in rows]
        else:
            sub[k] = v

    if (
        img_ranges_per_sample is not None
        and full_batch.get("image_grid_thw") is not None
    ):
        img_indices: list[int] = []
        for r in rows:
            a, b = img_ranges_per_sample[r]
            img_indices.extend(range(a, b))
        sub["_images_per_sample"] = [
            img_ranges_per_sample[r][1] - img_ranges_per_sample[r][0] for r in rows
        ]
        if img_indices:
            grid_full = full_batch["image_grid_thw"]
            pv_full = full_batch.get("pixel_values")
            img_idx_t = torch.tensor(
                img_indices, device=grid_full.device, dtype=torch.long
            )
            sub["image_grid_thw"] = grid_full.index_select(0, img_idx_t)
            if pv_full is not None:
                if patch_ranges_per_img is not None:
                    pv_chunks = []
                    cur_s, cur_e = None, None
                    for im_i in img_indices:
                        ps, pe = patch_ranges_per_img[im_i]
                        if cur_s is None:
                            cur_s, cur_e = ps, pe
                        elif ps == cur_e:
                            cur_e = pe
                        else:
                            pv_chunks.append(pv_full[cur_s:cur_e])
                            cur_s, cur_e = ps, pe
                    if cur_s is not None:
                        pv_chunks.append(pv_full[cur_s:cur_e])
                    sub["pixel_values"] = (
                        pv_chunks[0]
                        if len(pv_chunks) == 1
                        else torch.cat(pv_chunks, dim=0)
                    )
                elif pv_full.shape[0] == grid_full.shape[0]:
                    sub["pixel_values"] = pv_full.index_select(
                        0, img_idx_t.to(pv_full.device)
                    )
                else:
                    sub["pixel_values"] = pv_full
        else:
            sub["image_grid_thw"] = None
            sub["pixel_values"] = None
    else:
        sub["image_grid_thw"] = full_batch.get("image_grid_thw")
        sub["pixel_values"] = full_batch.get("pixel_values")

    return sub, act_compact_indices, col_start, col_end


def run_subbatched_qwen35_forward(
    adapter: Any,
    model: torch.nn.Module,
    batch: dict[str, Any],
    raw_forward_fn: Any,
    *,
    sub_batch_size: int,
    enable_col_trim: bool = True,
    **kwargs: Any,
):
    """Execute length-sorted sub-microbatch forward/backward with exact full-batch denominators."""
    full_B = int(batch["input_ids"].shape[0])
    hp = getattr(getattr(adapter, "cfg", None), "hyperparams", None)
    cfg_bs = int(getattr(hp, "batch_size_per_gpu", full_B) or full_B)
    k_sub = max(1, math.ceil(cfg_bs / sub_batch_size))
    if k_sub <= 1 or full_B < k_sub:
        return raw_forward_fn(adapter, model, batch, **kwargs)

    positional_masks = batch.get("positional_masks")
    if (
        isinstance(positional_masks, dict)
        and positional_masks.get("pack_seq_lens") is not None
    ):
        return raw_forward_fn(adapter, model, batch, **kwargs)

    full_batch_info = adapter._extract_batch_info(batch)
    trainer = getattr(adapter, "_trainer_ref", lambda: None)()

    unwrapped = model.module if hasattr(model, "module") else model
    ap = unwrapped.action_preprocessor
    dev = batch["input_ids"].device
    act_tok_id = int(unwrapped.model.action_token_id_set["action_token_id"])

    S_orig = int(batch["input_ids"].shape[1])
    act_tok_m = batch["input_ids"] == act_tok_id
    act_row_mask_t = act_tok_m.any(dim=1)
    active_2d = (batch["attention_mask"] != 0) | act_tok_m
    if batch.get("labels") is not None:
        active_2d = active_2d | (batch["labels"] != -100)
    col_arange = torch.arange(S_orig, device=dev, dtype=torch.int32).unsqueeze(0)
    first_col_t = (
        torch.where(active_2d, col_arange, torch.full_like(col_arange, S_orig))
        .min(dim=1)
        .values
    )
    last_col_t = (
        torch.where(active_2d, col_arange + 1, torch.zeros_like(col_arange))
        .max(dim=1)
        .values
    )
    seq_lens_t = batch["attention_mask"].sum(dim=1).to(torch.int32)
    meta_cpu = (
        torch.stack(
            [act_row_mask_t.to(torch.int32), seq_lens_t, first_col_t, last_col_t], dim=0
        )
        .detach()
        .cpu()
        .tolist()
    )
    is_act_list = [bool(x) for x in meta_cpu[0]]
    seq_lens = [int(x) for x in meta_cpu[1]]
    row_col_bounds = list(zip(meta_cpu[2], meta_cpu[3]))

    action_row_to_compact: dict[int, int] = {}
    c_i = 0
    for r, flag in enumerate(is_act_list):
        if flag:
            action_row_to_compact[r] = c_i
            c_i += 1
    n_act_full = c_i

    pd_norm_full = extract_pd_batch(dict(batch), pop=False)
    pd_state_full = None
    n_ce_full_t = (
        (batch["labels"][..., 1:] != -100).sum().to(dtype=torch.float32)
        if batch.get("labels") is not None
        else torch.zeros((), device=dev, dtype=torch.float32)
    )
    denoms_full: dict[str, Any] = {"n_ce_full_t": n_ce_full_t.detach()}
    if pd_norm_full and n_act_full > 0:
        _pd_gen = getattr(unwrapped, "_pd_noise_generator", None)
        with torch.no_grad():
            _, _, pd_state_full = pd_prepare(ap, pd_norm_full, dev, generator=_pd_gen)
        denoms_full.update(precompute_full_pd_denoms(pd_norm_full, pd_state_full))

    imgs_per_sample = batch.get("_images_per_sample")
    img_ranges: list[tuple[int, int]] | None = None
    patch_ranges: list[tuple[int, int]] | None = None
    if (
        isinstance(imgs_per_sample, list)
        and len(imgs_per_sample) == full_B
        and batch.get("image_grid_thw") is not None
    ):
        img_ranges = []
        off_im = 0
        for cnt_im in imgs_per_sample:
            c_im = int(cnt_im)
            img_ranges.append((off_im, off_im + c_im))
            off_im += c_im
        grid_thw = batch["image_grid_thw"]
        pv = batch.get("pixel_values")
        if pv is not None and grid_thw.shape[0] == off_im:
            per_im_patches = grid_thw.prod(dim=-1).detach().cpu().tolist()
            if sum(int(x) for x in per_im_patches) == int(pv.shape[0]):
                patch_ranges = []
                off_p = 0
                for p_cnt in per_im_patches:
                    pc = int(p_cnt)
                    patch_ranges.append((off_p, off_p + pc))
                    off_p += pc

    chunks = partition_length_sorted_subbatches(seq_lens, is_act_list, k_sub)
    if not _LOGGED_SUB_CFG[0]:
        _LOGGED_SUB_CFG[0] = True
        if os.environ.get("RANK", "0") == "0":
            print(
                f"[Qwen3.5 SubBatch] Active: full_B={full_B} -> K_sub={len(chunks)} x ~{sub_batch_size} "
                f"(col_trim={enable_col_trim})",
                flush=True,
            )

    standalone_bwd = bool(kwargs.pop("_standalone_bwd", False))
    ga_ov = kwargs.pop("_ga_div", None)
    ga_steps = float(
        ga_ov
        if ga_ov is not None
        else (getattr(trainer, "grad_accum_steps", 1) if trainer is not None else 1.0)
    )

    merged_ch_sum: dict[str, torch.Tensor] = {}
    merged_ch_cnt: dict[str, torch.Tensor] = {}
    loss_detached_sum = torch.zeros((), device=dev, dtype=torch.float32)
    ce_detached_num = torch.zeros((), device=dev, dtype=torch.float32)
    flow_x_detached_sum = torch.zeros((), device=dev, dtype=torch.float32)

    last_out = None
    accum_loss_for_standalone = None

    for s_idx, rows_s in enumerate(chunks):
        sub_batch, act_c_idx, _, _ = slice_subbatch(
            batch,
            rows_s,
            full_B=full_B,
            action_row_to_compact=action_row_to_compact,
            n_act_full=n_act_full,
            img_ranges_per_sample=img_ranges,
            patch_ranges_per_img=patch_ranges,
            action_token_id=act_tok_id,
            enable_col_trim=enable_col_trim,
            row_col_bounds=row_col_bounds,
        )

        is_dummy_act_appended = False
        if not act_c_idx and pd_state_full is not None and n_act_full > 0:
            first_act_full_row = next(r for r, flg in enumerate(is_act_list) if flg)
            dummy_sub, _, _, _ = slice_subbatch(
                batch,
                [first_act_full_row],
                full_B=full_B,
                action_row_to_compact=action_row_to_compact,
                n_act_full=n_act_full,
                img_ranges_per_sample=img_ranges,
                patch_ranges_per_img=patch_ranges,
                action_token_id=act_tok_id,
                enable_col_trim=False,
            )
            S_cur = int(sub_batch["input_ids"].shape[1])
            S_dum = int(dummy_sub["input_ids"].shape[1])
            if S_cur < S_dum:
                sub_batch, _, _, _ = slice_subbatch(
                    batch,
                    rows_s,
                    full_B=full_B,
                    action_row_to_compact=action_row_to_compact,
                    n_act_full=n_act_full,
                    img_ranges_per_sample=img_ranges,
                    patch_ranges_per_img=patch_ranges,
                    action_token_id=act_tok_id,
                    enable_col_trim=False,
                )
            for tk in (
                "input_ids",
                "attention_mask",
                "moe_token_types",
                "mm_token_type_ids",
                "_state_ar_loss_token_mask",
            ):
                if sub_batch.get(tk) is not None and dummy_sub.get(tk) is not None:
                    sub_batch[tk] = torch.cat([sub_batch[tk], dummy_sub[tk]], dim=0)
            if (
                sub_batch.get("labels") is not None
                and dummy_sub.get("labels") is not None
            ):
                z_lbl = torch.full_like(dummy_sub["labels"], -100)
                sub_batch["labels"] = torch.cat([sub_batch["labels"], z_lbl], dim=0)
            if isinstance(sub_batch.get("positional_masks"), dict) and isinstance(
                dummy_sub.get("positional_masks"), dict
            ):
                for pk, pv in list(sub_batch["positional_masks"].items()):
                    dv_p = dummy_sub["positional_masks"].get(pk)
                    if (
                        torch.is_tensor(pv)
                        and torch.is_tensor(dv_p)
                        and pv.shape[1:] == dv_p.shape[1:]
                    ):
                        sub_batch["positional_masks"][pk] = torch.cat([pv, dv_p], dim=0)
            for lk in (
                "dataset_names",
                "dataset_name",
                "uids",
                "end_effector_types",
                "_v23_6_src_tags",
            ):
                if isinstance(sub_batch.get(lk), list) and isinstance(
                    dummy_sub.get(lk), list
                ):
                    sub_batch[lk] = sub_batch[lk] + dummy_sub[lk]
            if dummy_sub.get("image_grid_thw") is not None:
                if sub_batch.get("image_grid_thw") is not None:
                    sub_batch["image_grid_thw"] = torch.cat(
                        [sub_batch["image_grid_thw"], dummy_sub["image_grid_thw"]],
                        dim=0,
                    )
                    sub_batch["pixel_values"] = torch.cat(
                        [sub_batch["pixel_values"], dummy_sub["pixel_values"]], dim=0
                    )
                else:
                    sub_batch["image_grid_thw"] = dummy_sub["image_grid_thw"]
                    sub_batch["pixel_values"] = dummy_sub["pixel_values"]
            for ck, cv in dummy_sub.items():
                if ck.startswith(("pd_", "cb_")) and torch.is_tensor(cv):
                    is_lbl = ck in ("pd_label", "cb_label")
                    sub_batch[ck] = torch.zeros_like(cv) if is_lbl else cv
            act_c_idx = [0]
            is_dummy_act_appended = True

        pre_state_s = None
        if pd_state_full is not None and act_c_idx:
            ai_t = torch.tensor(act_c_idx, device=dev, dtype=torch.long)
            pre_state_s = {
                sk: sv.index_select(0, ai_t) for sk, sv in pd_state_full.items()
            }
            if is_dummy_act_appended:
                pre_state_s = dict(pre_state_s)
                pre_state_s["dv"] = torch.zeros_like(pre_state_s["dv"])

        sub_batch["_pre_pd_state"] = pre_state_s
        sub_batch["_pd_denoms"] = denoms_full

        is_last = s_idx == len(chunks) - 1
        # Under live FSDPTrainer (e.g., DMuon / hybrid_shard_zero2), wrap BOTH forward and
        # backward inside trainer.strategy.no_sync(model) for intermediate sub-batches so
        # FSDP's _pre_forward and _post_backward hooks both observe _sync_gradients=False.
        if trainer is not None and not is_last:
            with trainer.strategy.no_sync(model):
                out_s = raw_forward_fn(adapter, model, sub_batch, **kwargs)
                loss_s = out_s.loss
                with (
                    torch.amp.autocast("cuda", enabled=False),
                    trainer._oom_dump_guard(),
                ):
                    trainer.backward(loss_s / ga_steps)
        else:
            out_s = raw_forward_fn(adapter, model, sub_batch, **kwargs)
            loss_s = out_s.loss

        with torch.no_grad():
            loss_detached_sum = loss_detached_sum + loss_s.detach().float()
            if out_s.cross_entropy_loss is not None:
                lbl_s = sub_batch.get("labels")
                if lbl_s is not None:
                    n_ce_s_t = (lbl_s[..., 1:] != -100).sum().to(dtype=torch.float32)
                    ce_detached_num = ce_detached_num + torch.where(
                        n_ce_full_t > 0.0,
                        out_s.cross_entropy_loss.detach().float()
                        * (n_ce_s_t / n_ce_full_t.clamp(min=1.0)),
                        torch.zeros_like(n_ce_full_t),
                    )
            if out_s.flow_loss is not None:
                flow_x_detached_sum = (
                    flow_x_detached_sum + out_s.flow_loss.detach().float()
                )

            ch_d = out_s.channel_loss_dict or {}
            ch_c = out_s.channel_loss_count_dict or {}
            skip_ratio_keys = (
                "lang_v23_2/ce_grad_loss_share",
                "physical_dynamics/total_flow_obj_flow",
            )
            for ck, cv in ch_d.items():
                if ck in skip_ratio_keys:
                    continue
                if torch.is_tensor(cv):
                    cv_f = cv.detach().to(device=dev, dtype=torch.float32)
                    merged_ch_sum[ck] = (
                        merged_ch_sum[ck] + cv_f if ck in merged_ch_sum else cv_f
                    )
            for ck, cv in ch_c.items():
                if ck in skip_ratio_keys:
                    continue
                if torch.is_tensor(cv):
                    cv_f = cv.detach().to(device=dev, dtype=torch.float32)
                    merged_ch_cnt[ck] = (
                        merged_ch_cnt[ck] + cv_f if ck in merged_ch_cnt else cv_f
                    )

        if trainer is not None and not is_last:
            del out_s, loss_s, sub_batch, pre_state_s
        elif standalone_bwd and not is_last:
            with torch.amp.autocast("cuda", enabled=False):
                (loss_s / ga_steps).backward()
            del out_s, loss_s, sub_batch, pre_state_s
        elif trainer is None and not standalone_bwd:
            accum_loss_for_standalone = (
                loss_s
                if accum_loss_for_standalone is None
                else (accum_loss_for_standalone + loss_s)
            )
            last_out = out_s
        else:
            last_out = out_s

    adapter._last_batch_info = full_batch_info

    has_ce_any = batch.get("labels") is not None
    with torch.no_grad():
        ar_w_cfg = float(unwrapped.config.ar_loss_weight)
        if has_ce_any and getattr(
            unwrapped.config.vla_config, "enable_lang_grounding_monitor", False
        ):
            merged_ch_sum["lang_v23_2/ce_grad_loss_share"] = ce_detached_num * ar_w_cfg
            merged_ch_cnt["lang_v23_2/ce_grad_loss_share"] = loss_detached_sum.clamp(
                min=1e-6
            )
        if pd_norm_full and n_act_full > 0:
            fl_w_cfg = float(
                getattr(unwrapped.config.vla_config, "flow_loss_weight", 1.0)
            )
            pd_tot_est = (loss_detached_sum - ar_w_cfg * ce_detached_num) / max(
                fl_w_cfg, 1e-6
            )
            merged_ch_sum["physical_dynamics/total_flow_obj_flow"] = pd_tot_est
            merged_ch_cnt["physical_dynamics/total_flow_obj_flow"] = torch.ones(
                (), device=dev, dtype=torch.float32
            )

    assert last_out is not None
    if accum_loss_for_standalone is not None:
        final_loss = accum_loss_for_standalone
    else:
        final_loss = last_out.loss + (
            loss_detached_sum.to(last_out.loss.dtype) - last_out.loss.detach()
        )

    last_out.loss = final_loss
    if has_ce_any:
        last_out.cross_entropy_loss = ce_detached_num
    if pd_norm_full and n_act_full > 0:
        last_out.flow_loss = flow_x_detached_sum
    last_out.channel_loss_dict = merged_ch_sum
    last_out.channel_loss_count_dict = merged_ch_cnt
    last_out.logits = None
    return last_out
