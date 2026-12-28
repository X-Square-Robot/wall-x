"""Interleave layout for flow training with optional clean action history.

Roles: -1 padding, 0 context, 1 noisy action, 2 clean action. Action indices
refer to normalized target rows, not token positions or packed group numbers.
Sample indices group independent noisy branches into one logical mRoPE span.
"""

import torch

ROLE = "interleave_role"
INDEX = "interleave_action_index"
SAMPLE = "interleave_sample_index"


def enabled(masks):
    return isinstance(masks, dict) and ROLE in masks


def bounds(masks):
    from .attention_mask import pack_block_bounds

    role = masks[ROLE]
    lengths = masks.get("pack_seq_lens", [[role.shape[1]]])
    return pack_block_bounds(lengths, role.shape[1], role.device)


def _ar_predict_run_ends(ar_pred):
    """For each True column in bool [B, S], return 1 + last column of its contiguous run."""
    B, S = ar_pred.shape
    ar_pred = ar_pred.bool()
    prev = torch.cat(
        (torch.zeros((B, 1), dtype=torch.bool, device=ar_pred.device), ar_pred[:, :-1]),
        dim=1,
    )
    run_starts = ar_pred & ~prev
    local_run = run_starts.long().cumsum(dim=1)
    max_runs = int(local_run.max().item()) + 1
    run_key = (
        torch.arange(B, device=ar_pred.device)[:, None] * max_runs + local_run
    ).reshape(-1)
    pos = torch.arange(S, device=ar_pred.device).expand(B, S).reshape(-1)
    sel = ar_pred.reshape(-1)
    run_last = torch.full((B * max_runs,), -1, dtype=torch.long, device=ar_pred.device)
    if bool(sel.any()):
        run_last = run_last.scatter_reduce(0, run_key[sel], pos[sel], "amax")
    return (run_last[run_key].reshape(B, S) + 1).int()


def _noisy_rtc_suffix_start(role, idx, rtc_pinned):
    """Locate suffix columns of noisy branches that actually contain RTC-pinned prefixes.

    Returns ``(suffix_in_mixed, suffix_start_per_col)`` where ``suffix_in_mixed``
    is ``bool [B, S]`` and ``suffix_start_per_col`` is ``int32 [B, S]``.
    Raises ``ValueError`` if ``rtc_pinned`` is non-contiguous (any pinned token
    appearing after a non-pinned suffix token within the same noisy branch).
    """
    B, S = role.shape
    noisy = role == 1
    if not bool(noisy.any()):
        return (
            torch.zeros_like(noisy),
            torch.zeros((B, S), dtype=torch.int32, device=role.device),
        )
    width = int(idx[noisy].max().item()) + 1
    key = torch.arange(B, device=role.device)[:, None] * width + idx.long().clamp(min=0)
    key_flat = torch.where(noisy, key, torch.zeros_like(key)).reshape(-1)
    size = B * width
    pos_flat = torch.arange(S, device=role.device).expand(B, S).reshape(-1)

    rtc_bool = rtc_pinned.bool()
    pinned = noisy & rtc_bool
    suffix = noisy & ~rtc_bool
    pinned_flat = pinned.reshape(-1)
    suffix_flat = suffix.reshape(-1)

    ones = torch.ones_like(key_flat, dtype=torch.long)
    pinned_counts = torch.zeros((size,), dtype=torch.long, device=role.device)
    suffix_counts = torch.zeros((size,), dtype=torch.long, device=role.device)
    pinned_counts.scatter_add_(0, key_flat, torch.where(pinned_flat, ones, 0))
    suffix_counts.scatter_add_(0, key_flat, torch.where(suffix_flat, ones, 0))
    mixed = (pinned_counts > 0) & (suffix_counts > 0)

    suffix_start = torch.full((size,), S, dtype=torch.long, device=role.device)
    if bool(suffix_flat.any()):
        suffix_start = suffix_start.scatter_reduce(
            0, key_flat[suffix_flat], pos_flat[suffix_flat], "amin"
        )
    pinned_last = torch.full((size,), -1, dtype=torch.long, device=role.device)
    if bool(pinned_flat.any()):
        pinned_last = pinned_last.scatter_reduce(
            0, key_flat[pinned_flat], pos_flat[pinned_flat], "amax"
        )
    if bool((mixed & (pinned_last >= suffix_start)).any()):
        raise ValueError(
            "rtc_pinned must form a contiguous prefix within each interleave noisy branch"
        )

    suffix_in_mixed = suffix & mixed[key_flat].reshape(B, S)
    suffix_start_col = suffix_start[key_flat].reshape(B, S).int()
    return suffix_in_mixed, suffix_start_col


def flash_mask(masks):
    """Column-wise lower-mask start / upper-mask end (FlashMask contract)."""
    role, idx = masks[ROLE], masks[INDEX]
    starts, ends = bounds(masks)
    B, S = role.shape
    upper = torch.arange(S, device=role.device).expand(B, S).clone().int()
    lower = ends.clone().int()
    if "ar_predict_token_positions" in masks:
        ar_pred = masks["ar_predict_token_positions"].bool() & (role == 0)
        if bool(ar_pred.any()):
            ar_end = _ar_predict_run_ends(ar_pred)
            lower = torch.where(ar_pred, torch.minimum(lower, ar_end), lower)
    first, last = _action_block_extent(role, idx)
    action = role > 0
    # Action columns are visible from their block start; noisy columns only
    # inside their block, clean columns to everything after them in the pack.
    upper = torch.where(action, first, upper)
    lower = torch.where(role == 1, last + 1, lower)
    if "rtc_pinned" in masks:
        suffix_in_mixed, suffix_start = _noisy_rtc_suffix_start(
            role, idx, masks["rtc_pinned"]
        )
        upper = torch.where(suffix_in_mixed, suffix_start, upper)
    upper = torch.maximum(upper, starts)
    valid = role >= 0
    if "padding_positions" in masks:
        valid = valid & ~masks["padding_positions"].bool()
    upper = upper.masked_fill(~valid, S)
    lower = lower.masked_fill(~valid, 0)
    return torch.stack((lower, upper), -1).unsqueeze(1)


def _action_block_extent(role, idx):
    """First/last column of each (row, role, action index) block, per column.

    Each action index occurs once per role in a packed row; the extent is
    taken over all of its columns, matching a per-block loop exactly.
    """
    B, S = role.shape
    action = role > 0
    width = int(idx[action].max().item()) + 1 if bool(action.any()) else 1
    key = (
        torch.arange(B, device=role.device)[:, None] * 2 + (role == 2).long()
    ) * width + idx.long().clamp(min=0)
    key = torch.where(action, key, torch.zeros_like(key)).reshape(-1)
    pos = torch.arange(S, device=role.device).expand(B, S).reshape(-1)
    sel = action.reshape(-1)
    size = B * 2 * width
    first = torch.full((size,), S, dtype=torch.long, device=role.device)
    last = torch.full((size,), -1, dtype=torch.long, device=role.device)
    first = first.scatter_reduce(0, key[sel], pos[sel], "amin")
    last = last.scatter_reduce(0, key[sel], pos[sel], "amax")
    return first[key].reshape(B, S).int(), last[key].reshape(B, S).int()


def dense_mask(masks):
    intervals = flash_mask(masks)[:, 0]
    q = torch.arange(intervals.shape[1], device=intervals.device)[None, :, None]
    result = (q >= intervals[:, None, :, 1]) & (q < intervals[:, None, :, 0])
    valid = masks[ROLE] >= 0
    if "padding_positions" in masks:
        valid = valid & ~masks["padding_positions"].bool()
    return (result & valid[:, :, None]).to(torch.bfloat16)


def scan_layout(masks):
    """Linear-attention scan order: context only, with per-pack resets.

    Remove both noisy and clean action steps (role > 0) as well as right-padding
    and DP-dummy tokens (role < 0 or padding_positions) before convolution and
    recurrence. Zeroing their inputs would still shift the convolution and decay
    scan state.
    """
    role = masks[ROLE]
    if role.shape[0] != 1:
        raise ValueError("interleave currently requires one sequence row")
    valid_ctx = role[0] == 0
    if "padding_positions" in masks:
        valid_ctx = valid_ctx & ~masks["padding_positions"][0].bool()
    keep = valid_ctx.nonzero().flatten()
    if keep.numel() == 0:
        keep = torch.zeros(1, dtype=torch.long, device=role.device)
        cu = torch.tensor([0, 1], dtype=torch.int32, device=role.device)
        return keep, cu
    starts, _ = bounds(masks)
    groups = starts[0, keep]
    _, lengths = torch.unique_consecutive(groups, return_counts=True)
    cu = torch.cat((lengths.new_zeros(1), lengths.cumsum(0))).int()
    return keep, cu


def position_ids(input_ids, attention_mask, masks, **kwargs):
    """Build mRoPE on one logical action per sample, then duplicate positions."""
    from .packed_position_ids import packed_position_ids

    role, idx = masks[ROLE], masks[INDEX]
    if input_ids.shape[0] != 1:
        raise ValueError("interleave positions require one sequence row")
    # DP dummy actions have a noisy role but are fully attention-masked.
    # They must not become an empty logical mRoPE sequence in visual batches.
    keep = (role[0] >= 0) & attention_mask[0].bool()
    sample = masks.get(SAMPLE, idx)
    copies = []
    for sample_id in sample[0, (role[0] > 0) & keep].unique().tolist():
        action = (sample[0] == sample_id) & (role[0] > 0) & keep
        clean = (action & (role[0] == 2)).nonzero().flatten()
        noisy = action & (role[0] == 1)
        if clean.numel():
            representative = clean
        else:
            first = idx[0, noisy][0]
            representative = (noisy & (idx[0] == first)).nonzero().flatten()
        keep[action] = False
        keep[representative] = True
        for branch in idx[0, noisy].unique().tolist():
            columns_branch = (noisy & (idx[0] == branch)).nonzero().flatten()
            if columns_branch.numel() != representative.numel():
                raise ValueError("clean/noisy action lengths differ")
            copies.append((columns_branch, representative))
    columns = keep.nonzero().flatten()
    if not columns.numel():
        raise ValueError("empty interleave sequence")
    starts, _ = bounds(masks)
    _, lengths = torch.unique_consecutive(starts[0, columns], return_counts=True)
    mm = kwargs.pop("mm_token_type_ids", None)
    if mm is not None:
        kwargs["mm_token_type_ids"] = mm[:, columns]
    compact = packed_position_ids(
        input_ids[:, columns], attention_mask[:, columns], [lengths.tolist()], **kwargs
    )
    result = compact.new_zeros((3, 1, input_ids.shape[1]))
    result[:, :, columns] = compact
    for columns_branch, representative in copies:
        result[:, :, columns_branch] = result[:, :, representative]
    rtc_rope_gap = masks.get("rtc_rope_gap", 0)
    if torch.is_tensor(rtc_rope_gap):
        rtc_rope_gap = rtc_rope_gap.item()
    rtc_rope_gap = int(rtc_rope_gap or 0)
    if rtc_rope_gap > 0 and "rtc_pinned" in masks:
        suffix_in_mixed, _ = _noisy_rtc_suffix_start(role, idx, masks["rtc_pinned"])
        valid_suffix = suffix_in_mixed[0] & attention_mask[0].bool()
        if "padding_positions" in masks:
            valid_suffix = valid_suffix & ~masks["padding_positions"][0].bool()
        if bool(valid_suffix.any()):
            result[:, 0, valid_suffix] = result[:, 0, valid_suffix] + rtc_rope_gap
    return result


def action_layout(masks, action_mask, horizon):
    roles = masks[ROLE][action_mask].reshape(-1, horizon)
    indices = masks[INDEX][action_mask].reshape(-1, horizon)
    if not torch.all(roles == roles[:, :1]) or not torch.all(indices == indices[:, :1]):
        raise ValueError(
            "interleave action spans must contain complete homogeneous chunks"
        )
    return roles[:, 0], indices[:, 0].long()


def merge_action_embeddings(
    processor, targets, dof_mask, noisy, cond, masks, action_mask
):
    """Encode clean without changing the processor's noisy loss state."""
    roles, indices = action_layout(masks, action_mask, targets.shape[1])
    if not bool(((indices >= 0) & (indices < targets.shape[0])).all()):
        raise ValueError("interleave action index is outside target rows")
    if not bool(((roles == 1) | (roles == 2)).all()):
        raise ValueError("action tokens require noisy or clean roles")
    if not bool((roles == 2).any()):
        return noisy[indices], None if cond is None else cond[indices], roles == 1
    clean, clean_cond = processor.step(
        targets.new_ones(targets.shape[0]), targets, dof_mask
    )
    width = noisy.shape[-1]
    clean = clean[..., :width].to(noisy)
    mixed = torch.where((roles == 2)[:, None, None], clean[indices], noisy[indices])
    if cond is not None:
        if cond.ndim == 3:
            clean_cond = clean_cond[:, None, :].expand_as(cond)
        selector = (roles == 2).reshape(-1, *([1] * (cond.ndim - 1)))
        cond = torch.where(selector, clean_cond[indices].to(cond), cond[indices])
    return mixed, cond, roles == 1
