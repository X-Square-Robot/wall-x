"""Positions and FlashMask / SDPA visibility masks for Physical Dynamics flow tokens."""

from __future__ import annotations

import torch


def check(cond: torch.Tensor, msg: str) -> None:
    """Assert a 0-dim bool tensor asynchronously on CUDA or eagerly on CPU."""
    if cond.is_cuda:
        torch._assert_async(cond, msg)
    elif not bool(cond):
        raise ValueError(msg)


def action_spans(
    action_mask: torch.Tensor,
    action_rows: torch.Tensor,
    n_tokens: int,
) -> torch.Tensor:
    """Return the first ``<|action|>`` index of each non-packed action row."""
    if int(action_rows.numel()) == 0:
        return torch.zeros((0,), dtype=torch.long, device=action_mask.device)
    am = action_mask[action_rows].bool()
    counts = am.sum(dim=1)
    check(
        (counts == n_tokens).all(),
        f"physical_dynamics: action rows do not carry {n_tokens} action tokens each",
    )
    S = am.shape[1]
    ar = torch.arange(S, device=am.device).expand_as(am)
    first = torch.where(am, ar, torch.full_like(ar, S)).min(dim=1).values
    last = torch.where(am, ar, torch.full_like(ar, -1)).max(dim=1).values
    check(
        ((last - first + 1) == n_tokens).all(),
        "physical_dynamics: action tokens of a row are not one contiguous span",
    )
    return first


def _normalize_pack_seq_lens(pack_seq_lens) -> list[int]:
    if torch.is_tensor(pack_seq_lens):
        raw = pack_seq_lens.detach().cpu().tolist()
    else:
        raw = list(pack_seq_lens)
    if raw and isinstance(raw[0], (list, tuple)):
        if len(raw) != 1:
            raise NotImplementedError("Physical Dynamics packing requires batch size 1")
        raw = raw[0]
    return [int(x) for x in raw]


def packed_action_spans(
    action_mask: torch.Tensor,
    pack_seq_lens,
    n_rows: int,
    r_tokens: int,
    row_valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Locate the ``n_rows`` contiguous ``<|action|>`` spans inside a packed ``[1, S]`` row."""
    if action_mask.ndim != 2 or action_mask.shape[0] != 1:
        raise ValueError(
            f"packed_action_spans expects [1, S] action_mask, got {tuple(action_mask.shape)}"
        )
    seg_lens = _normalize_pack_seq_lens(pack_seq_lens)
    am_cpu = action_mask[0].detach().bool().cpu()
    starts_list: list[int] = []
    lens_list: list[int] = []
    cursor = 0
    for seg_len in seg_lens:
        seg_end = cursor + seg_len
        seg_am = am_cpu[cursor:seg_end]
        cnt = int(seg_am.sum().item())
        if cnt > 0:
            if cnt > r_tokens or (cnt % 2) != 0:
                raise ValueError(
                    f"physical_dynamics: packed segment action token count {cnt} "
                    f"invalid for r_tokens={r_tokens}"
                )
            nz = seg_am.nonzero(as_tuple=True)[0]
            first_rel = int(nz[0].item())
            last_rel = int(nz[-1].item())
            if (last_rel - first_rel + 1) != cnt:
                raise ValueError(
                    "physical_dynamics: packed segment action tokens are not contiguous"
                )
            starts_list.append(cursor + first_rel)
            lens_list.append(cnt)
        cursor = seg_end

    if len(starts_list) != int(n_rows):
        raise ValueError(
            f"physical_dynamics: packed sequence has {len(starts_list)} action segments "
            f"but pd batch has {n_rows} rows"
        )
    if row_valid is not None:
        rv_cpu = row_valid.detach().bool().cpu()
        for j, cnt in enumerate(lens_list):
            if cnt < r_tokens and bool(rv_cpu[j, cnt:].any().item()):
                raise ValueError(
                    f"physical_dynamics: packed segment {j} has {cnt} action tokens "
                    f"but row_valid has active tokens beyond {cnt}"
                )

    dev = action_mask.device
    rows = torch.zeros((n_rows,), dtype=torch.long, device=dev)
    starts = torch.tensor(starts_list, dtype=torch.long, device=dev)
    lens = torch.tensor(lens_list, dtype=torch.long, device=dev)
    return rows, starts, lens


def flow_positions(
    position_ids: torch.Tensor,
    starts: torch.Tensor,
    action_rows: torch.Tensor,
    pd_pos: torch.Tensor,
    lens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rewrite mRoPE ``position_ids`` ``[L, B, S]`` on flow tokens to ``base + pd_pos``."""
    out = position_ids.clone()
    n, R = pd_pos.shape
    if n == 0:
        return out
    if lens is None:
        idx = starts[:, None] + torch.arange(R, device=starts.device)[None, :]
        rows = action_rows[:, None].expand(n, R)
        base = position_ids[:, action_rows, starts]  # [L, n]
        out[:, rows, idx] = base[:, :, None] + pd_pos.to(position_ids.dtype)[None]
        return out

    lens_list = lens.detach().cpu().tolist()
    starts_list = starts.detach().cpu().tolist()
    rows_list = action_rows.detach().cpu().tolist()
    pos_typed = pd_pos.to(position_ids.dtype)
    for j, (r_idx, s_idx, length) in enumerate(zip(rows_list, starts_list, lens_list)):
        base = position_ids[:, r_idx, s_idx : s_idx + 1]
        out[:, r_idx, s_idx : s_idx + length] = base + pos_typed[j, :length][None, :]
    return out


def block_bounds(
    block_id: torch.Tensor,
    known: torch.Tensor,
    n_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-token block start ``s``, block end ``e``, and known prefix end ``u`` ``[n, R]``."""
    n, R = block_id.shape
    dev = block_id.device
    if n == 0 or n_blocks == 0:
        empty = torch.zeros((n, R), dtype=torch.long, device=dev)
        return empty, empty, empty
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


def flow_startend(
    startend: torch.Tensor,
    starts: torch.Tensor,
    action_rows: torch.Tensor,
    block_id: torch.Tensor,
    known: torch.Tensor,
    key_hidden: torch.Tensor,
    row_valid: torch.Tensor,
    n_blocks: int,
    lens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rewrite FlashMask ``startend`` ``[B, 1, S, 2] = (LTS, UTE)`` on flow-token columns."""
    out = startend.clone()
    n, R = block_id.shape
    if n == 0:
        return out
    S = startend.shape[2]
    s, e, u = block_bounds(block_id, known.bool(), n_blocks)
    off = starts[:, None].long()
    kn = known.bool()
    lts = torch.where(kn, torch.where(key_hidden.bool(), u, e), e) + off
    ute = torch.where(kn, s, u) + off
    rv = row_valid.bool() & (block_id >= 0)
    lts = torch.where(rv, lts, torch.zeros_like(lts))
    ute = torch.where(rv, ute, torch.full_like(ute, S))
    if lens is None:
        cols = off + torch.arange(R, device=starts.device)[None, :]
        rows = action_rows[:, None].expand(n, R)
        out[rows, 0, cols, 0] = lts.to(out.dtype)
        out[rows, 0, cols, 1] = ute.to(out.dtype)
        return out

    lens_list = lens.detach().cpu().tolist()
    starts_list = starts.detach().cpu().tolist()
    rows_list = action_rows.detach().cpu().tolist()
    lts_t = lts.to(out.dtype)
    ute_t = ute.to(out.dtype)
    for j, (r_idx, s_idx, length) in enumerate(zip(rows_list, starts_list, lens_list)):
        out[r_idx, 0, s_idx : s_idx + length, 0] = lts_t[j, :length]
        out[r_idx, 0, s_idx : s_idx + length, 1] = ute_t[j, :length]
    return out


def dense_from_startend(startend: torch.Tensor) -> torch.Tensor:
    """Expand FlashMask ``startend`` ``[B, 1, S, 2]`` into dense visibility ``[B, S, S]`` bool."""
    lts = startend[:, 0, :, 0].long()
    ute = startend[:, 0, :, 1].long()
    S = lts.shape[1]
    q = torch.arange(S, device=lts.device).view(1, S, 1)
    return (q >= ute.unsqueeze(1)) & (q < lts.unsqueeze(1))
