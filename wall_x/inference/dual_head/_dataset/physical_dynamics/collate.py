"""Batch Physical Dynamics (or legacy Cerebellum) rows into padded tensors (CPU, collate & packing time).

Supports both ``pd_*`` (canonical Physical Dynamics) and ``cb_*`` (legacy Cerebellum) key prefixes,
as well as ``concat_physical_dynamics`` / ``concat_cerebellum`` for ``WallxPackingEpilogue`` bins.
"""

from dataclasses import replace
from typing import Dict, Sequence

import numpy as np
import torch

from wall_x.inference.dual_head._dataset.physical_dynamics.blocks import (
    KIND_G,
    PIN_NONE,
    ROLE_ABSENT,
    ROLE_GEN,
    ROLE_KNOWN,
    TASK_B,
    BlockSpec,
    PhysicalDynamicsBlockConfig,
    gather_values,
    layout_rows,
    sample_blocks,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.codec import (
    ARM_SLICES,
    FIELD_DIM,
    TAIL_SLICE,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.fetch import CTRL_IDS

_SUFFIX_KEYS = (
    "values",
    "role",
    "dim_valid",
    "label",
    "row_valid",
    "block_id",
    "kind",
    "offset",
    "pos",
    "known",
    "key_hidden",
    "task",
    "block_tau",
    "block_weight",
    "block_task",
    "block_H",
    "block_L",
    "block_d",
    "block_pin",
    "G",
    "G_mask",
    "G_raw",
    "ctrl_id",
    "ctrl",
    "S_raw",
    "R_raw",
    "base_valid",
    "base_r_ok",
    "base_s_dim_ok",
    "base_r_dim_ok",
    "anchor",
)
_ROW_SUFFIXES = (
    "values",
    "role",
    "dim_valid",
    "label",
    "row_valid",
    "block_id",
    "kind",
    "offset",
    "pos",
    "known",
    "key_hidden",
    "task",
)
_BLOCK_SUFFIXES = (
    "block_tau",
    "block_weight",
    "block_task",
    "block_H",
    "block_L",
    "block_d",
    "block_pin",
    "ctrl",
)
_FIXED_SUFFIXES = (
    "G",
    "G_mask",
    "G_raw",
    "ctrl_id",
    "S_raw",
    "R_raw",
    "base_valid",
    "base_r_ok",
    "base_s_dim_ok",
    "base_r_dim_ok",
    "anchor",
)

PD_OUTPUT_KEYS = frozenset(f"pd_{s}" for s in _SUFFIX_KEYS)
CB_OUTPUT_KEYS = frozenset(f"cb_{s}" for s in _SUFFIX_KEYS)


def _arm_dim_mask():
    m = np.zeros(FIELD_DIM, dtype=bool)
    m[ARM_SLICES["left"]] = True
    m[ARM_SLICES["right"]] = True
    return m


ARM_DIMS = _arm_dim_mask()
TAIL_DIMS = np.zeros(FIELD_DIM, dtype=bool)
TAIL_DIMS[TAIL_SLICE] = True
S_DIMS = ARM_DIMS | TAIL_DIMS


def eval_block_spec(
    cfg: PhysicalDynamicsBlockConfig,
    sample,
    task=TASK_B,
    H=16,
    L=None,
    d=0,
    pin=PIN_NONE,
):
    """Deterministic single block for evaluation (no random sampling)."""
    L = min(cfg.L_max if L is None else L, sample["n_hist"])
    H = min(H, sample["n_fut"])
    if H < 1:
        return []
    return [
        BlockSpec(task=task, H=H, L=L, d=min(d, H - 1), pin=pin, tau=0.0, weight=1.0)
    ]


def _master_only_roles(layout_role, offset, valid_row):
    """Role of the S slot under r_repr=master_only, where it carries M = S composed with R."""
    rs, rr = layout_role[:, 0], layout_role[:, 1]
    m = np.full(len(rs), ROLE_ABSENT, dtype=layout_role.dtype)
    m[(rs == ROLE_KNOWN) & (rr == ROLE_KNOWN)] = ROLE_KNOWN
    m[(rs == ROLE_KNOWN) & (rr == ROLE_ABSENT) & (offset >= 0)] = ROLE_GEN
    m[(rs == ROLE_GEN) | (rr == ROLE_GEN)] = ROLE_GEN
    m[rs == ROLE_ABSENT] = ROLE_ABSENT
    m[~valid_row] = ROLE_ABSENT
    return m


def _normalized(s, normalizer, offsets):
    if "S_n" in s:
        return s["S_n"], s["R_n"]
    if normalizer is None:
        raise ValueError(
            "physical_dynamics: payload is not normalized and no batch normalizer was given"
        )
    return normalizer.normalize_S(s["S"], offsets), normalizer.normalize_R(s["R"])


def collate_physical_dynamics(
    samples,
    normalizer,
    cfg: PhysicalDynamicsBlockConfig,
    rng,
    s_dim_valid=None,
    fixed_specs=None,
    specs_are_eval=True,
    min_r_max: int = 1,
    *,
    key_prefix: str = "pd_",
) -> Dict[str, torch.Tensor]:
    """Collate per-sample payloads into ``pd_*`` (or ``cb_*``) padded tensors."""
    Bn = len(samples)
    offsets = np.arange(-cfg.L_max, cfg.H_max + 1)
    per = []
    for b, s in enumerate(samples):
        if fixed_specs is not None:
            specs = fixed_specs[b]
            if specs_are_eval:
                rows = layout_rows(
                    np.random.default_rng(0),
                    replace(cfg, random_prefix_drop_prob=0.0),
                    specs,
                )
            else:
                rows = layout_rows(rng, cfg, specs)
            S_n, R_n = _normalized(s, normalizer, offsets)
            per.append((specs, rows, gather_values(rows, S_n, R_n)))
            continue
        n_r = int(s["r_ok"][cfg.L_max :].cumprod().sum())
        specs = sample_blocks(rng, cfg, s["n_hist"], s["n_fut"], n_r)
        rows = layout_rows(rng, cfg, specs)
        S_n, R_n = _normalized(s, normalizer, offsets)
        vals = gather_values(rows, S_n, R_n)
        per.append((specs, rows, vals))
    K = max([1] + [len(sp) for sp, _, _ in per])
    R_max = max([int(min_r_max), 1] + [len(r.block_id) for _, r, _ in per])

    p = key_prefix
    out = {
        f"{p}values": np.zeros((Bn, R_max, 2, FIELD_DIM), np.float32),
        f"{p}role": np.zeros((Bn, R_max, 2), np.int8),
        f"{p}dim_valid": np.zeros((Bn, R_max, 2, FIELD_DIM), bool),
        f"{p}label": np.zeros((Bn, R_max, 2, FIELD_DIM), bool),
        f"{p}row_valid": np.zeros((Bn, R_max), bool),
        f"{p}block_id": np.full((Bn, R_max), -1, np.int16),
        f"{p}kind": np.zeros((Bn, R_max), np.int8),
        f"{p}offset": np.zeros((Bn, R_max), np.int16),
        f"{p}pos": np.zeros((Bn, R_max), np.int16),
        f"{p}known": np.zeros((Bn, R_max), bool),
        f"{p}key_hidden": np.zeros((Bn, R_max), bool),
        f"{p}task": np.zeros((Bn, R_max), np.int8),
        f"{p}block_tau": np.zeros((Bn, K), np.float32),
        f"{p}block_weight": np.zeros((Bn, K), np.float32),
        f"{p}block_task": np.zeros((Bn, K), np.int8),
        f"{p}block_H": np.zeros((Bn, K), np.int8),
        f"{p}block_L": np.zeros((Bn, K), np.int8),
        f"{p}block_d": np.zeros((Bn, K), np.int8),
        f"{p}block_pin": np.zeros((Bn, K), np.int8),
        f"{p}G": np.zeros((Bn, 39), np.float32),
        f"{p}G_mask": np.zeros((Bn, 39), bool),
        f"{p}G_raw": np.zeros((Bn, 39), np.float32),
        f"{p}ctrl_id": np.zeros((Bn,), np.int8),
        f"{p}ctrl": np.zeros((Bn, K), np.int8),
        f"{p}S_raw": np.zeros((Bn, cfg.base_rows, FIELD_DIM), np.float32),
        f"{p}R_raw": np.zeros((Bn, cfg.base_rows, FIELD_DIM), np.float32),
        f"{p}base_valid": np.zeros((Bn, cfg.base_rows), bool),
        f"{p}base_r_ok": np.zeros((Bn, cfg.base_rows), bool),
        f"{p}base_s_dim_ok": np.zeros((Bn, cfg.base_rows, FIELD_DIM), bool),
        f"{p}base_r_dim_ok": np.zeros((Bn, cfg.base_rows, FIELD_DIM), bool),
        f"{p}anchor": np.zeros((Bn, 2, 10), np.float32),
    }
    for b, ((specs, rows, vals), s) in enumerate(zip(per, samples)):
        n = len(rows.block_id)
        base = rows.base_row
        is_sr = rows.kind != KIND_G
        role = rows.role.copy()
        s_el = np.zeros((n, FIELD_DIM), bool)
        r_el = np.zeros((n, FIELD_DIM), bool)
        if "s_dim_ok" in s:
            s_el[is_sr] = s["s_dim_ok"][base[is_sr]]
            r_el[is_sr] = s["r_dim_ok"][base[is_sr]]
        else:
            s_el[is_sr] = s["row_valid"][base[is_sr]][:, None] & ARM_DIMS[None, :]
            r_el[is_sr] = s["r_ok"][base[is_sr]][:, None]
        valid_row = np.ones(n, bool)
        valid_row[is_sr] = s["row_valid"][base[is_sr]]
        role[~valid_row] = ROLE_ABSENT
        r_any = (r_el & ARM_DIMS[None, :]).any(-1)
        role[(role[:, 1] != ROLE_GEN) & ~r_any, 1] = ROLE_ABSENT
        drop = bool(s.get("drop_residual", False))
        if drop:
            role[:, 0] = _master_only_roles(rows.role, rows.offset, valid_row)
            role[:, 1] = ROLE_ABSENT
        sdv = S_DIMS if s_dim_valid is None else (S_DIMS & s_dim_valid[b].astype(bool))
        label = np.zeros((n, 2, FIELD_DIM), bool)
        label[:, 0] = s_el & sdv[None, :]
        label[:, 1] = (r_el & ARM_DIMS[None, :]) & (not drop)
        dim_valid = label & (role != ROLE_ABSENT)[:, :, None]
        vals = np.where(dim_valid, vals, 0.0)
        out[f"{p}values"][b, :n] = vals
        out[f"{p}role"][b, :n] = role
        out[f"{p}dim_valid"][b, :n] = dim_valid
        out[f"{p}label"][b, :n] = label
        out[f"{p}row_valid"][b, :n] = True
        out[f"{p}block_id"][b, :n] = rows.block_id
        out[f"{p}kind"][b, :n] = rows.kind
        out[f"{p}offset"][b, :n] = rows.offset
        out[f"{p}pos"][b, :n] = rows.pos
        if drop:
            gen = (role == ROLE_GEN).any(-1)
            known = np.zeros(n, bool)
            for k in np.unique(rows.block_id[rows.block_id >= 0]):
                idx = np.nonzero(rows.block_id == k)[0]
                known[idx] = np.cumsum(gen[idx]) == 0
            out[f"{p}known"][b, :n] = known
        else:
            out[f"{p}known"][b, :n] = rows.known_prefix
        out[f"{p}key_hidden"][b, :n] = rows.key_hidden
        out[f"{p}task"][b, :n] = rows.task
        for k, sp in enumerate(specs):
            out[f"{p}block_tau"][b, k] = sp.tau
            out[f"{p}block_weight"][b, k] = sp.weight
            out[f"{p}block_task"][b, k] = sp.task
            out[f"{p}block_H"][b, k] = sp.H
            out[f"{p}block_L"][b, k] = sp.L
            out[f"{p}block_d"][b, k] = sp.d
            out[f"{p}block_pin"][b, k] = sp.pin
            out[f"{p}ctrl"][b, k] = (
                CTRL_IDS["unknown"] if sp.ctrl_unknown else s["ctrl_id"]
            )
        out[f"{p}G"][b] = (
            s["G_n"]
            if "G_n" in s
            else np.where(s["G_mask"], normalizer.normalize_G(s["G"]), 0.0)
        )
        out[f"{p}G_mask"][b] = s["G_mask"]
        out[f"{p}G_raw"][b] = s["G"]
        out[f"{p}ctrl_id"][b] = s["ctrl_id"]
        out[f"{p}S_raw"][b] = s["S"]
        out[f"{p}R_raw"][b] = s["R"]
        out[f"{p}base_valid"][b] = s["row_valid"]
        out[f"{p}base_r_ok"][b] = s["r_ok"]
        if "s_dim_ok" in s:
            out[f"{p}base_s_dim_ok"][b] = s["s_dim_ok"]
            out[f"{p}base_r_dim_ok"][b] = s["r_dim_ok"]
        out[f"{p}anchor"][b] = s["anchor"]
    if cfg.compact_sr_tokens:
        if cfg.use_g_row:
            raise ValueError("Compact S/R layout excludes the G row")
        # Row-major order interleaves S and R, skipping absent fields.
        pairs = [np.nonzero(roles != ROLE_ABSENT) for roles in out[f"{p}role"]]
        shape = (Bn, max(len(rows) for rows, _ in pairs))
        out[f"{p}tok_row"] = np.full(shape, -1, np.int16)
        out[f"{p}tok_field"] = np.zeros(shape, np.int8)
        out[f"{p}tok_valid"] = np.zeros(shape, bool)
        for b, (rows, fields) in enumerate(pairs):
            n = len(rows)
            out[f"{p}tok_row"][b, :n] = rows
            out[f"{p}tok_field"][b, :n] = fields
            out[f"{p}tok_valid"][b, :n] = True
    return {k: torch.from_numpy(v) for k, v in out.items()}


def collate_cerebellum(
    samples,
    normalizer,
    cfg: PhysicalDynamicsBlockConfig,
    rng,
    s_dim_valid=None,
    fixed_specs=None,
    specs_are_eval=True,
    min_r_max: int = 1,
) -> Dict[str, torch.Tensor]:
    return collate_physical_dynamics(
        samples,
        normalizer,
        cfg,
        rng,
        s_dim_valid=s_dim_valid,
        fixed_specs=fixed_specs,
        specs_are_eval=specs_are_eval,
        min_r_max=min_r_max,
        key_prefix="cb_",
    )


def _pad_dim1(
    tensors: Sequence[torch.Tensor], target_len: int, pad_value=0
) -> torch.Tensor:
    first = tensors[0]
    total_b = sum(int(t.shape[0]) for t in tensors)
    out_shape = (total_b, target_len, *first.shape[2:])
    out = torch.full(out_shape, pad_value, dtype=first.dtype, device=first.device)
    cursor = 0
    for t in tensors:
        b = int(t.shape[0])
        n = int(t.shape[1])
        out[cursor : cursor + b, :n] = t
        cursor += b
    return out


def concat_physical_dynamics(
    parts: Sequence[Dict[str, torch.Tensor]], *, key_prefix: str = "pd_"
) -> Dict[str, torch.Tensor]:
    """Concatenate per-sample ``pd_*`` (or ``cb_*``) tensors across a packed bin, padding
    variable-length row (``R``) and block (``K``) dimensions to the bin maximum."""
    if not parts:
        return {}
    p = key_prefix
    r_max = max(int(m[f"{p}row_valid"].shape[1]) for m in parts)
    k_max = max(int(m[f"{p}block_tau"].shape[1]) for m in parts)
    out: Dict[str, torch.Tensor] = {}
    for sfx in _ROW_SUFFIXES:
        k = f"{p}{sfx}"
        pad_val = (
            -1
            if sfx == "block_id"
            else (False if parts[0][k].dtype == torch.bool else 0)
        )
        out[k] = _pad_dim1([m[k] for m in parts], r_max, pad_value=pad_val)
    for sfx in _BLOCK_SUFFIXES:
        k = f"{p}{sfx}"
        pad_val = False if parts[0][k].dtype == torch.bool else 0
        out[k] = _pad_dim1([m[k] for m in parts], k_max, pad_value=pad_val)
    for sfx in _FIXED_SUFFIXES:
        k = f"{p}{sfx}"
        out[k] = torch.cat([m[k] for m in parts], dim=0)
    return out


def concat_cerebellum(
    parts: Sequence[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    return concat_physical_dynamics(parts, key_prefix="cb_")
