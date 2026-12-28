"""Opt-in Action-Expert masked token compaction for Physical Dynamics.

Compacts only layout-invalid ``<|action|>`` tokens that have neither shifted-CE supervision
nor Physical Dynamics supervision on the Action-Expert MLP/Attention projections, while
keeping dense text, GatedDeltaNet, and FlashMask / SDPA sequence lengths intact.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from wall_x.model.physical_dynamics.config import resolve_physical_dynamics_config
from wall_x.model.physical_dynamics.forward import extract_pd_batch
from wall_x.model.physical_dynamics.rows import ROLE_GEN
from wall_x.model.qact.qwen3_5.runtime.action.layout import TwoExpertLayout


@dataclass(frozen=True)
class ActionCompaction:
    dense_shape: tuple[int, int]
    keep: torch.Tensor
    global_positions: torch.Tensor
    keep_mask: torch.Tensor
    text_shape: tuple[int, int]
    _removed_global_positions: torch.Tensor | None = None

    @property
    def removed_global_positions(self) -> torch.Tensor:
        if self._removed_global_positions is not None:
            return self._removed_global_positions
        return self.global_positions.index_select(
            0, (~self.keep_mask).nonzero(as_tuple=True)[0]
        )

    @property
    def dense_count(self) -> int:
        return self.dense_shape[0] * self.dense_shape[1]

    @property
    def kept_count(self) -> int:
        return int(self.keep.numel())

    def pack(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2 or tuple(x.shape[:2]) != self.dense_shape:
            raise ValueError("compaction dense shape mismatch")
        return x.flatten(0, 1).index_select(0, self.keep).unsqueeze(0)

    def scatter(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2 or tuple(x.shape[:2]) != (1, self.kept_count):
            raise ValueError("compaction compact shape mismatch")
        flat = x.new_zeros((self.dense_count, *x.shape[2:]))
        return flat.index_copy(0, self.keep, x.squeeze(0)).reshape(
            *self.dense_shape, *x.shape[2:]
        )

    def check_flash_mask(self, mask: torch.Tensor) -> None:
        if mask is None or tuple(mask.shape) != (
            self.text_shape[0],
            1,
            self.text_shape[1],
            2,
        ):
            raise ValueError("compaction requires original dense FlashMask startend")
        columns = mask[:, 0].flatten(0, 1).index_select(0, self.global_positions)
        is_invisible = (columns[:, 0] == 0) & (columns[:, 1] == self.text_shape[1])
        ok = (self.keep_mask | is_invisible).all()
        if ok.is_cuda:
            torch._assert_async(ok, "removed action token is a visible attention key")
        elif not bool(ok):
            raise ValueError("removed action token is a visible attention key")

    def counts(self) -> dict[str, Any]:
        return {
            "dense_action_tokens": self.dense_count,
            "kept_action_tokens": self.kept_count,
            "removed_action_tokens": self.dense_count - self.kept_count,
            "dense_text_tokens": self.text_shape[0] * self.text_shape[1],
            "flash_and_gdn_tokens_unchanged": True,
            "legacy_mfu_estimator_uses_dense_lengths": True,
        }


@dataclass(frozen=True)
class CompactTwoExpertLayout(TwoExpertLayout):
    compaction: ActionCompaction | None = None


def attach(
    layout: TwoExpertLayout | None,
    plan: ActionCompaction | None,
) -> TwoExpertLayout | None:
    if plan is None:
        return layout
    if layout is None or layout.token_perm is not None:
        raise ValueError("compaction requires non-packed TwoExpertLayout")
    start, end = layout.expert_segments[1]
    if end - start != plan.dense_count:
        raise ValueError("compaction layout dense count mismatch")
    return CompactTwoExpertLayout(**vars(layout), compaction=plan)


def make_plan(
    layout: Mapping[str, Any],
    action_mask: torch.Tensor | None,
    labels: torch.Tensor | None,
    pd: Mapping[str, torch.Tensor],
) -> ActionCompaction | None:
    """Build an ``ActionCompaction`` plan after dense PD embedding/noise preparation."""
    if labels is None or action_mask is None:
        return None
    pd_norm = extract_pd_batch(dict(pd), pop=False) if "pd_role" not in pd else pd
    rv = layout["row_valid"].bool()
    if rv.ndim != 2 or action_mask.ndim != 2 or labels.shape != action_mask.shape:
        raise ValueError("compaction input shape mismatch")
    if rv.numel() == 0:
        return None
    pos = action_mask.bool().flatten().nonzero(as_tuple=True)[0]
    if pos.numel() != rv.numel():
        raise ValueError("compaction action/layout token count mismatch")

    dev = action_mask.device
    predictor = torch.zeros_like(action_mask, dtype=torch.bool)
    predictor[:, :-1] = labels[:, 1:] != -100
    predictor[:, 0] = True

    role = pd_norm["pd_role"].to(dev)
    dim_valid = pd_norm["pd_dim_valid"].to(dev).bool()
    label = pd_norm["pd_label"].to(dev).bool()
    block_id = pd_norm["pd_block_id"].to(dev)
    supervised = (
        ((role == ROLE_GEN).unsqueeze(-1) & dim_valid & label).any(-1)
        & (block_id >= 0).unsqueeze(-1)
    ).flatten(1)
    if tuple(supervised.shape) != tuple(rv.shape):
        raise ValueError("compaction supervision/layout shape mismatch")

    keep_mask = (
        rv.to(dev).flatten()
        | supervised.flatten()
        | predictor.flatten().index_select(0, pos)
    )
    keep = keep_mask.nonzero(as_tuple=True)[0]
    if keep.numel() == 0 or keep.numel() == rv.numel():
        return None
    return ActionCompaction(
        tuple(rv.shape),
        keep,
        pos,
        keep_mask,
        tuple(action_mask.shape),
    )


def enabled_for(
    config,
    *,
    training: bool,
    labels: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    packing: bool,
    interleave_active: bool = False,
    history: bool = False,
    past_key_values=None,
    cache_position=None,
    use_cache: bool = False,
    output_hidden_states: bool = False,
    output_attentions: bool = False,
) -> bool:
    vc = config.vla_config
    pd_cfg = resolve_physical_dynamics_config(config)
    return bool(
        pd_cfg.enabled
        and pd_cfg.masked_token_compaction
        and training
        and labels is not None
        and input_ids is not None
        and not packing
        and not interleave_active
        and not history
        and past_key_values is None
        and cache_position is None
        and not use_cache
        and not output_hidden_states
        and not output_attentions
        and not getattr(config, "output_hidden_states", False)
        and not getattr(config, "output_attentions", False)
        and not vc.action_linear_attention
        and vc.use_mot
        and vc.mlp_moe
        and vc.norm_moe
        and getattr(config, "_attn_implementation", None)
        in {"flash_mask", "sdpa", "eager"}
    )


def execution_counts(
    model,
    plan: ActionCompaction | None,
    pd_h: torch.Tensor,
    input_ids: torch.Tensor,
) -> dict[str, Any]:
    """Update local observed Action-Expert compaction counters on ``model`` without stdout spam."""
    dense = int(pd_h.shape[0]) * int(pd_h.shape[1])
    kept = dense if plan is None else plan.kept_count
    current = {
        "dense_action_tokens": dense,
        "kept_action_tokens": kept,
        "removed_action_tokens": dense - kept,
        "dense_text_tokens": int(input_ids.numel()),
        "flash_and_gdn_tokens_unchanged": True,
        "legacy_mfu_estimator_uses_dense_lengths": True,
    }
    model._last_masked_token_compaction = current
    return current
