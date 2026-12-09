"""Operator proxy layer with runtime fallback backends."""

from wall_x.model.qact.qwen3_5.runtime.ops.activation import silu_and_mul
from wall_x.model.qact.qwen3_5.runtime.ops.adarmsnorm import adarmsnorm
from wall_x.model.qact.qwen3_5.runtime.ops.index import get_rope_index, get_window_index
from wall_x.model.qact.qwen3_5.runtime.ops.moe import (
    permute,
    two_expert_pack,
    two_expert_unpack,
    unpermute,
)
from wall_x.model.qact.qwen3_5.runtime.ops.norm import (
    add_rmsnorm,
    gated_rmsnorm,
    layernorm,
    rmsnorm,
    scaled_add_layernorm,
)
from wall_x.model.qact.qwen3_5.runtime.ops.position import pos_embed_interp
from wall_x.model.qact.qwen3_5.runtime.ops.qwen35_index import qwen35_get_rope_index
from wall_x.model.qact.qwen3_5.runtime.ops.rope import m_rope, rope, rot_pos_emb

__all__ = [
    "rmsnorm",
    "layernorm",
    "scaled_add_layernorm",
    "adarmsnorm",
    "add_rmsnorm",
    "gated_rmsnorm",
    "silu_and_mul",
    "pos_embed_interp",
    "rope",
    "m_rope",
    "rot_pos_emb",
    "permute",
    "unpermute",
    "two_expert_pack",
    "two_expert_unpack",
    "get_rope_index",
    "qwen35_get_rope_index",
    "get_window_index",
]
