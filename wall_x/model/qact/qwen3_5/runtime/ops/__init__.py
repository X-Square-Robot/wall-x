"""Operator proxy layer with runtime fallback backends."""

from wall_x.model.qact.qwen3_5.runtime.ops.activation import silu_and_mul
from wall_x.model.qact.qwen3_5.runtime.ops.adarmsnorm import adarmsnorm
from wall_x.model.qact.qwen3_5.runtime.ops.moe import (
    two_expert_pack,
    two_expert_unpack,
)
from wall_x.model.qact.qwen3_5.runtime.ops.norm import (
    add_rmsnorm,
    gated_rmsnorm,
    rmsnorm,
)
from wall_x.model.qact.qwen3_5.runtime.ops.position import pos_embed_interp
from wall_x.model.qact.qwen3_5.runtime.ops.qwen35_index import qwen35_get_rope_index
from wall_x.model.qact.qwen3_5.runtime.ops.rope import rope, rot_pos_emb

__all__ = [
    "rmsnorm",
    "adarmsnorm",
    "add_rmsnorm",
    "gated_rmsnorm",
    "silu_and_mul",
    "pos_embed_interp",
    "rope",
    "rot_pos_emb",
    "two_expert_pack",
    "two_expert_unpack",
    "qwen35_get_rope_index",
]
