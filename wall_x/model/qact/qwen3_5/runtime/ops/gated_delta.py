"""Post-convolution QKV packing and gate computation for GatedDeltaNet."""

import os

import torch
import torch.nn.functional as F


def pack_gated_delta_qkv_pytorch(
    module,
    mixed_qkv: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch split of post-conv mixed_qkv into per-head q/k/v."""
    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(
        mixed_qkv,
        [
            module.key_dim,
            module.key_dim,
            module.value_dim,
        ],
        dim=-1,
    )

    query = query.reshape(batch_size, seq_len, -1, module.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, module.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, module.head_v_dim)
    if module.num_v_heads // module.num_k_heads > 1:
        query = query.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)
        key = key.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)
    return query, key, value


def preprocess_gated_delta_inputs(
    module,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Pure-PyTorch pack + beta/g gates; defers qk L2 norm (returns ``True``)."""
    query, key, value = pack_gated_delta_qkv_pytorch(
        module, mixed_qkv, batch_size, seq_len
    )
    beta = b.sigmoid()
    # If the model is loaded in fp16, without the .float() here, A might be -inf
    g = -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)
    return query, key, value, beta, g, True


def _resolve_chunk_gated_delta_rule():
    """Resolve the GDN chunk kernel: FlashQLA first, fla's Triton fallback.

    FlashQLA (QwenLM, TileLang) is call-compatible with
    ``fla.ops.gated_delta_rule.chunk_gated_delta_rule`` and measures ~1.25x
    layer fwd+bwd on H100 (16x128 k / 32x128 v heads) with far fewer
    launches. Only the chunked-prefill kernel is covered -- the decode path
    (fused_recurrent) stays on fla. First use JIT-compiles ~5 TileLang
    kernels (~90 s; the cache keys on the cu_seqlens segment count, not on
    sequence length, so fixed-bs batch-mode training compiles once).

    Resolution lives entirely HERE, including the fla fallback import:
    consumers import the resolved ``chunk_gated_delta_rule`` from this
    module and never touch either backend directly (the fla import block is
    duplicated across three modeling files, and patching only one of them
    silently benchmarked the wrong kernel once already). Opt out with
    WALLX_DISABLE_FLASH_QLA=1. The fallback is deliberately loud. Returns
    None when no backend is installed (GDN layers are unusable then anyway;
    the decode-path symbols come from fla alone).
    """
    try:
        from fla.ops.gated_delta_rule import (
            chunk_gated_delta_rule as fla_chunk_fn,
        )
    except Exception:  # noqa: BLE001 -- fla optional
        return None
    if os.environ.get("WALLX_DISABLE_FLASH_QLA", "0") == "1":
        return fla_chunk_fn
    try:
        from flash_qla import chunk_gated_delta_rule as qla_chunk_fn

        return qla_chunk_fn
    except Exception as exc:  # noqa: BLE001 -- loud: a silent revert to the
        # fla kernel would invalidate benchmarks unnoticed.
        print(
            "[WallX] WARNING: flash_qla unavailable, GDN chunk kernel falls "
            f"back to fla: {type(exc).__name__}: {exc}"
        )
        return fla_chunk_fn


chunk_gated_delta_rule = _resolve_chunk_gated_delta_rule()
