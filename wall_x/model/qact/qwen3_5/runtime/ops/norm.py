"""Qwen3.5 RMS normalization operators."""

import torch

from wall_x.model.qact.qwen3_5.runtime.ops.base import OpsProxy


class RMSNormOp(OpsProxy):
    """RMS normalization with optional zero-centered weights."""

    def _pytorch_fallback(self, hidden_states, weight, eps=1e-6, zero_centered=False):
        """Normalize in float32 and return the original dtype."""
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + eps)
        if zero_centered:
            weight = weight + 1.0
        return (weight * hidden_states).to(input_dtype)


class AddRMSNormOp(OpsProxy):
    """Fused residual-add + RMSNorm.

    add_rmsnorm(residual, input, weight, eps, zero_centered=False)
        -> (sum_output, norm_output)
    where sum_output = residual + input (materialized, reused by the next
    residual add) and norm_output = RMSNorm(sum_output) * weight_effective.
    """

    def _pytorch_fallback(
        self, residual, input, weight, eps=1e-6, inference=False, zero_centered=False
    ):
        sum_output = residual + input
        input_dtype = sum_output.dtype
        x = sum_output.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + eps)
        if zero_centered:
            weight = weight + 1.0
        norm_output = (weight * x).to(input_dtype)
        return sum_output, norm_output


class GatedRMSNormOp(OpsProxy):
    """Gated RMSNorm used at the end of GatedDeltaNet:

    gated_rmsnorm(input, gate, weight, eps)
        = (RMSNorm(input) * weight) * silu(gate)

    """

    def _pytorch_fallback(self, input, gate, weight, eps=1e-6, inference=False):
        input_dtype = input.dtype
        hidden_states = input.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + eps)
        hidden_states = weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * torch.nn.functional.silu(gate.to(torch.float32))
        return hidden_states.to(input_dtype)


rmsnorm = RMSNormOp()
add_rmsnorm = AddRMSNormOp()
gated_rmsnorm = GatedRMSNormOp()
