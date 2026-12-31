"""Public fallback tests for operator proxies."""

import pytest
import torch

from wall_x.model.core.ops import rmsnorm


def test_rmsnorm_pytorch_fallback_matches_reference():
    x = torch.randn(2, 8, dtype=torch.float32)
    weight = torch.randn(8, dtype=torch.float32)
    eps = 1e-6

    out = rmsnorm.call_with_backend("pytorch", x, weight, eps)

    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    ref = ref * weight
    torch.testing.assert_close(out, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_rmsnorm_cuda_inline_matches_pytorch_when_available():
    if "cuda_inline" not in rmsnorm.available_backends():
        pytest.skip("CUDA inline backend is not available")

    x = torch.randn(2, 16, device="cuda", dtype=torch.float16)
    weight = torch.randn(16, device="cuda", dtype=torch.float16)
    eps = 1e-6

    out = rmsnorm.call_with_backend("cuda_inline", x, weight, eps)
    ref = rmsnorm.call_with_backend("pytorch", x, weight, eps)
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)


def test_empty_expert_bypasses_kernel_without_changing_backend():
    from wall_x.model.qact.qwen3_5.runtime.ops.base import OpsProxy

    class Probe(OpsProxy):
        def _get_cuda_kernel(self):
            def kernel(x):
                assert x.numel() > 0
                return x + 1

            return kernel

        def _pytorch_fallback(self, x):
            return x.clone()

    op = Probe()
    x = torch.zeros(2, 8)
    torch.testing.assert_close(op(x), x + 1)
    torch.testing.assert_close(op(x[:0]), x[:0])
    torch.testing.assert_close(op(x), x + 1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_mrope_matches_forward_and_backward(dtype):
    """Exercise an operator actually shipped in the public CUDA extension."""
    import os

    from wall_x.model.core.ops import _cuda_ext, m_rope

    if os.getenv("WALLX_REQUIRE_CUDA") == "1":
        assert torch.cuda.is_available()
        _cuda_ext.load()
    elif not torch.cuda.is_available() or not _cuda_ext.is_available():
        pytest.skip("Requires a CUDA device and the Wall-X extension")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is unavailable")

    gen = torch.Generator(device="cuda").manual_seed(17)
    theta = torch.randn(3, 2, 13, 64, device="cuda", generator=gen)
    inputs = [
        torch.randn(2, 13, heads, 128, device="cuda", dtype=dtype, generator=gen)
        for heads in (8, 2)
    ]
    upstream = [
        torch.randn(t.shape, device=t.device, dtype=dtype, generator=gen)
        for t in inputs
    ]

    def run(backend):
        # The native path may update both inputs and incoming gradients in place.
        q, k = (x.clone().requires_grad_() for x in inputs)
        if backend == "pytorch":
            # Match CUDA, which accumulates both terms in FP32 before casting.
            q, k = q.float(), k.float()
        out = m_rope.call_with_backend(
            backend, q, k, theta.cos(), theta.sin(), [16, 24, 24]
        )
        grads = torch.autograd.grad(out, (q, k), [x.clone() for x in upstream])
        return tuple(t.to(dtype) for t in (*out, *grads))

    for actual, expected in zip(run("cuda_inline"), run("pytorch"), strict=True):
        torch.testing.assert_close(
            actual, expected, rtol=torch.finfo(dtype).eps, atol=1e-5
        )
