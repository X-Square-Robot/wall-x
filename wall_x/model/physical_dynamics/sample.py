"""Physical Dynamics Euler ODE sampling for Qwen3.5 VLA open-loop evaluation and serving."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

import torch

from wall_x.model.physical_dynamics.forward import (
    embed,
    extract_pd_batch,
    layout_args,
)
from wall_x.model.physical_dynamics.rows import (
    ROLE_GEN,
    ROLE_KNOWN,
    output_heads,
)

X_PRED_CLAMP = 0.05

_INNER_KWARGS: tuple[str, ...] = ("positional_masks",)
_DROP_KEYS: tuple[str, ...] = (
    "labels",
    "action_chunk",
    "dof_mask",
    "sample_time",
    "flow_loss_mask",
    "logits_to_keep",
)


def _inner_batch(model, batch: Mapping[str, Any]) -> dict[str, Any]:
    params = inspect.signature(model.model.forward).parameters
    named = {
        k for k, p in params.items() if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
    }
    return {
        k: v
        for k, v in batch.items()
        if k not in _DROP_KEYS and (k in named or k in _INNER_KWARGS)
    }


@torch.no_grad()
def sample(
    model,
    batch: Mapping[str, Any],
    nfe: int = 10,
    generator: torch.Generator | None = None,
    last_step_xhat: bool | None = None,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample Physical Dynamics fields ``[n_action_rows, R_max, 2, D]`` in normalized space.

    Accepts batches with either canonical ``pd_*`` or legacy ``cb_*`` tensor keys.
    """
    if nfe < 1:
        raise ValueError(f"Physical Dynamics sample requires nfe >= 1, got {nfe}")
    work = dict(batch)
    pd = extract_pd_batch(work, pop=True)
    if not pd:
        raise ValueError(
            "Physical Dynamics sample: batch carries neither pd_* nor cb_* tensors"
        )
    ap = model.action_preprocessor
    dev = work["input_ids"].device
    x = pd["pd_values"].to(dev).float()
    dv = pd["pd_dim_valid"].to(dev).bool()
    role = pd["pd_role"].to(dev).long()
    gen = (role == ROLE_GEN).unsqueeze(-1) & dv
    known = (role == ROLE_KNOWN).unsqueeze(-1) & dv
    eps = (
        noise.to(device=dev, dtype=x.dtype)
        if noise is not None
        else torch.randn(x.shape, device=dev, dtype=x.dtype, generator=generator)
    )
    z = torch.where(gen, eps, torch.where(known, x, torch.zeros_like(x)))

    times = ap.get_inference_times(nfe, dev, torch.float32)
    xhat_last = (nfe > 10) if last_step_xhat is None else bool(last_step_xhat)
    if ap.pd_compact_sr_tokens != ("pd_tok_row" in pd):
        raise ValueError("Model and input disagree on compact S/R layout")
    layout = layout_args(pd)
    inner = _inner_batch(model, work)

    decoder = getattr(model, "_pd_decoder", None)
    suffix = None
    for k in range(nfe):
        t = times[k]
        tau = torch.where(
            role == ROLE_KNOWN,
            torch.ones_like(role, dtype=torch.float32),
            torch.where(
                role == ROLE_GEN,
                t.expand(role.shape).float(),
                torch.zeros_like(role, dtype=torch.float32),
            ),
        )
        h, cond = embed(ap, pd, z, tau, dev)
        if decoder is None:
            hidden = model.model(
                **inner,
                pd_action_embeds=h,
                pd_adarms_cond=cond,
                pd_layout=layout,
            ).action_embeds
        elif k == 0:
            hidden, suffix = decoder.prefill(model.model, inner, layout, h, cond, role)
        else:
            hidden = suffix(h, cond)
        x_S, x_R = output_heads(ap, hidden, pd=pd)
        z_S, z_R = z[:, :, 0], z[:, :, 1]
        denom = torch.clamp(1.0 - t, min=X_PRED_CLAMP)
        v_S = (x_S - z_S) / denom
        v_R = (x_R - z_R) / denom
        if k == nfe - 1 and xhat_last:
            step = torch.stack([x_S, x_R], dim=2)
        else:
            step = z + (times[k + 1] - t) * torch.stack([v_S, v_R], dim=2)
        z = torch.where(gen, step, z)
    return z
