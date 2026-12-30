"""Request-local B0 prefill and action-only denoising for single-request serving."""

from collections import OrderedDict
from functools import partial

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from wall_x.model.qact.qwen3_5.qwen3_5_vla_attention import apply_rotary_pos_emb


def _attention(mod, x, cos, sin, mask, prefix_k, prefix_v):
    b, n, _ = x.shape
    d = mod.head_dim
    query, gate = mod.q_proj_action(x).view(b, n, -1, 2 * d).chunk(2, dim=-1)
    q = mod.q_norm_action(query.contiguous()).transpose(1, 2)
    k = mod.k_norm_action(mod.k_proj_action(x).view(b, n, -1, d)).transpose(1, 2)
    v = mod.v_proj_action(x).view(b, n, -1, d).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    output, _ = sdpa_attention_forward(
        mod,
        q,
        torch.cat((prefix_k, k), dim=2),
        torch.cat((prefix_v, v), dim=2),
        mask,
        dropout=0.0,
        scaling=mod.scaling,
        is_causal=False,
    )
    return mod.o_proj_action(output.reshape(b, n, -1) * torch.sigmoid(gate.flatten(2)))


def _decode(lm, context, x, cond):
    cos, sin, mask, *kv = context
    x = x[..., : lm.config.vla_config.dim_inputs[1]].to(lm.embed_tokens.weight.dtype)
    keys = iter(kv)
    for layer in lm.layers:
        y, gate = layer.input_layernorm_action(x, cond)
        # B0 linear layers mix only language tokens. The action residual
        # still receives the modulated norm at those layers.
        if layer.layer_type == "full_attention":
            y = _attention(layer.self_attn, y, cos, sin, mask, next(keys), next(keys))
        x = x + y * gate
        y, gate = layer.post_attention_layernorm_action(x, cond)
        x = x + layer.mlp_action_expert(y) * gate
    return lm.norm_action(x, cond)[0]


class _Replay:
    """One static action evaluation, replayed with new embeddings and time."""

    def __init__(self, lm, context, x, cond):
        self.context = [t.clone() for t in context]
        self.x, self.cond = x.clone(), cond.clone()
        with (
            torch.cuda.device(x.device),
            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
        ):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    _decode(lm, self.context, self.x, self.cond)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.result = _decode(lm, self.context, self.x, self.cond)
            torch.cuda.current_stream().wait_stream(stream)

    def __call__(self, x, cond):
        self.x.copy_(x)
        self.cond.copy_(cond)
        self.graph.replay()
        return self.result


class ActionDecoder:
    """Owned by a model; the engine lock serializes prefill and replay."""

    def __init__(self, graph):
        self.graph = graph
        self.graphs = OrderedDict()

    def prefill(self, backbone, inner, layout, x, cond, role):
        lm = backbone.language_model
        cfg = lm.config.vla_config
        if (
            lm.training
            or lm.config._attn_implementation != "sdpa"
            or cfg.action_linear_attention
            or getattr(cfg, "action_cross_attention", False)
            or getattr(lm, "adarms_mode", None) == "single"
        ):
            raise ValueError(
                "Cached inference requires B0 SDPA with per-layer adaptive norms"
            )
        first = next(
            layer.self_attn
            for layer in lm.layers
            if layer.layer_type == "full_attention"
        )
        captured = {}

        def capture(module, args, kwargs):
            for key in ("position_embeddings", "attention_mask", "action_mask"):
                captured[key] = kwargs[key]

        hook = first.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            out = backbone(
                **dict(inner, use_cache=True, pd_cached_prefill=True),
                pd_action_embeds=x,
                pd_adarms_cond=cond,
                pd_layout=layout,
            )
        finally:
            hook.remove()
        n = x.shape[1]
        action = captured["action_mask"].bool()
        mask = captured["attention_mask"]
        if mask.ndim == 3:
            mask = mask[:, None].bool()
        if (
            action.shape[1] <= n
            or action[:, :-n].any()
            or not action[:, -n:].all()
            or mask.dtype != torch.bool
            or mask[..., :-n, -n:].any()
        ):
            raise ValueError("Expected independent prefix and contiguous action suffix")
        context = [t[..., -n:, :].contiguous() for t in captured["position_embeddings"]]
        context.append(mask[..., -n:, :].contiguous())
        # Both GatedDeltaNet states stay at prefill. No action token
        # consumes or advances them. Never append stale action KV.
        cache = out.past_key_values
        for i, layer in enumerate(lm.layers):
            if layer.layer_type == "full_attention":
                context.extend(
                    [cache.key_cache[i][:, :, :-n], cache.value_cache[i][:, :, :-n]]
                )
        if not self.graph:
            return out.action_embeds, partial(_decode, lm, context)
        signature = tuple((t.shape, t.dtype, t.device) for t in (*context, x, cond))
        key = (signature, role.cpu().numpy().tobytes())
        replay = self.graphs.pop(key, None)
        if replay is None:
            if len(self.graphs) >= 4:
                self.graphs.popitem(last=False)
            replay = _Replay(lm, context, x, cond)
        else:
            for dest, src in zip(replay.context, context):
                dest.copy_(src)
        self.graphs[key] = replay
        return out.action_embeds, replay
