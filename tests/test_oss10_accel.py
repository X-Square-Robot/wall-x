"""Exercise cache isolation without GPU or checkpoint dependencies."""

from types import SimpleNamespace

import torch


def test_euler_prefills_once(monkeypatch):
    from importlib import import_module

    sampling = import_module("wall_x.model.physical_dynamics.sample")
    calls = []

    class Decoder:
        def prefill(self, backbone, inner, layout, h, cond, role):
            calls.append("prefill")
            return h, self.step

        def step(self, h, cond):
            calls.append("step")
            return h

    def full(**opts):
        return SimpleNamespace(action_embeds=opts["pd_action_embeds"])

    class Backbone:
        forward = staticmethod(full)
        __call__ = staticmethod(full)

    ap = SimpleNamespace(
        pd_compact_sr_tokens=False,
        get_inference_times=lambda n, *_: torch.linspace(0, 1, n + 1),
    )
    model = SimpleNamespace(model=Backbone(), action_preprocessor=ap)
    values = torch.ones((1, 4, 2, 3))
    role = torch.full((1, 4, 2), sampling.ROLE_GEN)
    role[:, 0] = sampling.ROLE_KNOWN
    pd = dict(pd_values=values, pd_dim_valid=values.bool(), pd_role=role)
    monkeypatch.setattr(sampling, "extract_pd_batch", lambda *a, **k: pd)
    monkeypatch.setattr(sampling, "layout_args", lambda _: {})
    monkeypatch.setattr(sampling, "embed", lambda ap, p, z, t, d: (z, t))
    monkeypatch.setattr(
        sampling, "output_heads", lambda ap, h, pd: (h * 0.75).unbind(2)
    )
    batch = {"input_ids": torch.zeros(1)}
    noise = torch.randn_like(values)
    expected = sampling.sample(model, batch, noise=noise)
    model._pd_decoder = Decoder()
    assert torch.equal(expected, sampling.sample(model, batch, noise=noise))
    assert calls == ["prefill"] + ["step"] * 9
    assert torch.equal(expected[:, 0], values[:, 0])
