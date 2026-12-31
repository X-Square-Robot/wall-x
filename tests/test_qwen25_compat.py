"""Regression tests for the Wall-OSS-0.5 attention call sites."""

from types import SimpleNamespace

import pytest
import torch


def test_vision_sdpa_handles_variable_block_lengths():
    from wall_x.model.qact.qwen2_5.modeling_qwen2_5_vl import (
        Qwen2_5_VLVisionSdpaAttention,
    )

    attention = Qwen2_5_VLVisionSdpaAttention(None, dim=16, num_heads=2)
    x = torch.randn(5, 16, requires_grad=True)
    offsets = torch.tensor([0, 2, 5], dtype=torch.int32)
    positions = (torch.ones(5, 8), torch.zeros(5, 8))
    y = attention(x, offsets, position_embeddings=positions, max_seqlen=3)
    torch.testing.assert_close(y, attention(x, offsets, None, positions))
    y[:2].sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad[2:]) == 0


@pytest.mark.parametrize("copies", [1, 2])
def test_joint_mrope_preserves_all_three_axes(monkeypatch, copies):
    from wall_x.model.core.attention import joint

    monkeypatch.setattr(joint, "m_rope", joint.m_rope._pytorch_fallback)
    layer = SimpleNamespace(rope_scaling={"mrope_section": [16, 24, 24]})
    theta = torch.randn(3, 1, 5, 64)
    q, k = (torch.randn(1, 5, n, 128) for n in (4, 2))
    embedding = torch.cat([theta] * copies, dim=-1)
    outputs = joint.JointQwen2VLAttention._apply_rotary_pos_embed(
        layer, q, k, embedding.cos(), embedding.sin()
    )
    freq = torch.cat(
        [theta[0, ..., :16], theta[1, ..., 16:40], theta[2, ..., 40:]], dim=-1
    ).unsqueeze(2)
    for x, actual in zip((q, k), outputs):
        a, b = x.chunk(2, dim=-1)
        expected = torch.cat(
            [a * freq.cos() - b * freq.sin(), b * freq.cos() + a * freq.sin()], -1
        )
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("version", "extra", "expected"),
    [
        (
            "4.57.6",
            ["<act>"],
            {"extra_special_tokens": {}, "additional_special_tokens": ["<act>"]},
        ),
        ("4.57.6", {"image_token": "<image>"}, {}),
        ("5.2.0", ["<act>"], {}),
    ],
)
def test_processor_special_tokens(tmp_path, monkeypatch, version, extra, expected):
    import json
    from unittest.mock import Mock

    from wall_x.model.qact import qwen25_processor

    config = tmp_path / "tokenizer_config.json"
    config.write_text(json.dumps({"extra_special_tokens": extra}))
    load = Mock()
    monkeypatch.setattr(qwen25_processor, "__version__", version)
    monkeypatch.setattr(qwen25_processor.AutoProcessor, "from_pretrained", load)
    qwen25_processor.load_processor(tmp_path)
    load.assert_called_once_with(tmp_path, use_fast=True, **expected)


def test_gradient_checkpointing_preserves_vision_kwargs():
    from wall_x.trainer.fsdp_trainer.distribution_strategy import DistributionStrategy

    strategy = SimpleNamespace(_cfg={"use_gradient_checkpointing": True})
    calls = []

    class Transformer:
        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            calls.append(gradient_checkpointing_kwargs)

    custom = SimpleNamespace(
        gradient_checkpointing_enable=lambda: calls.append("custom")
    )
    for model in (Transformer(), custom):
        DistributionStrategy._maybe_enable_grad_ckpt(strategy, model)
    assert calls == [{"use_reentrant": False}, "custom"]


@pytest.mark.parametrize("legacy", [True, False])
def test_state_encoding_round_trip(tmp_path, legacy):
    import dataclasses

    import yaml

    from wall_x._vendor.harrix.utils.train_config import (
        resolve_max_length,
        resolve_state_bins,
        resolve_use_state_string_representation,
    )
    from wall_x.config.loader import load_config

    config = {
        "model_type": "qwen2_5",
        "model": {"config_path": "config.json", "processor_path": "processor"},
        "task": {"dof_config": {"action": 7}, "agent_pos_config": {"state": 8}},
        "data": {"dataset_type": "lerobot", "lerobot_config": {"repo_id": "test"}},
    }
    encoding = {"state_bins": 512, "max_length": 2048}
    config["data" if legacy else "task"]["use_state_string_representation"] = True
    config.setdefault("_raw_data" if legacy else "data", {}).update(encoding)
    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump(config))
    cfg = load_config(str(path))
    processor_data = cfg.build_processor_dict()["data"]
    assert processor_data["use_state_string_representation"] is True
    assert processor_data["state_bins"] == 512
    saved = dataclasses.asdict(cfg)
    assert resolve_use_state_string_representation(saved)
    assert resolve_state_bins(saved) == 512
    assert resolve_max_length(saved) == 2048


def test_serving_rejects_truncated_action_suffix():
    from wall_x._vendor.harrix.utils.train_config import resolve_max_length
    from wall_x._vendor.x2robot_utils.text_templates import preprocesser_call

    class Images:
        merge_size = 2

        def __call__(self, images, **kwargs):
            return {"image_grid_thw": torch.tensor([[1, 32, 32]] * len(images))}

    class Tokenizer:
        pad_token_id = 0

        def convert_tokens_to_ids(self, token):
            assert token == "<|action|>"
            return 2

        def __call__(self, texts, max_length, **kwargs):
            rows = [
                [1] * text.count("<|image_pad|>") + [2] * text.count("<|action|>")
                for text in texts
            ]
            return {"input_ids": torch.tensor(rows)[:, :max_length]}

    def encode(config):
        return preprocesser_call(
            processor=SimpleNamespace(tokenizer=Tokenizer(), image_processor=Images()),
            images=[None] * 3,
            prefix_text=["<|image_pad|>" * 3],
            postfix_text=["<|action|>" * 32],
            inference_mode=True,
            pad_to_128_multiple=False,
            truncation=True,
            max_length=resolve_max_length(config),
        )

    assert encode({})["input_ids"].shape[-1] == 800
    with pytest.raises(ValueError, match="Increase data.max_length"):
        encode({"data": {"max_length": 768}})


def test_serving_preserves_vision_mlp_projection_boundaries():
    from wall_x._vendor.harrix.utils.ckpt_load import reshape_compatible_state_dict
    from wall_x.model.qact.qwen2_5.modeling_qwen2_5_vl import Qwen2_5_VLMLP

    cfg = SimpleNamespace(hidden_size=8, intermediate_size=13, hidden_act="silu")
    model = torch.nn.Module()
    model.visual = torch.nn.Module()
    model.visual.blocks = torch.nn.ModuleList([torch.nn.Module()])
    mlp = Qwen2_5_VLMLP(cfg, bias=True)
    model.visual.blocks[0].mlp = mlp
    reference = Qwen2_5_VLMLP(cfg, bias=True)
    weights = {
        "gate_up_proj.weight": torch.randn(26, 8),
        "gate_up_proj.bias": torch.randn(26),
        "down_proj.weight": torch.randn(8, 13),
        "down_proj.bias": torch.randn(8),
    }
    reference.load_state_dict(weights)
    checkpoint = {"visual.blocks.0.mlp." + k: v for k, v in weights.items()}
    model.load_state_dict(reshape_compatible_state_dict(checkpoint, model.state_dict()))
    for key, expected in reference.state_dict().items():
        torch.testing.assert_close(mlp.state_dict()[key], expected, rtol=0, atol=0)
    x = torch.randn(4, 8)
    torch.testing.assert_close(mlp(x), reference(x), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("opt_in", "allowed"),
    [(None, False), ("0", False), ("invalid", False), ("1", True), ("true", True)],
)
def test_fast_tokenizer_trust_comes_only_from_environment(
    tmp_path, monkeypatch, opt_in, allowed
):
    from unittest.mock import MagicMock, call

    import yaml

    from wall_x.data.backends.lerobot import loader
    from wall_x.model.qact import qwen25_processor
    from wall_x.model.qact.tokenizer_mixin import FastTokenizerMixin

    if opt_in is None:
        monkeypatch.delenv("WALLX_TRUST_REMOTE_CODE", raising=False)
    else:
        monkeypatch.setenv("WALLX_TRUST_REMOTE_CODE", opt_in)
    path = tmp_path / "config.yml"
    path.write_text(
        "processor_path: local\naction_tokenizer_path: fast\n"
        "model_type: qwen2_5\ntrust_remote_code: yes\n"
    )
    cfg = yaml.safe_load(path.read_text())
    assert cfg["trust_remote_code"] is True
    factory = MagicMock(side_effect=lambda *a, **kw: SimpleNamespace(vocab_size=2))
    monkeypatch.setattr(qwen25_processor.AutoProcessor, "from_pretrained", factory)
    monkeypatch.setattr(
        loader, "load_processor", MagicMock(side_effect=lambda p: MagicMock())
    )
    collator = loader.DataCollator.__new__(loader.DataCollator)
    collator.config = cfg
    collator.use_fast_tokenizer = True
    collator._processor_cache = {}
    collator._action_tokenizer_cache = {}

    FastTokenizerMixin().load_tokenizer(cfg, None)
    collator.load_processor()
    collator.load_processor()
    assert factory.call_args_list == [call("fast", trust_remote_code=allowed)] * 2

    if allowed:
        old_tokenizer = collator.train_action_tokenizer
        old_processor = collator.processor
        monkeypatch.delenv("WALLX_TRUST_REMOTE_CODE")
        collator.load_processor()
        factory.assert_called_with("fast", trust_remote_code=False)
        assert collator.train_action_tokenizer is not old_tokenizer
        assert collator.processor is not old_processor


def test_joint_requires_flash_only_at_forward(monkeypatch):
    from wall_x.model.core.attention import joint

    monkeypatch.setattr(joint, "flash_attn_func", None)
    with pytest.raises(ImportError, match="flash-attn"):
        joint.JointQwen2VLFlashAttention.forward(None, None)


def test_oss05_policy_serializes_requests(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor, TimeoutError

    from wall_x._vendor.harrix.serving.policy import wall_x_policy as module

    robot = SimpleNamespace(
        get_observation=lambda state, views: state,
        get_serialized_actions=lambda output, **kw: output,
    )
    monkeypatch.setattr(module, "WallxModelWrapper", lambda config: object())
    monkeypatch.setattr(
        module.WallXPolicy, "_register_robot_preprocessor", lambda self: robot
    )
    policy = module.WallXPolicy(
        SimpleNamespace(robot_type="desktop", smooth_action=False, smooth_gripper=False)
    )
    monkeypatch.setattr(policy, "_apply_smoothing", lambda output: None)
    monkeypatch.setattr(policy, "_is_single_arm_right_only", lambda: False)
    entered = threading.Event()
    release = threading.Event()

    def predict(obs, *args):
        if obs == 1:
            entered.set()
            assert release.wait(5)
        policy.reset()
        return {"id": obs}

    monkeypatch.setattr(policy, "_run_action_infer", predict)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(policy.infer, dict(state=1, views={}, instruction="test"))
        assert entered.wait(5)
        second = pool.submit(policy.infer, dict(state=2, views={}, instruction="test"))
        try:
            assert not second.done()
            with pytest.raises(TimeoutError):
                second.result(timeout=0.1)
        finally:
            release.set()
        assert [first.result()["id"], second.result()["id"]] == [1, 2]
