"""Runtime boundaries without loading weights or accessing hardware."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wall_x.inference.dual_head import wire
from wall_x.inference.dual_head._reference.serving import (
    reference_assets_loader as assets,
)
from wall_x.inference.dual_head._reference.serving import v24_guards as guards
from wall_x.inference.dual_head.engine import DualHeadEngine
from wall_x.inference.oss10.protocol import RequestError
from wall_x.trainer.rng import capture_rng, restore_rng


def test_onset_uses_relative_arm_displacement():
    obs = np.zeros(26)
    obs[0] = obs[10] = 0.55
    action = np.zeros((32, 26))
    action[12:, 20] = 0.2
    mask = np.ones(26, dtype=bool)

    def shift():
        return guards.apply_base_onset_shift_guard(
            action, obs, mask, dataset_key="ex_normal/gripper-G"
        )

    action[0, 0] = 0.04
    assert not shift()
    action[0, 0] = 0.01
    with guards.selfcheck_guard_scope(bypass=True):
        assert not shift()
    assert shift() and action[6, 20] == 0.2


@pytest.mark.parametrize("count,protected", [(32, 2), (33, 3)])
def test_committed_angles_are_immutable(count, protected):
    rows = np.zeros((count, 7))
    rows[:, 5] = np.pi - 0.01
    rows[:protected, 5] = -np.pi + 0.01
    anchor = {"follow1_pos": rows[-1]}
    result = wire._unwrap_serialized_euler_trajectories(
        {"follow1_pos": rows.tolist()}, anchor, committed_d=3
    )
    out = np.asarray(result["follow1_pos"])
    np.testing.assert_array_equal(out[:protected], rows[:protected])
    assert np.max(np.abs(np.diff(out[:, 5]))) < 0.03


def test_package_assets_do_not_escape(tmp_path, monkeypatch):
    root = tmp_path / "model"
    root.mkdir()
    outside = tmp_path / "external.json"
    outside.touch()
    (root / "link").symlink_to(outside)
    monkeypatch.chdir(tmp_path)
    for path in ("../external.json", "external.json", str(outside), "link"):
        assert assets._resolve_existing_path(path, ckpt_dir=root) is None
    local = root / "valid"
    assets._atomic_write_bytes(local, b"ok")
    assert assets._resolve_existing_path("valid", ckpt_dir=root) == local
    assert local.read_bytes() == b"ok"


@pytest.mark.parametrize(
    "image", [b"not JPEG", b"x" * (6 * 1024**2 + 1), "A" * (8 * 1024**2 + 4)]
)
def test_internal_images_checked_before_opencv(monkeypatch, image):
    import cv2

    monkeypatch.setattr(cv2, "imdecode", lambda *args: pytest.fail("unbounded decode"))
    state = dict(follow1_pos=[0] * 7, follow2_pos=[0] * 7)
    with pytest.raises(RequestError, match="oversized JPEG"):
        DualHeadEngine.__new__(DualHeadEngine)._prepare(
            dict(state=state, views={"camera_front": image})
        )


def test_config_reuses_only_the_verified_package(tmp_path, monkeypatch):
    from wall_x.inference.dual_head._reference.infer.infer_config import InferConfig
    from wall_x.inference.oss10 import bundle

    calls = []
    monkeypatch.setattr(bundle, "verify_release", calls.append)

    def check(self, path):
        with pytest.raises(FileNotFoundError, match="config.yml"):
            self._load_train_config(path)

    monkeypatch.setattr(InferConfig, "_load_all_configs", check)
    primary = InferConfig(str(tmp_path))
    InferConfig(str(tmp_path), _shared_config=primary)
    InferConfig(str(tmp_path / "other"), _shared_config=primary)
    assert calls == [tmp_path, tmp_path / "other"]


@pytest.mark.parametrize("legacy", [True, False])
def test_restricted_rng_roundtrip(tmp_path, legacy):
    path = tmp_path / "rng.pt"
    state = capture_rng()
    if legacy:
        state["numpy"] = np.random.get_state()
    torch.save(state, path)
    if not legacy:
        assert isinstance(torch.load(path, weights_only=True)["numpy"][1], list)

    def draw():
        return (random.random(), np.random.normal(), torch.rand(1).item())

    expected = draw()
    restore_rng(path)
    assert draw() == expected


def test_zero_uniform_init_stays_finite(monkeypatch):
    pytest.importorskip(
        "transformers",
        minversion="5.2.0",
        reason="Qwen3.5 requires the WALL-OSS-1.0 environment",
    )
    from wall_x.model.qact.qwen3_5 import modeling_qwen3_5 as model

    monkeypatch.setattr(model, "FusedRMSNormGated", None)
    uniform = torch.Tensor.uniform_

    def edge(tensor, *args, **kwargs):
        if args == (0, 16):
            return tensor.zero_()
        return uniform(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "uniform_", edge)
    cfg = SimpleNamespace(
        hidden_size=8,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=2,
        hidden_act="silu",
        rms_norm_eps=1e-6,
    )
    layer = model.Qwen3_5GatedDeltaNet(cfg, 0)
    assert torch.isfinite(layer.A_log).all()


def test_oversized_internal_jpeg_rejected_before_opencv(monkeypatch):
    import io

    import cv2
    from PIL import Image

    stream = io.BytesIO()
    Image.new("RGB", (8, 8)).save(stream, "JPEG")
    image = bytearray(stream.getvalue())
    # Only replace the JPEG SOF0 dimensions. Never allocate the advertised pixels.
    offset = image.index(b"\xff\xc0") + 5
    image[offset : offset + 4] = (3000).to_bytes(2, "big") * 2
    monkeypatch.setattr(cv2, "imdecode", lambda *args: pytest.fail("unbounded decode"))
    state = dict(follow1_pos=[0] * 7, follow2_pos=[0] * 7)
    with pytest.raises(RequestError, match="oversized JPEG"):
        DualHeadEngine.__new__(DualHeadEngine)._prepare(
            dict(state=state, views={"camera_front": bytes(image)})
        )


def test_unsupported_interleaving_is_not_silently_ignored():
    pytest.importorskip(
        "transformers",
        minversion="5.2.0",
        reason="Qwen3.5 requires the WALL-OSS-1.0 environment",
    )
    from wall_x.model.qact.qwen3_5.configuration_qwen3_5 import VLAConfig

    with pytest.raises(NotImplementedError, match="interleaving"):
        VLAConfig(action_interleave_enabled=True)
