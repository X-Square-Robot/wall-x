"""CPU protocol/serialization checks for the dual-head service."""

import base64
import copy
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from wall_x.inference.dual_head.engine import DualHeadEngine
from wall_x.inference.dual_head.wire import finalize


@pytest.fixture
def engine(monkeypatch):
    item = DualHeadEngine.__new__(DualHeadEngine)
    item.model_id = "test-model"
    item.wrapper = SimpleNamespace(pd=SimpleNamespace(control_context=None))
    item.robot = SimpleNamespace(
        get_observation=lambda state, views: {"state": state, "views": views}
    )
    return item


@pytest.fixture
def payload():
    return {
        "instruction": "Put the spoon into the bowl.",
        "state": {
            "follow1_pos": [0.3, 0.15, 0.2, 0, 0, 0, 0.5],
            "follow2_pos": [0.3, -0.15, 0.2, 0, 0, 0, 0.45],
        },
        "views": {
            k: np.zeros((16, 16, 3), np.uint8)
            for k in ("face_view", "left_wrist_view", "right_wrist_view")
        },
    }


def test_valid_request_is_not_mutated(engine, payload):
    payload["state"]["head_pos"] = [1.0, 1.0]
    original = copy.deepcopy(payload)
    obs, instruction, kwargs = engine._prepare(payload)
    assert set(obs["state"]) == {"follow1_pos", "follow2_pos"}
    assert kwargs["ctrl_id"] == 1 and kwargs["hist_follow"] is None
    assert payload["state"] == original["state"]


@pytest.mark.parametrize(
    "change",
    [
        {"infer_type": "async"},
        {"api_schema": "public_v2"},
        {"use_history": True},
        {"rtc": {}},
        {"physical_dynamics": {"hist_cmd": [[0] * 26]}},
        {
            "physical_dynamics": {
                "hist_follow": [[0] * 26] * 5,
                "hist_cmd": [[0] * 26] * 5,
            }
        },
        {"physical_dynamics": {"ctrl_id": 1.5}},
        {"physical_dynamics": {"unexpected": 1}},
    ],
)
def test_reject_unsupported_contract(engine, payload, change):
    payload.update(change)
    with pytest.raises(ValueError):
        engine._prepare(payload)


def test_reject_nonfinite_state(engine, payload):
    payload["state"]["follow1_pos"][0] = float("nan")
    with pytest.raises(ValueError):
        engine._prepare(payload)


def test_state_history_without_commands(engine, payload):
    payload["physical_dynamics"] = {"hist_follow": [[0] * 26]}
    engine._prepare(payload)


def test_missing_image_rejected(engine, payload):
    del payload["views"]["face_view"]
    with pytest.raises(ValueError):
        engine._prepare(payload)


def test_wire_preserves_anchor_and_clamps_future_gripper(payload):
    left = np.tile(payload["state"]["follow1_pos"], (33, 1)).astype(np.float64)
    right = np.tile(payload["state"]["follow2_pos"], (33, 1)).astype(np.float64)
    left[1:, 6] = 3
    right[1:, 6] = -1
    out = finalize(
        {"follow1_pos": left, "follow2_pos": right}, payload, "ex_normal/gripper-G"
    )
    assert np.array_equal(out["follow1_pos"][0], payload["state"]["follow1_pos"])
    assert np.min(out["follow2_pos"][1:, 6]) >= 0
    assert np.max(out["follow1_pos"][1:, 6]) == pytest.approx(1.526)
    assert out["action_pred"].shape == (33, 14)
    assert np.isfinite(out["action_pred"]).all()


def test_camera_aliases_match_canonical(engine, payload):
    alias_obs, _, _ = engine._prepare(payload)
    mapping = {
        "face_view": "camera_front",
        "left_wrist_view": "camera_left",
        "right_wrist_view": "camera_right",
    }
    payload["views"] = {mapping[k]: v for k, v in payload["views"].items()}
    canonical_obs, _, _ = engine._prepare(payload)
    assert (
        set(alias_obs["views"]) == set(canonical_obs["views"]) == set(mapping.values())
    )
    for key in canonical_obs["views"]:
        np.testing.assert_array_equal(
            alias_obs["views"][key], canonical_obs["views"][key]
        )


def test_duplicate_camera_alias_rejected(engine, payload):
    payload["views"]["camera_front"] = payload["views"]["face_view"]
    with pytest.raises(ValueError, match="only one"):
        engine._prepare(payload)


def test_numerical_check_accepts_only_masked_nan_placeholders():
    from wall_x.inference.dual_head.selfcheck import compare

    arr = np.zeros((1, 32, 26), np.float32)
    arr[:, :, 20:] = np.nan
    expected = {
        "case0.predict_action": arr,
        "case0.input.dof_mask": np.array([[True] * 20 + [False] * 6]),
    }
    actual = {k: v.copy() for k, v in expected.items()}
    assert compare(expected, actual)["case0.predict_action"] == 0
    actual["case0.predict_action"][0, 0, 0] = np.nan
    with pytest.raises(AssertionError):
        compare(expected, actual)


def test_numerical_check_rejects_real_action_change():
    from wall_x.inference.dual_head.selfcheck import compare

    with pytest.raises(AssertionError):
        compare(
            {"case0.follow1_pos": np.zeros((33, 7))},
            {"case0.follow1_pos": np.ones((33, 7))},
        )


@pytest.mark.parametrize("wire", ["base64", "jpeg", "bgr", "batched_bgr"])
def test_camera_rgb_at_model_boundary(engine, payload, wire):
    red_bgr = np.full((16, 32, 3), [0, 0, 255], dtype=np.uint8)
    jpeg = cv2.imencode(".jpg", red_bgr)[1].tobytes()
    view = {
        "base64": base64.b64encode(jpeg).decode("ascii"),
        "jpeg": jpeg,
        "bgr": red_bgr,
        "batched_bgr": red_bgr[None],
    }[wire]
    payload["views"] = dict.fromkeys(payload["views"], view)
    obs, _, _ = engine._prepare(payload)
    for rgb in obs["views"].values():
        assert rgb.shape == red_bgr.shape
        assert rgb[..., 0].min() >= 254 and rgb[..., 1:].max() == 0
    assert red_bgr[0, 0].tolist() == [0, 0, 255]


def test_reject_legacy_bgr_fixture(tmp_path):
    from wall_x.inference.dual_head.selfcheck import run_selfcheck

    manifest = {
        "model": "test-model",
        "bundle_sha256": "test-hash",
        "reference_backend": "pytorch",
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="RGB fixture v2"):
        run_selfcheck(None, tmp_path, model_id="test-model", bundle_sha256="test-hash")


def test_package_controller_default_and_client_override(engine, payload):
    engine.default_ctrl_id = 0
    assert engine._prepare(payload)[2]["ctrl_id"] == 0
    payload["physical_dynamics"] = {"ctrl_id": 1}
    assert engine._prepare(payload)[2]["ctrl_id"] == 1


def test_report_includes_exact_prompt_and_row_checks():
    from wall_x.inference.dual_head.selfcheck import compare

    values = {"case0.prompt": np.array("desk"), "case0.valid_rows": np.array([31])}
    assert compare(values, values) == {k: 0.0 for k in values}
    with pytest.raises(AssertionError, match="prompt"):
        compare(values, {**values, "case0.prompt": np.array("changed")})


def test_dual_head_fla_profile(monkeypatch, tmp_path):
    import hashlib
    import json
    import os
    from pathlib import Path

    from wall_x.inference.dual_head.engine import configure_runtime

    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "SERVE_PER_TURN_THINK"):
        monkeypatch.setenv(key, "before")
    monkeypatch.delenv("FLA_CONFIG_DIR", raising=False)
    monkeypatch.delenv("FLA_CACHE_MODE", raising=False)
    with monkeypatch.context() as patch:
        patch.setattr(os, "environ", os.environ.copy())
        before = dict(os.environ)
        configure_runtime()
        assert {
            k: v
            for k, v in os.environ.items()
            if k not in ("FLA_CONFIG_DIR", "FLA_CACHE_MODE")
        } == before
        assert os.environ["FLA_CACHE_MODE"] == "strict"
        path = Path(os.environ["FLA_CONFIG_DIR"]) / "l2norm_fwd_kernel.json"
        entries = json.loads(path.read_text())["autotune_entries"]
        key = [128, 1, "torch.bfloat16", "torch.bfloat16", "torch.float32"]
        digest = hashlib.md5(
            json.dumps(key, separators=(",", ":")).encode()
        ).hexdigest()
        assert entries[digest]["autotune_key"] == key
        assert entries[digest]["config"]["num_warps"] == 8
        output = path.with_name("chunk_fwd_kernel_o.json")
        (entry,) = json.loads(output.read_text())["autotune_entries"].values()
        assert entry["autotune_key"][:6] == [32, 32, 128, 128, 64, False]
        assert entry["config"]["kwargs"] == {"BK": 128, "BV": 128}
        assert entry["config"]["num_warps"] == 8
        assert entry["config"]["num_stages"] == 3
        patch.setenv("FLA_CONFIG_DIR", str(tmp_path))
        patch.setenv("FLA_CACHE_MODE", "disabled")
        configure_runtime()
        assert os.environ["FLA_CONFIG_DIR"] == str(tmp_path)
        assert os.environ["FLA_CACHE_MODE"] == "disabled"


def test_server_noise_without_client_seed(monkeypatch):
    import torch

    from wall_x.inference.dual_head._reference.infer.model_wrapper import (
        WallxModelWrapper,
    )

    wrapper = SimpleNamespace(config=SimpleNamespace(action_horizon=32, action_dim=26))
    inputs = {"input_ids": torch.zeros((2, 3), dtype=torch.long)}
    monkeypatch.setenv("SERVE_NOISE_SEED", "17")
    noise = WallxModelWrapper._serve_init_noise(wrapper, inputs)
    assert noise.shape == (2, 32, 26)
    assert torch.isfinite(noise).all()
    assert torch.equal(noise, WallxModelWrapper._serve_init_noise(wrapper, inputs))


@pytest.mark.parametrize("length", [32, 33])
def test_padding_holds_guarded_target(payload, length, monkeypatch):
    monkeypatch.setenv("SERVE_ACTION_SLEW_GUARD", "1")
    monkeypatch.setenv("SERVE_MAX_STEP_POS_M", "0.035")
    rows = np.tile(payload["state"]["follow1_pos"], (length, 1))
    rows[-2:, 0] += 0.25
    out = finalize(
        dict(follow1_pos=rows.tolist(), follow2_pos=rows.copy()),
        payload,
        "ex_normal/gripper-G",
    )
    for key in ("follow1_pos", "follow2_pos", "action_pred"):
        assert out[key][-2][0] == pytest.approx(0.335)
        np.testing.assert_array_equal(out[key][-1], out[key][-2])
