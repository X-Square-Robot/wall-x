import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from wall_x.inference.mot2612 import bundle
from wall_x.model.physical_dynamics.forward import loss
from wall_x.trainer.dual_head.data import to_arms
from wall_x.trainer.mot2612.samples import CompactDataset


class IdentityNorm:
    r_master = True

    def identity(self, x, offsets=None):
        return x

    normalize_G = normalize_S = normalize_R = unnormalize_S = unnormalize_R = identity


def recording(history, mobile=False):
    t = np.arange(50)
    rows = Rotation.from_euler("z", t * 0.05).as_matrix()[:, :2].reshape(-1, 6)
    arm = np.column_stack((t, t * 0, t * 0, rows, t * 0.01))
    follow = np.tile(arm, (1, 2))
    master = follow.copy()
    master[:, [0, 10]] += 0.5
    if mobile:
        follow = np.column_stack(
            (follow, t[:, None] * np.array([0.001, 0.0, -0.002, 0.005, 0.003, -0.004]))
        )
    data = SimpleNamespace(
        robot_type="ex001" if mobile else "desktop",
        arrays=lambda _: (follow, master),
        episodes=[
            dict(
                length=len(t), ctrl_id=1, instruction="pick", source=0, source_episode=1
            )
        ],
        train_ids=[0],
        image=lambda *args: None,
        arms=lambda _: to_arms(follow, master),
        fps=20.0,
    )
    ds = CompactDataset(data, IdentityNorm(), None, seed=0)
    ds.cfg.horizons = (32,)
    ds.cfg.hist_lens = (history,)
    ds.cfg.hist_probs = (1.0,)
    return ds


def test_desktop_action_clock():
    ds = recording(4)
    arms, indices, anchor = ds.window(0, 10)
    expected = 10 + np.arange(-4, 33) * 0.0337 * 20
    assert anchor == 4 and len(indices) == 37
    left = arms["left"]
    np.testing.assert_allclose(left["pM"][:, 0], expected + 0.5)
    np.testing.assert_allclose(left["gS"], expected * 0.01)
    np.testing.assert_allclose(
        left["RS"], Rotation.from_euler("z", expected * 0.05).as_matrix(), atol=1e-7
    )
    assert ds.window(0, 0)[2] == 0
    assert len(ds.window(0, 41)[1]) == 4 + 1 + 11


@pytest.mark.parametrize("history", [0, 2, 4])
@pytest.mark.parametrize("mobile", [False, True])
def test_compact_supervision(history, mobile):
    sample = recording(history, mobile)[10]
    pd = sample["pd"]
    count = 65 + 2 * history
    assert pd["pd_tok_valid"].sum() == count
    assert pd["pd_role"].ne(0).sum() == count
    active = torch.tensor([mobile, False, mobile, mobile, mobile, mobile])
    assert not pd["pd_dim_valid"][..., 1, 20:].any()
    if mobile:
        slope = np.array([0.001, 0.0, -0.002, 0.005, 0.003, -0.004])
        np.testing.assert_allclose(sample["body"], 10 * slope)
        used = pd["pd_role"][0, :, 0].ne(0)
        ticks = pd["pd_offset"][0, used].numpy()
        np.testing.assert_allclose(
            pd["pd_values"][0, used, 0, 20:],
            (10 + ticks[:, None] * 0.0337 * 20) * slope,
            atol=1e-7,
        )
    else:
        assert not pd["pd_dim_valid"][..., 20:].any()
    for field, start in enumerate([1, 0]):
        supervised = (pd["pd_role"][..., field] == 2) & pd["pd_label"][
            ..., field, :20
        ].all(-1)
        assert pd["pd_offset"][supervised].tolist() == list(range(start, start + 32))
    ap = SimpleNamespace(
        pd_compact_sr_tokens=True,
        action_hidden_size=8,
        action_proj_back=torch.nn.Linear(8, 26),
        pd_out_R=torch.nn.Linear(8, 26),
    )
    x = pd["pd_values"]
    state = dict(
        x=x,
        z=x,
        tau=torch.zeros_like(pd["pd_role"], dtype=torch.float32),
        role=pd["pd_role"],
        dv=pd["pd_dim_valid"],
    )
    cfg = {
        "physical_dynamics": dict(
            enabled=True,
            compact_sr_tokens=True,
            drop_g_and_ctrl=True,
            masked_token_compaction=False,
            tip_loss_weight=0.2,
        )
    }
    total, logs, _, _ = loss(ap, torch.randn(1, count, 8), state, pd, vla_config=cfg)
    assert logs["pd_tip_loss"] > 0
    torch.testing.assert_close(
        total, logs["pd_flow_loss_x"] + 0.2 * logs["pd_tip_loss"]
    )
    total.backward()
    for head in (ap.action_proj_back, ap.pd_out_R):
        assert head.weight.grad.norm() > 0
    assert not ap.pd_out_R.weight.grad[20:].any()
    torch.testing.assert_close(
        ap.action_proj_back.weight.grad[20:].ne(0).any(1), active
    )


def test_export_keeps_assets_pinned(tmp_path, monkeypatch):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"trained")
    (tmp_path / "config.yml").write_bytes(b"config")
    files = {
        weights.name: bundle.BASE_WEIGHTS_SHA256,
        "config.yml": hashlib.sha256(b"config").hexdigest(),
    }
    data = dict(format=1, model_id=bundle.MODEL_ID, step=bundle.STEP, files=files)
    base = hashlib.sha256(bundle.encoded(data)).hexdigest()
    monkeypatch.setattr(bundle, "MANIFEST_SHA256", base)
    data["finetune_step"] = 1
    files[weights.name] = hashlib.sha256(weights.read_bytes()).hexdigest()
    path = tmp_path / "mot.json"
    path.write_bytes(bundle.encoded(data))
    bundle.verify_release(tmp_path)
    assert bundle.identity(tmp_path)["manifest_sha256"] != base
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        bundle.verify_release(tmp_path)
    files["config.yml"] = "a" * 64
    path.write_bytes(bundle.encoded(data))
    with pytest.raises(ValueError, match="Unrecognized"):
        bundle.read_manifest(tmp_path)


@pytest.mark.parametrize("rotation,width", [("row6d", 20), ("rpy", 14)])
def test_full_body_alignment(rotation, width):
    from wall_x.trainer.dual_head.lerobot import Layout, normalize_config

    cameras = dict(front="f", left_wrist="l", right_wrist="r")
    config = dict(
        root="data",
        embodiment="ex001",
        cameras=cameras,
        alignment=dict(action_offset=1),
        state=dict(rotation=rotation),
        action=dict(rotation=rotation, columns=list(range(width))),
    )
    assert normalize_config(dict(dataset=config))["prompt_robot_id"] == "10231"
    with pytest.raises(ValueError, match="10231"):
        normalize_config(dict(dataset=config, prompt_robot_id="14574"))
    features = {v: dict(dtype="video") for v in cameras.values()}
    features.update(
        {
            "observation.state": dict(shape=[width + 6]),
            "action": dict(shape=[width + 6]),
        }
    )
    info = dict(features=features, fps=20)
    layout = Layout(info, config)
    t = np.arange(12)
    follow = np.zeros((12, width + 6), np.float32)
    if width == 20:
        follow[:, [3, 7, 13, 17]] = 1
    follow[:, width:] = t[:, None] * np.array([0.002, 0, -0.003, 0.01, 0.04, -0.02])
    master = follow.copy()
    master[:, width:] = np.nan
    master[:, 0] = t + 100
    state, action = layout.align(follow, master, t / 20)
    np.testing.assert_array_equal(state[:, 20:], follow[1:, width:])
    np.testing.assert_array_equal(action[:, 0], 100 + t[:-1])
    assert action.shape == (11, 20)
    with pytest.raises(ValueError, match="mapped columns"):
        Layout(info, dict(config, embodiment="desktop"))
    follow[3, -1] = np.pi
    with pytest.raises(ValueError, match="body state"):
        layout.align(follow, master, t / 20)


def test_ex001_prompt_uses_measured_body():
    from wall_x.trainer.mot2612.samples import compact_batch

    sample = recording(2, True)[10]
    sample["payload"]["G"][20:26] = -99
    count = sample["pd"]["pd_tok_valid"].shape[1]

    def construct(observations, *args):
        robot = observations[0]["robot_state_action_data"]
        np.testing.assert_array_equal(robot.agent_pos[0, 20:], sample["body"])
        assert robot.agent_pos_mask.all()
        np.testing.assert_array_equal(robot.dof_mask[20:], [1, 0, 1, 1, 1, 1])
        tokens = torch.ones(1, count, dtype=torch.long)
        return dict(
            input_ids=tokens,
            moe_token_types=tokens,
            attention_mask=tokens,
            image_grid_thw=None,
            pixel_values=None,
            dataset_names=None,
        )

    wrapper = SimpleNamespace(
        get_text_for_action=lambda _: ("", ""),
        pd=SimpleNamespace(expand_prompt=lambda *args, **kwargs: ("", "")),
        construct_model_input=construct,
    )
    compact_batch(sample, wrapper)
