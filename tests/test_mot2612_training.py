import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from wall_x.inference.mot2612 import bundle
from wall_x.model.physical_dynamics.forward import loss
from wall_x.model.physical_dynamics.loss import channel_entries, field_block_loss
from wall_x.trainer.dual_head.data import to_arms
from wall_x.trainer.dual_head.metrics import LossBreakdown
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
    total, logs, sums, counts = loss(
        ap, torch.randn(1, count, 8), state, pd, vla_config=cfg
    )
    meter = LossBreakdown("cpu")
    meter.add(SimpleNamespace(channel_loss_dict=sums, channel_loss_count_dict=counts))
    metrics = meter.reduce_and_reset()
    for name in ("S", "R"):
        assert metrics[f"loss_{name}"] == pytest.approx(
            logs[f"pd_flow_loss_{name}"].item()
        )
    assert metrics["loss_tip"] == pytest.approx(logs["pd_tip_loss"].item())
    assert metrics["tip_err_mm"] == pytest.approx(logs["pd_tip_err_mm"].item())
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
    from safetensors.torch import save_file

    save_file({"a": torch.zeros(2)}, weights)
    (tmp_path / "config.yml").write_bytes(b"config")
    files = {
        weights.name: "a" * 64,
        "config.yml": hashlib.sha256(b"config").hexdigest(),
    }
    data = dict(format=2, model_id=bundle.MODEL_ID, step=24, files=files)
    base = hashlib.sha256(bundle.encoded(data)).hexdigest()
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
    with pytest.raises(ValueError, match="checksum"):
        bundle.verify_release(tmp_path)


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


def test_loss_breakdown_masks_and_pooled_counts():
    x = torch.zeros(1, 4, 2, 26)
    s = torch.tensor(([1.0] * 3 + [2.0] * 6 + [3.0]) * 2 + [100.0] * 6).repeat(1, 4, 1)
    s[:, 2:] = 99
    r = s * 2
    r[:, 1] = 99
    role = torch.full((1, 4, 2), 2)
    role[:, 1, 1] = 1
    dv = torch.ones_like(x, dtype=torch.bool)
    dv[..., 20:] = False
    label = torch.ones_like(dv)
    label[:, 2] = False
    bid = torch.tensor([[0, 0, 0, -1]])
    sup = (role == 2).unsqueeze(-1) & dv & label & (bid >= 0)[..., None, None]
    sums, counts, sq = field_block_loss(
        s, r, x, x, torch.zeros_like(role), role, dv, label, bid, 1
    )
    task = torch.zeros((1, 1), dtype=torch.long)
    values, nums = channel_entries(sums, counts, task, task + 8, sq=sq, sup=sup)
    meter = LossBreakdown("cpu")
    meter.add(SimpleNamespace(channel_loss_dict=values, channel_loss_count_dict=nums))
    assert meter.reduce_and_reset() == pytest.approx(
        {
            "loss_S": 3.6,
            "loss_R": 14.4,
            "loss_S_position": 1,
            "loss_S_rotation": 4,
            "loss_S_gripper": 9,
            "loss_R_position": 4,
            "loss_R_rotation": 16,
            "loss_R_gripper": 36,
            "loss_position": 2,
            "loss_rotation": 8,
            "loss_gripper": 18,
        }
    )
    assert meter.reduce_and_reset() == {}


def test_loss_breakdown_across_microsteps_and_ranks(monkeypatch):
    def result(total, count):
        key = "physical_dynamics/flow_R"
        return SimpleNamespace(
            channel_loss_dict={key: torch.tensor(float(total), requires_grad=True)},
            channel_loss_count_dict={key: torch.tensor(count)},
        )

    local = LossBreakdown("cpu")
    local.add(result(8, 8))
    local.add(result(64, 32))
    remote = LossBreakdown("cpu")
    remote.add(result(48, 16))
    assert not local.totals.requires_grad
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda t: t.add_(remote.totals)
    )
    assert local.reduce_and_reset() == {"loss_R": 120 / 56}


@pytest.mark.parametrize("mobile", [False, True])
def test_compact_micro_batch(mobile):
    from wall_x.trainer.mot2612.samples import compact_batch

    ds = recording(2, mobile)
    examples = [ds[0, i, 16, 2] for i in range(8, 12)]

    def construct(obs, pre, post):
        assert len(obs) == len(pre) == len(post) == 4
        tokens = torch.ones(4, 37, dtype=torch.long)
        return dict(
            input_ids=tokens,
            attention_mask=tokens,
            moe_token_types=tokens,
            image_grid_thw=None,
            pixel_values=None,
            dataset_names=None,
        )

    wrapper = SimpleNamespace(
        get_text_for_action=lambda _: ("", ""),
        pd=SimpleNamespace(expand_prompt=lambda *a, **kw: ("", "")),
        construct_model_input=construct,
    )
    result = compact_batch(examples, wrapper)
    for key in examples[0]["pd"]:
        assert torch.equal(result[key], torch.cat([s["pd"][key] for s in examples]))
    with pytest.raises(ValueError, match="layout"):
        compact_batch(examples[:3] + [ds[0, 12, 8, 2]], wrapper)


def _fixed_head_comparison(device):
    """Isolate the reduction from mixed-precision transformer rounding."""
    ds = recording(2)
    samples = [ds[0, i, 16, 2]["pd"] for i in range(8, 12)]
    for length, part in zip([8, 10, 14, 16], samples, strict=True):
        part["pd_label"] &= (part["pd_offset"] <= length)[..., None, None]
    pd = {k: torch.cat([d[k] for d in samples]).to(device) for k in samples[0]}
    state = dict(
        x=pd["pd_values"],
        z=pd["pd_values"],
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
    ap = SimpleNamespace(
        pd_compact_sr_tokens=True,
        action_hidden_size=8,
        action_proj_back=torch.nn.Linear(8, 26).to(device),
        pd_out_R=torch.nn.Linear(8, 26).to(device),
    )
    hidden = torch.randn(
        4, pd["pd_tok_valid"].shape[1], 8, device=device, requires_grad=True
    )

    def objective(sl):
        total, logs, *_ = loss(
            ap,
            hidden[sl],
            {k: v[sl] for k, v in state.items()},
            {k: v[sl] for k, v in pd.items()},
            vla_config=cfg,
        )
        return torch.stack([total, logs["pd_tip_loss"]])

    keys = (hidden, ap.action_proj_back.weight, ap.pd_out_R.weight)
    single = torch.stack([objective(slice(i, i + 1)) for i in range(4)]).mean(0)
    batch = objective(slice(None))
    actual = [batch, *torch.autograd.grad(batch[0], keys)]
    expected = [single, *torch.autograd.grad(single[0], keys)]
    errors = {}
    for name, a, b in zip(
        ("loss_and_tip", "hidden_grad", "S_grad", "R_grad"),
        actual,
        expected,
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        errors[name] = (a - b).abs().max().item()
    return errors


def test_weighted_batch_loss_and_gradient():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        _fixed_head_comparison("cpu")


def test_yaml_sampling_and_rtc_batches(tmp_path):
    from wall_x.trainer.dual_head.lerobot import read_config, sampling_options
    from wall_x.trainer.mot2612.loader import LayoutSampler

    path = tmp_path / "train.yml"
    path.write_text(
        "seed: 123\nsampling: {horizons: [8,16], horizon_probs: [0,1], hist_lens: [0,2], hist_probs: [0.6,0.4], rtc_prob: 1.0}"
    )
    cfg = read_config(path)
    ds = CompactDataset(
        recording(0).data, IdentityNorm(), None, cfg["seed"], sampling=cfg["sampling"]
    )
    assert (ds.cfg.H_max, ds.cfg.L_max, ds.seed) == (16, 2, 123)
    assert sampling_options()["hist_probs"] == (0.35, 0.25, 0.4)
    sampler = LayoutSampler(ds, 123, 1, 4, num_replicas=1, rank=0)
    indices = list(sampler)
    batch = [ds[ix]["pd"] for ix in indices[:4]]
    assert len({item["pd_block_tau"].item() for item in batch}) == 4
    for item in batch:
        assert item["pd_block_H"].item() == 16
        assert torch.equal(item["pd_role"], batch[0]["pd_role"])
    sampler.resume(0, 4)
    assert list(sampler) == indices[4:]


@pytest.mark.parametrize(
    "options",
    [
        {"rtc_prob": True},
        {"rtc_max_delay": 8},
        {"rtc_max_delay": True},
        {"row_pin_prob": -0.1},
        {"hist_lens": [5]},
        {"hist_probs": [1]},
        {"horizons": [16, 8]},
        {"horizon_probs": [0.1, 0.2, 0.5]},
        {"horizons": [33]},
        {"rtc_prob": float("nan")},
    ],
)
def test_bad_sampling_config(options):
    from wall_x.trainer.dual_head.lerobot import normalize_config

    with pytest.raises(ValueError, match="sampling"):
        normalize_config({"sampling": options})


def test_sampling_records_actual_full_rows():
    from wall_x.inference.dual_head._dataset.physical_dynamics.blocks import ROLE_KNOWN
    from wall_x.trainer.mot2612.samples import row_pin_delay

    for pin in (0.0, 1.0):
        ds = CompactDataset(
            recording(0).data,
            IdentityNorm(),
            None,
            seed=42,
            sampling=dict(
                rtc_prob=1.0, rtc_max_delay=7, row_pin_prob=pin, horizons=[8]
            ),
        )
        seen = []
        for epoch in range(32):
            pd = ds[(epoch, 0)]["pd"]
            d = int(pd["pd_block_d"].item())
            seen.append(row_pin_delay(pd))
            assert seen[-1] == (d - 1 if pin else 0)
            if pin:
                pinned = (pd["pd_offset"] > 0) & (pd["pd_offset"] < d)
                assert (pd["pd_role"][pinned] == ROLE_KNOWN).all()
        assert max(seen) == (6 if pin else 0)
