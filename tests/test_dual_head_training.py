"""Regression tests for dual-arm timing, native S/R labels and loss gradients."""

import json

import numpy as np
import pytest
import torch

from wall_x.inference.dual_head._dataset.physical_dynamics.blocks import (
    PhysicalDynamicsBlockConfig,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.collate import (
    collate_physical_dynamics,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.pipeline import (
    sample_payload,
)
from wall_x.model.physical_dynamics.loss import aggregate, field_block_loss
from wall_x.trainer.dual_head.conditions import (
    GripperTable,
    calibrate,
    day,
    load_conditions,
    trajectory_digest,
)
from wall_x.trainer.dual_head.data import align_episode, to_arms
from wall_x.trainer.dual_head.normalization import load_normalizer


def raw_episode():
    states = np.zeros((64, 26), dtype=np.float32)
    actions = states.copy()
    for offset in (0, 10):
        states[:, offset] = np.arange(64) * 0.01
        actions[:, offset] = (np.arange(64) + 1) * 0.01 + 0.1
        states[:, offset + 3 : offset + 9] = [1, 0, 0, 0, 1, 0]
        actions[:, offset + 3 : offset + 9] = [1, 0, 0, 0, 1, 0]
        states[:, offset + 9] = 0.2
        actions[:, offset + 9] = 0.3
    actions[:, 20:] = np.nan
    return states, actions, np.arange(64) / 20


def test_converter_shift_is_undone_once():
    state, action, time = raw_episode()
    follow, master = align_episode(state, action, time)
    np.testing.assert_array_equal(follow, state[1:, :20])
    np.testing.assert_array_equal(master, action[:-1, :20])
    np.testing.assert_allclose(master[:, 0] - follow[:, 0], 0.1, atol=1e-7)
    assert follow[0, 0] == state[1, 0]  # Image must also use stored frame 1.
    assert master[0, 9] == action[0, 9]  # Preserve physical gripper radians.


def test_padding_is_not_silently_used_as_supervision():
    import pytest

    state, action, time = raw_episode()
    action[:, 20:] = 0
    with pytest.raises(ValueError, match="inactive tail"):
        align_episode(state, action, time)


def test_native_task_b_uses_aligned_master_labels():
    follow, master = align_episode(*raw_episode())
    cfg = PhysicalDynamicsBlockConfig(n_b_blocks=1, n_aux_blocks=0, rtc_prob=0)
    payload = sample_payload(
        to_arms(follow, master),
        np.arange(len(follow)),
        8,
        None,
        0,
        cfg,
        grip_repr="s_abs_r_abs",
        r_repr="master",
        master_rows="per_arm",
    )
    # Native row 0 and row +2 both refer to master/follow at the same timestamp.
    np.testing.assert_allclose(payload["R"][cfg.L_max, 0], 0.1, atol=1e-7)
    np.testing.assert_allclose(payload["R"][cfg.L_max + 2, 0], 0.12, atol=1e-7)
    payload.update(S_n=payload["S"], R_n=payload["R"], G_n=payload["G"])
    pd = collate_physical_dynamics([payload], None, cfg, np.random.default_rng(3))
    assert pd["pd_block_task"].eq(1).all()
    supervised = (
        (pd["pd_role"] == 2).unsqueeze(-1) & pd["pd_dim_valid"] & pd["pd_label"]
    )
    assert supervised[..., 0, :20].any()
    assert supervised[..., 1, :20].any()
    assert not pd["pd_dim_valid"][..., 20:].any()


def test_corrupt_release_statistics_fail_before_sampling(tmp_path):
    from wall_x.inference.mot2612 import bundle

    root = tmp_path / "stats"
    root.mkdir()
    (root / "state.json").write_text("{}")
    (tmp_path / "data_config.yml").write_text(
        "dataset: {processors: {action: {params: {cerebellum: {}}}}}"
    )
    (tmp_path / "mot.json").write_bytes(
        bundle.encoded(
            dict(
                format=2,
                model_id="test",
                step=0,
                files={
                    key: "a" * 64
                    for key in (
                        "model.safetensors",
                        "stats/state.json",
                        "data_config.yml",
                    )
                },
            )
        )
    )
    with pytest.raises(ValueError, match="Statistics checksum"):
        load_normalizer(tmp_path)


def test_gripper_offsets_are_dated_and_channel_specific():
    row = dict(
        robot_id="abc",
        start_date="20261001",
        end_date="20261130",
        embodiment="DESKTOP",
        end_effector="gripper-G",
        side="left",
        channel="follow",
        zero=-0.04,
        confidence="medium",
    )
    table = GripperTable(
        {
            "rows": [
                row,
                dict(row, side="right", zero=0.01),
                dict(row, channel="master", zero=0.3),
                dict(row, channel="master", side="right", confidence="low"),
            ],
            "excluded_windows": [
                dict(robot_id="abc", start_date="20261101", end_date="20261110")
            ],
        }
    )
    for date in ["20260930", "20261101", "20261110", "20261201"]:
        assert not table.lookup("abc", day(date))
    assert not table.lookup("bad", day("20261001"))
    hits = table.lookup("abc", day("20261001"))
    assert (
        hits
        == table.lookup("abc", day("20261130"))
        == {"follow_left": -0.04, "master_left": 0.3}
    )
    follow, master = align_episode(*raw_episode())
    follow[0, 9] = -0.09
    master[:, 9] = 0.2
    calibrate(follow, master, hits)
    assert follow[0, 9] == 0
    np.testing.assert_allclose(follow[1:, 9], 0.24)
    np.testing.assert_allclose(follow[:, 19], 0.2)
    np.testing.assert_allclose(master[:, 9], 0)
    np.testing.assert_allclose(master[:, 19], 0.3)
    with pytest.raises(ValueError, match="Ambiguous"):
        GripperTable({"rows": [row, row]}).lookup("abc", day("20261001"))


def test_missing_gripper_calibration_requires_explicit_policy(tmp_path):
    table = tmp_path / "zeros.json"
    table.write_text('{"rows":[]}')
    episodes = tmp_path / "episodes.json"
    row = dict(
        ctrl_id=2,
        robot_id="serial",
        date="20261021",
        end_effector="gripper-G",
        gripper_input="raw_radians",
        trajectory_sha256="d" * 64,
    )
    episodes.write_text(json.dumps({"0": row}))
    cfg = dict(
        gripper_zero_table=table, episode_metadata=[episodes], dataset_roots=["source"]
    )
    with pytest.raises(ValueError, match="Incomplete gripper"):
        load_conditions(cfg)
    cfg["gripper_policy"] = "allow_unmatched"
    data, identity = load_conditions(cfg)
    assert data[0][0]["ctrl_id"] == 2 and data[0][0]["gripper_zeros"] == {}
    for field, value in [
        ("ctrl_id", True),
        ("ctrl_id", 3),
        ("gripper_input", "corrected"),
    ]:
        episodes.write_text(json.dumps({"0": {**row, field: value}}))
        with pytest.raises(ValueError):
            load_conditions(cfg)
    episodes.write_text(json.dumps({"0": dict(row, ctrl_id=1)}))
    assert load_conditions(cfg)[1] != identity


def test_raw_recording_mapping_checks_content_and_controller(tmp_path):
    from wall_x.trainer.dual_head.index_recordings import recording

    follow, master = align_episode(*raw_episode())
    raw = np.zeros((len(follow) + 2, 16), dtype=np.float32)
    columns = []
    for i, (role, x) in enumerate([("follow", follow), ("master", master)]):
        for j, hand in enumerate(("left", "right")):
            offset = i * 8 + j * 4
            raw[1:-1, offset : offset + 4] = x[:, np.array([0, 1, 2, 9]) + j * 10]
            for field, a, b in [("position", 0, 3), ("gripper", 3, 4)]:
                columns.append(
                    dict(
                        raw_key=f"{role}_{hand}_{field}",
                        start=offset + a,
                        end=offset + b,
                    )
                )
    np.save(tmp_path / (tmp_path.name + ".npy"), raw)
    (tmp_path / (tmp_path.name + ".npy.meta.json")).write_text(
        json.dumps({"columns": columns})
    )
    (tmp_path / "diagnostics.json").write_text(
        json.dumps({"key": "left_rl_tele_controller.state", "value": "active"})
    )
    ep, info = recording(
        dict(
            source=tmp_path,
            episode_index=8,
            robot_id="sn",
            date="20261212",
            end_effector="gripper-G",
        )
    )
    assert ep == "8" and info["ctrl_id"] == 2
    assert info["trajectory_sha256"] == trajectory_digest(follow, master)
    assert info["trajectory_sha256"] != trajectory_digest(follow, master[::-1])


def test_both_output_heads_receive_gradient_when_both_fields_labeled():
    # Independent of LIBERO: verify the migrated dual-head loss still trains R.
    shape = (1, 4, 26)
    S = torch.ones(shape, requires_grad=True)
    R = torch.full(shape, 2.0, requires_grad=True)
    target = torch.zeros(1, 4, 2, 26)
    valid = torch.zeros_like(target, dtype=torch.bool)
    valid[..., 10:20] = True
    role = torch.full((1, 4, 2), 2)
    sums, counts, _ = field_block_loss(
        S,
        R,
        target,
        target,
        torch.zeros(1, 4, 2),
        role,
        valid,
        valid,
        torch.zeros(1, 4, dtype=torch.long),
        1,
    )
    loss, _ = aggregate(sums, counts, torch.ones(1, 1))
    loss.backward()
    assert S.grad[..., 10:20].abs().sum() > 0
    assert R.grad[..., 10:20].abs().sum() > 0
    assert S.grad[..., :10].eq(0).all()
    assert R.grad[..., 20:].eq(0).all()


def test_masked_nan_labels_do_not_poison_loss():
    S = torch.ones(1, 2, 26, requires_grad=True)
    R = torch.ones_like(S, requires_grad=True)
    target = torch.full((1, 2, 2, 26), float("nan"))
    target[..., 0, 10:20] = 0
    valid = torch.zeros_like(target, dtype=torch.bool)
    valid[..., 0, 10:20] = True
    role = torch.zeros(1, 2, 2, dtype=torch.long)
    role[..., 0] = 2
    sums, counts, _ = field_block_loss(
        S,
        R,
        target,
        target,
        torch.zeros(1, 2, 2),
        role,
        valid,
        valid,
        torch.zeros(1, 2, dtype=torch.long),
        1,
    )
    loss, _ = aggregate(sums, counts, torch.ones(1, 1))
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(S.grad).all()
    assert R.grad.eq(0).all()


def test_training_methods_are_on_model_mixin():
    from types import SimpleNamespace

    from wall_x.model.qact.qwen3_5.runtime.vla_mixin import ActionGenerationMixin

    stub = SimpleNamespace(config=SimpleNamespace(ar_loss_weight=0.1))
    assert ActionGenerationMixin.should_compute_ar_loss(stub, torch.tensor([1]))
    assert callable(ActionGenerationMixin.compute_loss)


def test_training_frames_keep_serving_geometry():
    from PIL import Image

    from wall_x.inference.dual_head._reference.utils.dataset_v2 import (
        InferenceDataConfig,
        resize_camera,
    )

    config = InferenceDataConfig(
        resolution={"face_view": 448, "left_wrist_view": 320},
        image_factor=32,
        min_pixels=4096,
        max_pixels=16384 * 32**2,
    )
    for view, source, target in [
        ("face_view", (1280, 720), (448, 256)),
        ("face_view", (720, 1280), (256, 448)),
        ("face_view", (448, 448), (448, 448)),
        ("left_wrist_view", (640, 480), (320, 256)),
    ]:
        image = Image.new("RGB", source, (235, 11, 0))
        resized = resize_camera(image, view, config)
        assert resized.size == target
        assert resized.getpixel((0, 0)) == (235, 11, 0)


def test_trajectory_calibration_is_exact_and_follow_only(tmp_path):
    table = tmp_path / "gripper.json"
    metadata = tmp_path / "metadata.json"
    cfg = dict(
        gripper_policy="trajectory_follow",
        gripper_zero_table=table,
        dataset_roots=["source"],
        episode_metadata=[metadata],
    )
    row = dict(
        ctrl_id=1,
        robot_id="serial",
        recorded_at="20261021161240",
        end_effector="gripper-G",
        gripper_input="raw_radians",
        trajectory_sha256="d" * 64,
    )
    other = dict(row, recorded_at="20261021150100", trajectory_sha256="b" * 64)
    metadata.write_text(json.dumps({"0": row, "1": other}))
    hit = dict(
        source=0,
        source_episode=0,
        robot_id="serial",
        recorded_at=row["recorded_at"],
        trajectory_sha256=row["trajectory_sha256"],
        gripper_zeros={"follow_left": -0.05, "follow_right": 0.03},
    )
    keep = dict(
        hit,
        source_episode=1,
        recorded_at=other["recorded_at"],
        trajectory_sha256=other["trajectory_sha256"],
        gripper_zeros={},
    )

    def write(rows):
        table.write_text(
            json.dumps(
                dict(
                    format="trajectory_follow_v1", rows=rows, train_ids_sha256="a" * 64
                )
            )
        )

    write([keep, hit])
    data, identity = load_conditions(cfg)
    assert data[0][1]["gripper_zeros"] == {}
    f = np.full((2, 20), -0.02, np.float32)
    m = f.copy()
    calibrate(f, m, data[0][0]["gripper_zeros"])
    np.testing.assert_allclose(f[:, 9], 0.03)
    assert (f[:, 19] == 0).all() and (m == -0.02).all()
    calibrate(m, m, data[0][1]["gripper_zeros"])
    assert (m == -0.02).all()
    with pytest.raises(ValueError):
        load_conditions(dict(cfg, gripper_policy="allow_unmatched"))
    write([dict(hit, gripper_zeros={}), keep])
    assert load_conditions(cfg)[1] != identity
    for bad in (
        dict(robot_id="other"),
        dict(recorded_at=other["recorded_at"]),
        dict(trajectory_sha256=other["trajectory_sha256"]),
        dict(source=1),
        dict(source_episode=1),
        dict(gripper_zeros={"master_left": 0.03}),
        dict(gripper_zeros={"follow_right": float("nan")}),
        dict(gripper_zeros={"follow_left": 0.019}),
    ):
        write([dict(hit, **bad), keep])
        with pytest.raises(ValueError):
            load_conditions(cfg)
    for rows in ([hit], [hit, keep, keep], [hit, keep, dict(keep, source=1)]):
        write(rows)
        with pytest.raises(ValueError):
            load_conditions(cfg)


@pytest.mark.parametrize("parallel", ["0", "1"])
def test_serving_preserves_training_camera_pixels_and_order(monkeypatch, parallel):
    from types import SimpleNamespace

    from PIL import Image

    from wall_x.inference.dual_head._reference.infer.model_wrapper import (
        WallxModelWrapper,
    )
    from wall_x.inference.dual_head._reference.utils.dataset_v2 import resize_camera
    from wall_x.trainer.dual_head.samples import CAMERA_VIEWS

    monkeypatch.setenv("HARRIX_PARALLEL_PREPROC", parallel)
    views = list(CAMERA_VIEWS.values())
    vision = SimpleNamespace(
        resolution=dict(zip(views, [128, 96, 64], strict=True)),
        image_factor=32,
        min_pixels=1024,
        max_pixels=65536,
    )
    wrapper = SimpleNamespace(
        cam_names=views, config=SimpleNamespace(data_config=vision)
    )
    rng = np.random.default_rng(17)
    frames = {
        key: rng.integers(0, 256, (65, 97, 3), dtype=np.uint8)
        for key in reversed(views)
    }
    expected = [resize_camera(Image.fromarray(frames[k]), k, vision) for k in views]
    frames[views[0]] = Image.fromarray(frames[views[0]])
    actual = WallxModelWrapper.resize_observation_images(wrapper, frames)
    for image, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(np.asarray(image), np.asarray(reference))
