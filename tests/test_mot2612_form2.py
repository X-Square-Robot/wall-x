"""Desktop Form 2 and data-clock alignment checks, without model weights."""

import copy
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wall_x.inference.mot2612 import form2, openloop
from wall_x.inference.mot2612.engine import MoT2612Engine


@pytest.fixture
def request_data():
    return dict(
        embodiment="quanta_x1_pro/gripper-g",
        instruction="Pick up the ball.",
        observation=dict(
            images={"front": b"front", "left_wrist": b"left", "right_wrist": b"right"},
            state={
                name: dict(
                    position=[0.3, y, 0.2], rotation_rpy=[0.1, 0.2, 0.3], gripper=0.5
                )
                for name, y in zip(form2.ARMS, (0.1, -0.1))
            },
        ),
    )


def test_handshake_and_invalid_timing():
    meta = dict(
        MoT2612Engine.__new__(MoT2612Engine).metadata,
        checkpoint_step=15,
        manifest_sha256="a" * 64,
    )
    openloop.check_server(meta)
    for key, val in dict(
        checkpoint_step=-1,
        manifest_sha256="bad",
        row_dt_s=0.05,
        anchor_rows=1,
        serialized_horizon=33,
        num_inference_timesteps=0,
        rtc_enabled=True,
        task="A",
        valid_rows=32,
    ).items():
        with pytest.raises(ValueError, match=key):
            openloop.check_server({**meta, key: val})


def test_body_switch_rejects_integer(request_data):
    request_data["return_body"] = {"lift": 0}
    with pytest.raises(ValueError, match="boolean switch"):
        form2.to_internal(request_data, None)


def test_public_frame_and_replay_noise(request_data):
    request_data["_sampling"] = {"seed": "555"}
    request_data["return_body"] = {"head_pose": False, "lift": False, "car_pose": False}
    before = torch.random.get_rng_state()
    obs = form2.to_internal(request_data, None)
    torch.testing.assert_close(before, torch.random.get_rng_state())
    assert obs["views"] == dict(
        face_view=b"front", left_wrist_view=b"left", right_wrist_view=b"right"
    )
    np.testing.assert_allclose(
        obs["state"]["follow2_pos"], [0.3, -0.1, 0.2, 0.1, 0.2, 0.3, 0.5]
    )
    expected = torch.randn((1, 32, 26), generator=torch.Generator().manual_seed(555))
    torch.testing.assert_close(expected, obs["physical_dynamics"]["init_noise"])


def test_explicit_history_and_calibration(request_data, monkeypatch):
    monkeypatch.setenv("SERVE_FOLLOW_GRIPPER_ZERO_CLIENT", "1")

    def convert(row):
        vals = np.zeros(26)
        vals[9], vals[19] = row["follow1_pos"][6], row["follow2_pos"][6]
        return SimpleNamespace(get_agent_pos=lambda: vals)

    robot = SimpleNamespace(state_to_robot_state_action_data=convert)
    frame = request_data["observation"]["state"]
    request_data["history"] = dict(
        follow=[frame, frame],
        command={
            k: {field: [v, v] for field, v in d.items()} for k, d in frame.items()
        },
    )
    request_data["follow_gripper_zero"] = dict(left=0.1, right=-0.1)
    saved = copy.deepcopy(request_data)
    obs = form2.to_internal(request_data, robot)
    assert request_data == saved
    block = obs["physical_dynamics"]
    np.testing.assert_allclose(block["hist_follow"][:, [9, 19]], [[0.4, 0.6]] * 2)
    np.testing.assert_allclose(block["hist_cmd"][:, [9, 19]], 0.5)
    assert (
        obs["state"]["follow1_pos"][6] == 0.5
    )  # Shared preprocessing corrects this once.
    request_data["history"].pop("command")
    assert "hist_cmd" not in form2.to_internal(request_data, robot)["physical_dynamics"]


@pytest.mark.parametrize(
    "bad",
    [
        dict(embodiment="desktop_yam"),
        dict(normalization="uploaded"),
        dict(infer_type="async"),
        dict(rtc=True),
        dict(use_history=True),
        dict(history=dict(command=[{}])),
        dict(return_body=dict(lift=True)),
        dict(history=dict(follow=[], enabled=False)),
        dict(_sampling=dict(seed="-1")),
        dict(observation={}),
        dict(api_schema="internal"),
    ],
)
def test_reject_unsupported_options(request_data, bad):
    with pytest.raises(ValueError):
        form2.to_internal({**request_data, **bad}, None)


def test_anchored_to_public_and_back():
    x = np.tile(np.arange(33, dtype=np.float64)[:, None], (1, 7))
    x[:, 6] = 0.4
    x[3, 6] = 2.0
    result = dict(
        follow1_pos=x,
        follow2_pos=x.copy(),
        pd_prediction=dict(valid_master_rows=31, history_rows=0),
        model_valid_rows=31,
    )
    public = form2.response(form2.TELETWIN_GRIPPER, result)
    assert public["grip_check"]["status"] == "clipped"
    assert public["actions"]["left_ee"]["gripper"][2] == 1.526
    assert public["actions"]["left_ee"]["position"][-1] == [31] * 3
    rows = openloop.commands(public)
    assert rows.shape == (31, 14)
    np.testing.assert_array_equal(rows[:, 0], np.arange(1, 32))
    assert x[3, 6] == 2.0
    for key, val in dict(
        valid_rows=32, output_source="follow", history={"L": 2}, rtc={"enabled": True}
    ).items():
        with pytest.raises(ValueError):
            openloop.commands({**public, key: val})
    public["actions"]["right_ee"]["position"][-1] = [32] * 3
    with pytest.raises(ValueError, match="terminal repeat"):
        openloop.commands(public)


def test_interpolate_at_observation_times_without_extrapolation():
    assert openloop.max_stride(20) == 20
    t = np.arange(1, 32) * 0.0337
    chunk = np.zeros((31, 14))
    chunk[:, 0] = t
    chunk[:, 13] = 2 * t
    chunk[:, 5] = (np.pi + t - 0.04 + np.pi) % (2 * np.pi) - np.pi
    rows = openloop.align(chunk, 20, 20)
    steps = np.arange(1, 21) / 20
    np.testing.assert_allclose(rows[:, 0], steps, atol=1e-6)
    np.testing.assert_allclose(rows[:, 13], 2 * steps, atol=1e-6)
    np.testing.assert_allclose(rows[:, 5], -np.pi + steps - 0.04, atol=1e-6)
    with pytest.raises(ValueError, match="extrapolating"):
        openloop.align(chunk, 20, 21)


@pytest.fixture
def mobile_request(request_data):
    request_data["observation"]["state"].update(
        car_pose=[0.05, 0.0, -0.02], lift=0.42, head_pose=[0.0, -0.58]
    )
    return request_data


def test_mobile_history_and_mask(mobile_request):
    from wall_x.inference.dual_head._reference.infer.robot import EX001RobotPreprocessor

    dims = {}
    for arm in ("left", "right"):
        dims.update(
            {
                f"{arm}_ee_cartesian_pos": 3,
                f"{arm}_ee_rotation_6D": 6,
                f"{arm}_gripper": 1,
            }
        )
    dims.update(velocity_decomposed=3, height=1, head_actions=2)
    robot = EX001RobotPreprocessor(
        SimpleNamespace(
            action_horizon=32,
            train_config={"agent_pos_config": dims, "dof_config": dims},
        )
    )
    state = mobile_request["observation"]["state"]
    arms = {arm: state[arm] for arm in form2.ARMS}
    command = {
        arm: {key: [value] for key, value in row.items()} for arm, row in arms.items()
    }
    command["lift"] = [0.41]
    mobile_request["history"] = dict(follow=[arms], command=command)
    before = copy.deepcopy(mobile_request)
    obs = form2.to_internal(mobile_request, robot, robot_type="ex001")
    assert mobile_request == before
    history = obs["physical_dynamics"]
    np.testing.assert_array_equal(
        history["hist_follow"][0, 20:], [0.05, 0, -0.02, 0.42, 0, -0.58]
    )
    np.testing.assert_array_equal(
        history["hist_cmd"][0, 20:], [0.05, 0, -0.02, 0.41, 0, -0.58]
    )
    views = dict(camera_front=1, camera_left=2, camera_right=3)
    item = robot.get_observation(obs["state"], views)["robot_state_action_data"]
    np.testing.assert_array_equal(
        item.agent_pos[0, 0, 20:],
        [0.05, 0, -0.02, np.float32(0.42), 0, np.float32(-0.58)],
    )
    mask = np.ones((1, 32, 26))
    mask[:, :, 21] = 0
    np.testing.assert_array_equal(item.dof_mask, mask)


@pytest.mark.parametrize(
    "key,bad", [("lift", None), ("head_pose", [0, float("nan")]), ("car_pose", [1, 2])]
)
def test_mobile_requires_complete_state(mobile_request, key, bad):
    state = mobile_request["observation"]["state"]
    if bad is None:
        del state[key]
    else:
        state[key] = bad
    with pytest.raises(ValueError):
        form2.to_internal(mobile_request, None, robot_type="ex001")


def test_ex001_endpoint_isolation(mobile_request):
    engine = MoT2612Engine.__new__(MoT2612Engine)
    engine.robot_type = "ex001"
    engine._lock = threading.RLock()
    engine.robot = None
    assert engine.metadata["supported_schemas"] == ["public_v2"]
    with pytest.raises(ValueError, match="public_v2"):
        engine.infer({"state": {}})
    with pytest.raises(ValueError):
        engine.infer({**mobile_request, "_selfcheck": True})
    with pytest.raises(ValueError):
        engine.infer({**mobile_request, "embodiment": "teletwin_desktop/gripper-g"})
    with pytest.raises(ValueError):
        form2.to_internal(mobile_request, None)
    with pytest.raises(ValueError, match="robot_type"):
        openloop.check_server(engine.metadata)


def test_ex001_first_command_and_body_filter():
    x = np.tile(np.arange(32)[:, None], (1, 7)).astype(float)
    x[:, 6] = 0.7
    result = dict(
        follow1_pos=x,
        follow2_pos=x,
        model_valid_rows=31,
        pd_prediction=dict(valid_master_rows=31, history_rows=2),
        velocity_decomposed_odom=x[:, :3],
        lift=x[:, :1],
        head_pos=x[:, :2],
    )

    def actions(**switches):
        return form2.response(
            form2.EMBODIMENTS[0], result, robot_type="ex001", return_body=switches
        )["actions"]

    out = actions()
    assert out["left_ee"]["position"][0] == [0] * 3
    assert out["lift"] == list(range(31)) + [30]
    assert out["velocity_decomposed_odom"][-1] == [30, 0, 30]
    assert out["head_pose"][-1] == [30, 30]
    assert set(actions(head_pos=False, car_pose=False)) == {*form2.ARMS, "lift"}
    assert x[31, 1] == 31


def test_ex001_wrong_fixture_or_prompt_rejected(tmp_path):
    import json

    from wall_x.inference.dual_head._reference.infer.infer_config import (
        validate_robot_identity,
    )
    from wall_x.inference.mot2612.engine import run_selfcheck

    assert validate_robot_identity("ex001", None, "ex_normal") == "10231"
    with pytest.raises(ValueError, match="Inconsistent"):
        validate_robot_identity("ex001", "14574", "ex_normal")
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(model=form2.MODEL_ID, reference_backend="pytorch"))
    )
    with pytest.raises(ValueError, match="robot type"):
        run_selfcheck(
            SimpleNamespace(
                model_id="2612-mot-2b-api",
                package_identity={"manifest_sha256": "a" * 64},
                robot_type="ex001",
            ),
            tmp_path,
        )


def test_mobile_history_requires_time_axis(mobile_request):
    state = mobile_request["observation"]["state"]
    rows = {arm: {k: [v] for k, v in state[arm].items()} for arm in form2.ARMS}
    mobile_request["history"] = dict(follow={**rows, "lift": 0.42})
    with pytest.raises(ValueError, match="sequence"):
        form2.to_internal(mobile_request, None, robot_type="ex001")


def test_ex001_openloop():
    engine = MoT2612Engine.__new__(MoT2612Engine)
    engine.robot_type = "ex001"
    openloop.check_server(engine.metadata, robot_type="ex001")
    data = SimpleNamespace(
        robot_type="ex001",
        episodes=[dict(instruction="move")],
        image=lambda *args: np.zeros(1),
    )
    row = np.arange(20, dtype=float) / 100
    request = openloop.request(data, 0, 2, row, 3, lambda _: b"frame")
    obs = form2.to_internal(request, None, robot_type="ex001")
    np.testing.assert_array_equal(obs["state"]["velocity_decomposed_odom"], row[14:17])
    np.testing.assert_array_equal(obs["state"]["head_pos"], row[18:])
    assert obs["state"]["lift"][0] == row[17]
    ticks = np.arange(1, 33)[:, None] * form2.ROW_DT
    arm = np.zeros((32, 7))
    result = dict(
        follow1_pos=arm,
        follow2_pos=arm,
        model_valid_rows=31,
        pd_prediction=dict(valid_master_rows=31, history_rows=0),
        velocity_decomposed_odom=ticks * [1, 2, 3],
        lift=ticks * 4,
        head_pos=ticks * [5, 6],
    )
    public = form2.response(form2.EMBODIMENTS[0], result, robot_type="ex001")
    native = openloop.commands(public, "ex001")
    assert native.shape == (31, 20)
    expected = np.arange(1, 21)[:, None] / 20 * [1, 0, 3, 4, 5, 6]
    np.testing.assert_allclose(openloop.align(native, 20, 20)[:, 14:], expected)
    public["actions"]["lift"][-1] = 0
    with pytest.raises(ValueError, match="terminal repeat"):
        openloop.commands(public, "ex001")
    del public["actions"]["head_pose"]
    with pytest.raises(ValueError, match="head_pose"):
        public["actions"]["lift"][-1] = public["actions"]["lift"][-2]
        openloop.commands(public, "ex001")


def test_body_report_keeps_arm_metric_and_excludes_lateral_velocity(
    tmp_path, monkeypatch
):
    from scripts import draw_openloop_plot as evaluator
    from wall_x.trainer.dual_head.data import EX001_BODY_MASK

    captured = {}

    def plot(pred, gt, path, **kwargs):
        captured.update(pred=pred, gt=gt, path=path, **kwargs)

    monkeypatch.setattr(evaluator, "plot_openloop", plot)
    summary = dict(episode_index=7, mean_l1=0.25)
    body = dict(
        body_valid=np.array(EX001_BODY_MASK),
        body_gt=np.zeros((3, 6)),
        body_pred=np.tile([1.0, 999.0, -2.0, 3.0, -4.0, 5.0], (3, 1)),
    )
    evaluator.save_body_report(tmp_path, summary, body)
    assert summary["mean_l1"] == 0.25
    assert summary["body_mean_l1"] == 3.0
    assert list(summary["body_l1"].values()) == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert captured["pred"].shape == captured["gt"].shape == (3, 5)
    assert captured["path"] == tmp_path / "ep7_body"
    assert captured["labels"] == list(summary["body_l1"])


@pytest.mark.parametrize("name", form2.EMBODIMENTS)
def test_desktop_openloop_selects_and_checks_embodiment(name):
    meta = MoT2612Engine.__new__(MoT2612Engine).metadata
    openloop.check_server(meta, embodiment=name)
    data = SimpleNamespace(
        robot_type="desktop",
        episodes=[dict(instruction="test")],
        image=lambda *a: np.zeros(1),
    )
    payload = openloop.request(data, 0, 0, np.zeros(14), 1, lambda _: b"frame", name)
    assert payload["embodiment"] == name
    result = dict(
        follow1_pos=np.zeros((33, 7)),
        follow2_pos=np.zeros((33, 7)),
        model_valid_rows=31,
        pd_prediction=dict(valid_master_rows=31, history_rows=0),
    )
    reply = form2.response(name, result)
    assert openloop.commands(reply, embodiment=name).shape == (31, 14)
    with pytest.raises(ValueError, match="metadata"):
        openloop.commands(
            reply, embodiment=next(x for x in form2.EMBODIMENTS if x != name)
        )
    with pytest.raises(ValueError, match="embodiment"):
        openloop.check_server({**meta, "embodiments": []}, embodiment=name)
    with pytest.raises(ValueError, match="embodiment"):
        openloop.select_embodiment("ex001", "teletwin_desktop/gripper-g")


@pytest.mark.parametrize(
    "public,legacy", [("teletwin_desktop", "desktop"), ("quanta_x1_pro", "ex001")]
)
def test_public_robot_defaults_and_legacy_fixtures(tmp_path, public, legacy):
    import json

    from wall_x.inference.mot2612.bundle import MODEL_ID
    from wall_x.inference.mot2612.engine import run_selfcheck

    for name in (legacy, public):
        assert openloop.select_embodiment(name) == public + "/gripper-g"
        assert form2.metadata(name)["robot_type"] == public
        manifest = dict(model=MODEL_ID, reference_backend="pytorch", robot_type=name)
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        # Both spellings must reach the next validation gate without weakening it.
        with pytest.raises(ValueError, match="different checkpoint"):
            run_selfcheck(
                SimpleNamespace(
                    model_id="2612-mot-2b-api",
                    package_identity={"manifest_sha256": "a" * 64},
                    robot_type=public,
                ),
                tmp_path,
            )
