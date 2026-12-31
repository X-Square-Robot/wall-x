"""Synchronous client interoperability without hardware or weights."""

import asyncio
import base64
import threading

import msgpack
import numpy as np
import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from scripts import wall_oss10_client_example as client
from wall_x._vendor.harrix.serving.websocket_policy_server import WebsocketPolicyServer
from wall_x.inference.dual_head.engine import DualHeadEngine
from wall_x.inference.oss10 import form2, openloop, protocol
from wall_x.inference.oss10.engine import OSS10Engine
from wall_x.robot_types import QUANTA, TELETWIN


def payload(robot=TELETWIN):
    data = client.make_request(robot, robot + "/gripper-g", 0, "test")
    data.pop("normalization")
    data.update(
        embodiment=robot,
        policy_mode="pi05",
        kick_state={},
        flow_state=[],
        induction_recovery=None,
        executed_trajectory=[1],
        use_rtc=False,
        inference_delay=0,
        num_flow_steps=10,
        request_id="replay-1",
        telemetry_version="future",
    )
    obs = data["observation"]
    obs["extra_state"] = {"car_pose": [99, 98, 97]}
    images = obs["images"]
    images["front"] = "data:image/jpeg;base64," + images["front"]
    images["left_wrist"] = base64.b64decode(images["left_wrist"])
    return data


def result(mobile):
    arm = np.zeros((32 if mobile else 33, 7))
    arm[:, 0] = np.arange(len(arm))
    return dict(
        follow1_pos=arm,
        follow2_pos=arm,
        model_valid_rows=31,
        pd_prediction=dict(valid_master_rows=31, history_rows=0),
        velocity_decomposed_odom=np.zeros((32, 3)),
        lift=np.zeros((32, 1)),
        head_pos=np.zeros((32, 2)),
    )


@pytest.fixture
def engine(monkeypatch):
    e = OSS10Engine.__new__(OSS10Engine)
    e._lock = threading.RLock()
    e.robot = None

    def infer(self, obs):
        assert all(x.shape == (480, 640, 3) for x in obs["views"].values())
        assert "hist_follow" not in obs["physical_dynamics"]
        assert "velocity_decomposed_odom" not in obs["state"]
        if obs["instruction"] == "fail":
            raise RuntimeError("private detail")
        return result(False)

    monkeypatch.setattr(DualHeadEngine, "infer", infer)
    return e


@pytest.mark.parametrize("profile,n", [("standard", 32), ("x2robot_sync", 31)])
def test_framing_and_consumers(engine, profile, n):
    engine.response_profile = profile
    data = payload()
    data["embodiment"] = client.TELETWIN
    reply = engine.infer(data)
    meta = engine.metadata
    assert meta["serialized_horizon"] == n and meta["terminal_repeat_rows"] == n - 31
    assert meta["valid_rows"] == 31 and meta["action_horizon"] == 32
    assert meta["response_profile"] == profile
    openloop.check_server(meta)
    client.check_handshake(meta, TELETWIN, client.TELETWIN)
    with pytest.raises(ValueError):
        client.check_handshake(
            dict(meta, manifest_sha256="bad"), TELETWIN, client.TELETWIN, strict=True
        )
    a = client.parse_reply(reply, TELETWIN, client.TELETWIN, 0, metadata=meta)
    b = openloop.commands(reply, metadata=meta)
    np.testing.assert_array_equal(b[:, :7], a["left_ee"])
    np.testing.assert_array_equal(b[:, 0], np.arange(1, 32))


def test_all_channels_truncate_only_repeated_padding():
    p = payload(QUANTA)
    obs = form2.to_internal(p, None, robot_type=QUANTA)
    np.testing.assert_array_equal(obs["state"]["velocity_decomposed_odom"], [0, 0, 0])
    standard = form2.response(client.QUANTA, result(True), robot_type=QUANTA)
    sync = form2.profiled_reply(standard, "x2robot_sync")
    for key in ("velocity_decomposed_odom", "lift", "head_pose"):
        assert len(sync["actions"][key]) == 31
    for key in form2.ARMS:
        for name, values in standard["actions"][key].items():
            assert sync["actions"][key][name] == values[:31]
    standard["actions"]["lift"][-1] = 1
    with pytest.raises(RuntimeError):
        form2.profiled_reply(standard, "x2robot_sync")


@pytest.mark.parametrize(
    "bad,code",
    [
        ({"use_rtc": True}, "unsupported_capability"),
        ({"inference_delay": 1}, "unsupported_capability"),
        ({"num_flow_steps": 9}, "unsupported_capability"),
        ({"action_horizon": 31}, "unsupported_capability"),
        ({"policy_mode": "actor_critic"}, "unsupported_capability"),
        ({"control_mode": "guess"}, "unsupported_capability"),
        ({"use_history": True}, "invalid_history"),
        ({"instruction": " "}, "invalid_request"),
        ({"normalization": "custom"}, "normalization_conflict"),
        ({"embodiment": "quanta_x1_pro/gripper-h"}, "unsupported_embodiment"),
        ({"embodiment": "yam"}, "unsupported_embodiment"),
        ({"embodiment": "agilex"}, "unsupported_embodiment"),
        ({"embodiment": "franka"}, "unsupported_embodiment"),
    ],
)
def test_unsupported(engine, bad, code):
    with pytest.raises(protocol.RequestError) as exc:
        engine.infer({**payload(), **bad})
    assert exc.value.code == code


@pytest.mark.parametrize("grip", [float("nan"), float("inf"), 1.527, -0.1])
def test_invalid_state(engine, grip):
    p = payload()
    p["observation"]["state"]["left_ee"]["gripper"] = grip
    with pytest.raises(protocol.RequestError) as exc:
        engine.infer(p)
    assert exc.value.code == "invalid_state"


def test_public_errors_and_same_connection(engine):
    async def exercise():
        server = WebsocketPolicyServer(engine, metadata=engine.metadata)
        async with serve(server._handler, "127.0.0.1", 0) as listener:
            async with connect(
                f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}"
            ) as ws:
                assert msgpack.unpackb(await ws.recv())["serialized_horizon"] == 31

                async def send(p):
                    await ws.send(msgpack.packb(p, use_bin_type=True))
                    return msgpack.unpackb(await ws.recv())

                p = payload()
                p["observation"]["images"]["front"] = "data:image/png;base64,private"
                error = await send(p)
                assert error["error"]["code"] == "invalid_image"
                assert error["error"]["retryable"] is False
                assert error["request_id"] == "replay-1"
                assert "private" not in str(error)
                assert (
                    len((await send(payload()))["actions"]["left_ee"]["gripper"]) == 31
                )
                error = await send(dict(payload(), instruction="fail"))
                assert error["error"]["code"] == "internal_error"
                assert "private" not in str(error)

    asyncio.run(asyncio.wait_for(exercise(), timeout=15))


@pytest.fixture
def quanta(monkeypatch):
    from types import SimpleNamespace

    from wall_x.inference.dual_head._reference.infer import infer_config, model_wrapper
    from wall_x.inference.oss10 import engine as module

    monkeypatch.setattr(module, "is_oss10_checkpoint", lambda path: True)
    monkeypatch.setattr(
        module,
        "identity",
        lambda path: {
            "model_id": "custom",
            "checkpoint_step": 15,
            "manifest_sha256": "a" * 64,
        },
    )
    monkeypatch.setattr(
        "wall_x.inference.dual_head.engine.inference_options",
        lambda path: dict(
            action_horizon=32, norm_key="ex_normal", end_effector_type="gripper-G"
        ),
    )
    monkeypatch.setattr(module, "model_directory", lambda path: path)

    class Config:
        def __init__(self, robot_type, robot_id, **kw):
            self.robot_id = infer_config.validate_robot_identity(
                robot_type, robot_id, "ex_normal"
            )

    monkeypatch.setattr(infer_config, "InferConfig", Config)
    monkeypatch.setattr(
        "wall_x.inference.dual_head._reference.infer.robot.DesktopRobotPreprocessor",
        lambda c: c,
    )
    monkeypatch.setattr(
        "wall_x.inference.dual_head._reference.infer.robot.EX001RobotPreprocessor",
        lambda c: c,
    )
    monkeypatch.setattr(
        model_wrapper,
        "WallxModelWrapper",
        lambda cfg, shared_model=None: SimpleNamespace(model=shared_model or object()),
    )
    monkeypatch.setattr(
        module,
        "supported_profiles",
        lambda wrapper, mobile: (
            (form2.QUANTA_GRIPPER,) if mobile else form2.EMBODIMENTS
        ),
    )
    calls = []

    def predict(self, obs):
        body = "head_pos" in obs["state"]
        assert body == (self.robot_type == "ex001")
        calls.append(self.config.robot_id)
        return result(body)

    monkeypatch.setattr(DualHeadEngine, "infer", predict)
    return lambda mode: (
        OSS10Engine("sample", robot_type=QUANTA, control_mode=mode),
        calls,
    )


def test_dual_arm_only_robot():
    with pytest.raises(ValueError, match="full_body"):
        OSS10Engine("sample", control_mode="full_body")
    for mode in ("auto", "arms_only"):
        assert not form2.needs_body(payload(), TELETWIN, mode)
        with pytest.raises(protocol.RequestError):
            form2.needs_body(payload(QUANTA), TELETWIN, mode)


@pytest.mark.parametrize("mode", ["auto", "arms_only", "full_body"])
def test_control_routes(quanta, mode):
    engine, calls = quanta(mode)
    assert engine.metadata["control_mode"] == mode
    arms = payload()
    arms["embodiment"] = QUANTA
    mobile = payload(QUANTA)
    for key in form2.BODY:
        partial = payload(QUANTA)
        del partial["observation"]["state"][key]
        with pytest.raises(protocol.RequestError) as exc:
            engine.infer(partial)
        assert exc.value.code == "invalid_state"
    assert not calls
    if mode == "full_body":
        with pytest.raises(protocol.RequestError, match="requires"):
            engine.infer(arms)
    else:
        assert engine._lock is engine._arms._lock
        assert engine.wrapper is not engine._arms.wrapper
        assert engine.wrapper.model is engine._arms.wrapper.model
        assert engine.robot is not engine._arms.robot
        assert set(engine.infer(arms)["actions"]) == set(form2.ARMS)
        assert calls[-1] == "14574"
    actions = engine.infer(mobile)["actions"]
    assert calls[-1] == "10231"
    assert ("lift" in actions) == (mode != "arms_only")
    assert len(actions) == (2 if mode == "arms_only" else 5)
    mobile["return_body"] = dict(car_pose=False, head_pose=False, lift=True)
    filtered = engine.infer(mobile)["actions"]
    assert set(filtered) == set(form2.ARMS) | (
        {"lift"} if mode != "arms_only" else set()
    )
    assert calls[-1] == "10231"


def test_alternating_contexts(quanta):
    engine, calls = quanta("auto")
    arms = payload()
    arms.update(embodiment=QUANTA, _sampling={"seed": 37})
    body = payload(QUANTA)
    body["_sampling"] = {"seed": 37}
    actions = [engine.infer(p)["actions"] for p in (arms, body, arms, body)]
    assert calls == ["14574", "10231"] * 2
    assert actions[:2] == actions[2:]


def test_local_environment_and_metadata(quanta, monkeypatch):
    import os

    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "SERVE_PER_TURN_THINK"):
        monkeypatch.delenv(key, raising=False)

    def protected():
        return {
            k: v
            for k, v in os.environ.items()
            if k.startswith("SERVE_") or k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
        }

    before = protected()
    engine, _ = quanta("auto")
    assert protected() == before
    assert engine.metadata["model_id"] == "custom"
    assert engine.metadata["checkpoint_step"] == 15
    req = dict(payload(), num_flow_steps=6, action_horizon=16)
    protocol.normalize(req, nfe=6, horizon=16)
    with pytest.raises(protocol.RequestError):
        protocol.normalize(req, nfe=5, horizon=16)


def test_finetuned_rtc_metadata(quanta):
    engine, _ = quanta("auto")
    engine.package_identity.update(finetune_step=42, trained_max_inference_delay=3)
    engine.trained_delay = 3
    assert engine.metadata["trained_max_inference_delay"] == 3
    assert engine.metadata["finetune_step"] == 42


def test_server_context_errors_are_not_request_errors(engine, monkeypatch):
    def fail(*args):
        raise ValueError("server error")

    monkeypatch.setattr(engine, "_context", fail)
    with pytest.raises(ValueError, match="server error") as error:
        engine.infer(payload())
    assert not isinstance(error.value, protocol.RequestError)
