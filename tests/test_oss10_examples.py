"""Exercise the standalone examples against the public server and training contracts."""

import base64
import io
from types import SimpleNamespace

import msgpack
import numpy as np
import pytest
from PIL import Image

from scripts import make_synthetic_lerobot_example as synthetic
from scripts import wall_oss10_client_example as client
from wall_x.inference.mot2612 import form2
from wall_x.inference.mot2612.engine import MoT2612Engine
from wall_x.robot_types import internal_robot_type
from wall_x.trainer.dual_head import prepare as prep
from wall_x.trainer.dual_head.data import CAMERAS
from wall_x.trainer.dual_head.lerobot import (
    normalize_config,
    read_config,
    training_recipe,
)


@pytest.mark.parametrize(
    "robot,name",
    [
        ("teletwin_desktop", client.QUANTA),
        ("teletwin_desktop", client.TELETWIN),
        ("quanta_x1_pro", client.QUANTA),
    ],
)
@pytest.mark.parametrize("history", range(5))
def test_example_roundtrip(robot, name, history):
    engine = MoT2612Engine.__new__(MoT2612Engine)
    engine.robot_type = internal_robot_type(robot)
    meta = dict(engine.metadata, manifest_sha256="d" * 64)
    assert meta["robot_type"] == robot
    assert meta["embodiments"][0] == robot + "/gripper-g"
    client.check_handshake(meta, robot, name)
    with pytest.raises(ValueError, match="valid_rows"):
        client.check_handshake(dict(meta, valid_rows=32), robot, name)
    payload = client.make_request(robot, name, history, "test")
    request = msgpack.unpackb(msgpack.packb(payload, use_bin_type=True), raw=False)
    for image in request["observation"]["images"].values():
        Image.open(io.BytesIO(base64.b64decode(image))).verify()
    adapter = SimpleNamespace(
        state_to_robot_state_action_data=lambda row: SimpleNamespace(
            get_agent_pos=lambda: np.zeros(26)
        )
    )
    obs = form2.to_internal(request, adapter, robot_type=robot)
    assert len(obs["physical_dynamics"].get("hist_follow", [])) == history
    arms = np.zeros((32 if robot == "quanta_x1_pro" else 33, 7))
    result = dict(
        follow1_pos=arms,
        follow2_pos=arms,
        model_valid_rows=31,
        pd_prediction=dict(valid_master_rows=31, history_rows=history),
        velocity_decomposed_odom=np.zeros((32, 3)),
        lift=np.zeros((32, 1)),
        head_pos=np.zeros((32, 2)),
    )
    reply = form2.response(name, result, robot_type=robot)
    parsed = client.parse_reply(reply, robot, name, history)
    assert all(parsed[k].shape == (31, 7) for k in client.ARMS)
    if robot == "quanta_x1_pro":
        assert parsed["body_prediction"].shape == (31, 6)
    reply["actions"]["left_ee"]["position"][-1][0] = 1
    with pytest.raises(ValueError, match="padding"):
        client.parse_reply(reply, robot, name, history)


@pytest.mark.parametrize("robot", ["teletwin_desktop", "quanta_x1_pro"])
def test_example_lerobot_prepare(tmp_path, monkeypatch, robot):
    out = tmp_path / "example"
    hub = tmp_path / "hub"
    (hub / "model").mkdir(parents=True)
    (hub / "model/mot.json").touch()
    path = synthetic.generate(out, robot, hub)
    with pytest.raises(FileExistsError):
        synthetic.generate(out, robot, hub)
    cfg = read_config(path)
    assert cfg["checkpoint_path"] == str(hub / "model")
    assert read_config(path, hub / "model") == cfg
    assert read_config(path, tmp_path)["checkpoint_path"] == str(tmp_path)
    monkeypatch.setattr(prep, "load_normalizer", lambda p, embodiment: {})
    monkeypatch.setattr(prep, "snapshot", lambda n: n)
    data = prep.prepare(cfg)
    assert prep.prepare(cfg, automatic=True).fingerprint == data.fingerprint
    assert len(data.train_ids) == len(data.val_ids) == 1
    assert data.robot_type == internal_robot_type(robot)
    recipe = training_recipe(cfg)
    assert recipe["dataset"]["embodiment"] == robot
    assert normalize_config(recipe) == cfg
    recipe["dataset"]["embodiment"] = data.robot_type
    assert normalize_config(recipe) == cfg
    state, command = data.arrays(0)
    assert state.shape == (synthetic.LENGTH, 26 if robot == "quanta_x1_pro" else 20)
    assert command.shape[0] == synthetic.LENGTH
    for camera in CAMERAS:
        assert np.asarray(data.image(0, 1, camera)).shape == (
            synthetic.SIZE,
            synthetic.SIZE,
            3,
        )


def test_strict_pins_are_optional():
    item = MoT2612Engine.__new__(MoT2612Engine)
    item.package_identity = dict(
        model_id="variant", manifest_sha256="3" * 64, checkpoint_step=19
    )
    meta = item.metadata
    args = (meta, "teletwin_desktop", client.TELETWIN)
    client.check_handshake(*args, strict=True)
    client.check_handshake(*args, strict=True, manifest="3" * 64, expected_step=19)
    with pytest.raises(ValueError, match="checkpoint_step"):
        client.check_handshake(*args, strict=True, expected_step=18)
    with pytest.raises(ValueError, match="manifest"):
        client.check_handshake(*args, strict=True, manifest="1" * 64)
