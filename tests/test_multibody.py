"""Public profile discovery must reflect the checkpoint, including legacy bundles."""

from types import SimpleNamespace

import numpy as np
import pytest

from wall_x.embodiments import get_embodiment
from wall_x.inference.dual_head.wire import yam_pose
from wall_x.inference.oss10 import form2
from wall_x.inference.oss10.engine import supported_profiles
from wall_x.inference.oss10.protocol import RequestError


def test_scope_intersection():
    state = {}
    keys = {}
    for name in form2.PUBLIC_PROFILES:
        family, tool = get_embodiment(name).scope
        keys[f"{family}/{tool}"] = True
        state.setdefault(family, {})[tool] = True
    n = SimpleNamespace(min=keys, delta=keys)
    hook = SimpleNamespace(
        _stats=state, _m_stats=dict(state), normalizer_for=lambda *args: object()
    )
    wrapper = SimpleNamespace(
        pd=SimpleNamespace(hook=hook), normalizer_action=n, normalizer_propri=n
    )
    assert len(keys) == 6
    assert supported_profiles(wrapper, False) == form2.PUBLIC_PROFILES
    assert set(supported_profiles(wrapper, True)) == {
        "quanta_x1_pro/gripper-g",
        "quanta_x1_pro/gripper-h",
    }
    del hook._m_stats["desktop_agilex"]
    del state["desktop_yam"]
    del keys["ex_normal/gripper-H"]
    del keys["x2_normal/gripper-G"]
    del keys["x2_normal/gripper-H"]
    assert supported_profiles(wrapper, False) == form2.EMBODIMENTS
    with pytest.raises(RequestError) as exc:
        form2.to_internal(
            dict(
                embodiment="teletwin_desktop/gripper-h",
                instruction="test",
                observation={},
            ),
            None,
        )
    assert exc.value.code == "unsupported_embodiment"


def test_yam_frames():
    pose = np.array([0.15, 0.2, 0.31, 0.0, 0.0, 0.0, 0.5])
    np.testing.assert_allclose(yam_pose(pose), [0.15, 0.2, 0.1655, 0, 0, 0, 0.5])
    batch = np.stack((pose, pose + [0, 0, 0, 0.4, 0.6, -0.3, 0]))
    np.testing.assert_allclose(
        yam_pose(yam_pose(batch), to_dataset=False), batch, atol=1e-15, rtol=0
    )
    assert form2.requested_profile("desktop_yam").yam_grasp_frame
    assert not form2.requested_profile("desktop_agilex").yam_grasp_frame


@pytest.mark.parametrize("name", form2.PUBLIC_PROFILES)
def test_bounds(name):
    p = form2.requested_profile(name)
    upper = p.gripper_range[1]
    if name.endswith("-h"):
        assert upper == 5.5 and p.nominal_gripper_range == (0.0, 4.6)
    frame = {
        k: dict(position=[0.0, 0.0, 0.0], rotation_rpy=[0.0, 0.0, 0.0], gripper=upper)
        for k in form2.ARMS
    }
    assert form2._state(frame, profile=p)["follow1_pos"][6] == upper
    frame["left_ee"]["gripper"] = upper + 0.001
    with pytest.raises(ValueError, match="Gripper"):
        form2._state(frame, profile=p)


def test_control_table_checksum(tmp_path):
    import hashlib

    from wall_x.inference.dual_head._dataset.physical_dynamics.ctrl_params import (
        check_table_sha256,
    )

    table = tmp_path / "table.json"
    table.write_bytes(b"{}")
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    assert check_table_sha256(table, digest[:12].upper(), "ctrl") == digest
    with pytest.raises(ValueError, match="12 to 64"):
        check_table_sha256(table, digest[:11], "ctrl")
    table.write_bytes(b"[]")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        check_table_sha256(table, digest, "ctrl")


@pytest.mark.parametrize("name", form2.PUBLIC_PROFILES)
def test_gripper_zero_tolerance(name):
    p = form2.requested_profile(name)
    lo, hi = p.gripper_range
    tol = p.gripper_zero_tolerance
    assert tol > 0
    frame = {
        k: dict(
            position=[0.0, 0.0, 0.0], rotation_rpy=[0.0, 0.0, 0.0], gripper=lo - tol
        )
        for k in form2.ARMS
    }
    state = form2._state(frame, profile=p)
    assert state["follow1_pos"][6] == lo
    assert state["follow2_pos"][6] == lo
    raw_state = form2._state(frame, profile=p, clamp_zero=False)
    assert raw_state["follow1_pos"][6] == pytest.approx(lo - tol)
    frame["left_ee"]["gripper"] = lo - tol - 0.001
    with pytest.raises(ValueError, match=r"Gripper left_ee"):
        form2._state(frame, profile=p)


def test_real_robot_negative_gripper_zero_offset_clamped():
    p = form2.requested_profile("teletwin_desktop/gripper-g")
    payload = dict(
        embodiment="teletwin_desktop/gripper-g",
        instruction="Put 1 ball into the large test tube.",
        observation=dict(
            images={"front": b"f", "left_wrist": b"l", "right_wrist": b"r"},
            state=dict(
                left_ee=dict(
                    position=[0.3, 0.1, 0.2],
                    rotation_rpy=[0.0, 0.0, 0.0],
                    gripper=-0.000954,
                ),
                right_ee=dict(
                    position=[0.3, -0.1, 0.2],
                    rotation_rpy=[0.0, 0.0, 0.0],
                    gripper=-0.000572,
                ),
            ),
        ),
    )
    obs = form2.to_internal(payload, None, supported=form2.PUBLIC_PROFILES)
    assert obs["state"]["follow1_pos"][6] == 0.0
    assert obs["state"]["follow2_pos"][6] == 0.0
    payload["observation"]["state"]["left_ee"]["gripper"] = -(
        p.gripper_zero_tolerance + 0.01
    )
    with pytest.raises(form2.RequestError) as exc:
        form2.to_internal(payload, None, supported=form2.PUBLIC_PROFILES)
    assert exc.value.code == "invalid_state"
    assert exc.value.__cause__ is not None
    assert "left_ee" in str(exc.value.__cause__)
