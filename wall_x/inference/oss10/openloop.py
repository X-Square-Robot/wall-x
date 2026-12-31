"""Dual-arm and full-body Form 2 replay on the prepared LeRobot clock."""

import re

import numpy as np

from wall_x.robot_types import QUANTA, TELETWIN, public_robot_type

from . import form2
from .bundle import identity

BODY_LABELS = (
    "vx (m/s)",
    "vy (m/s)",
    "wz (rad/s)",
    "lift (m)",
    "yaw (rad)",
    "pitch (rad)",
)


def select_embodiment(robot_type, embodiment=None):
    supported = form2.metadata(robot_type)["embodiments"]
    if embodiment is None:
        return supported[0]
    if embodiment not in supported:
        raise ValueError(
            f"Unsupported {public_robot_type(robot_type)} embodiment: {embodiment}"
        )
    return embodiment


def check_server(meta, package=None, robot_type=TELETWIN, embodiment=None):
    robot_type = public_robot_type(robot_type)
    if meta.get("robot_type") != robot_type:
        raise ValueError(f"Expected WALL-OSS-1.0 robot_type={robot_type}")
    if robot_type == QUANTA and meta.get("control_mode") == "arms_only":
        raise ValueError(
            "Full-body replay requires body predictions. Select auto or full_body."
        )
    for field, min_value in (
        ("checkpoint_step", 0),
        ("finetune_step", 0),
        ("num_inference_timesteps", 1),
    ):
        if field in meta and (
            not isinstance(meta[field], int)
            or isinstance(meta[field], bool)
            or meta[field] < min_value
        ):
            raise ValueError(f"Invalid {field}")
    if "manifest_sha256" in meta and not re.fullmatch(
        "[0-9a-f]{64}", str(meta["manifest_sha256"])
    ):
        raise ValueError("Invalid manifest_sha256")
    selected = select_embodiment(robot_type, embodiment)
    if selected not in meta.get("embodiments", []):
        raise ValueError(f"Server does not support embodiment {selected}")
    expected = dict(
        protocol_version=form2.PROTOCOL,
        api_schema="public_v2",
        task="B",
        infer_type="sync",
        output_source="master",
        valid_rows=form2.VALID,
        row_dt_s=form2.ROW_DT,
        action_horizon=form2.HORIZON,
        serialized_horizon=form2.wire_rows(meta.get("response_profile", "standard")),
        rtc_enabled=(
            meta.get("prefix_conditioning") == "full_row_pin"
            and isinstance(meta.get("max_inference_delay"), int)
            and not isinstance(meta["max_inference_delay"], bool)
            and 1 <= meta["max_inference_delay"] <= 6
        ),
        gripper_unit="radians",
        anchor_rows=0,
        terminal_repeat_rows=form2.wire_rows(meta.get("response_profile", "standard"))
        - form2.VALID,
    )
    if package is not None:
        expected["finetune_step"] = None
        expected.update(identity(package))
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(
                f"Expected WALL-OSS-1.0 {key}={value}, got {meta.get(key)}"
            )


def request(data, index, anchor, state, seed, encode, embodiment=None):
    from wall_x.trainer.dual_head.data import CAMERAS

    mobile = public_robot_type(data.robot_type) == QUANTA
    if state.shape != (20 if mobile else 14,) or not np.isfinite(state).all():
        raise ValueError("Unexpected replay observation")
    arms = {}
    if mobile:
        arms.update(
            car_pose=state[14:17].tolist(),
            lift=float(state[17]),
            head_pose=state[18:].tolist(),
        )
    for name, row in zip(form2.ARMS, state[:14].reshape(2, 7)):
        arms[name] = dict(
            position=row[:3].tolist(),
            rotation_rpy=row[3:6].tolist(),
            gripper=float(row[6]),
        )
    views = {
        key: encode(np.asarray(data.image(index, anchor, camera)))
        for key, camera in zip(form2.VIEWS, CAMERAS, strict=True)
    }
    # Scope noise to the observation, independent of episode iteration order.
    replay_seed = int(np.random.default_rng([seed, index, anchor]).integers(2**63 - 1))
    return dict(
        embodiment=select_embodiment(data.robot_type, embodiment),
        instruction=data.episodes[index]["instruction"],
        observation=dict(state=arms, images=views),
        use_history=False,
        **({"return_body": dict.fromkeys(form2.BODY, True)} if mobile else {}),
        _sampling=dict(seed=str(replay_seed), request_id=f"ep{index}-{anchor}"),
    )


def commands(result, robot_type=TELETWIN, embodiment=None, *, metadata=None):
    length = (metadata or {}).get("serialized_horizon", form2.HORIZON)
    if length not in (form2.HORIZON, form2.VALID):
        raise ValueError("Invalid serialized horizon")
    expected = dict(
        embodiment=select_embodiment(robot_type, embodiment),
        normalization="provided",
        output_source="master",
        valid_rows=form2.VALID,
    )
    if (
        any(result.get(k) != v for k, v in expected.items())
        or result.get("row_dt_s", form2.ROW_DT) != form2.ROW_DT
    ):
        raise ValueError("Unexpected Form 2 command metadata")
    if (
        result.get("history", {}).get("L") != 0
        or result.get("rtc", {}).get("enabled") is not False
    ):
        raise ValueError("Cold replay requires no history or RTC")

    def field(fields, name, width):
        arr = np.asarray(fields.get(name), dtype=np.float64)
        shape = (length, width) if width > 1 else (length,)
        if (
            arr.shape != shape
            or not np.isfinite(arr).all()
            or (length == form2.HORIZON and not np.array_equal(arr[-1], arr[-2]))
        ):
            raise ValueError(f"Invalid {name} shape, values or terminal repeat")
        return arr[: form2.VALID]

    chunks = []
    actions = result["actions"]
    for arm in form2.ARMS:
        for name, width in (("position", 3), ("rotation_rpy", 3), ("gripper", 1)):
            chunks.append(field(actions[arm], name, width))
    if public_robot_type(robot_type) == QUANTA:
        velocity = field(actions, "velocity_decomposed_odom", 3)
        if velocity[:, 1].any():
            raise ValueError("Expected zero lateral velocity for quanta_x1_pro")
        chunks.extend(
            [velocity, field(actions, "lift", 1), field(actions, "head_pose", 2)]
        )
    return np.column_stack(chunks)


def max_stride(fps):
    return int(np.floor(form2.VALID * form2.ROW_DT * fps))


def align(chunk, fps, count):
    """t=0 is the observation. The first public command is at +1 model tick."""
    from scipy.spatial.transform import Rotation, Slerp

    if not 1 <= count <= max_stride(fps) or fps * form2.ROW_DT > 1:
        raise ValueError("Target times would require extrapolating the master commands")
    ticks = np.arange(1, form2.VALID + 1) * form2.ROW_DT
    target = np.arange(1, count + 1) / fps
    if chunk.shape not in ((form2.VALID, 14), (form2.VALID, 20)):
        raise ValueError("Expected 31 unpadded arm or full-body rows")
    aligned = np.empty((count, chunk.shape[1]), dtype=np.float32)
    for k in range(14, chunk.shape[1]):
        aligned[:, k] = np.interp(target, ticks, chunk[:, k])
    for start in (0, 7):
        for k in (start, start + 1, start + 2, start + 6):
            aligned[:, k] = np.interp(target, ticks, chunk[:, k])
        rot = slice(start + 3, start + 6)
        rotations = Rotation.from_euler("xyz", chunk[:, rot])
        aligned[:, rot] = Slerp(ticks, rotations)(target).as_euler("xyz")
    return aligned
