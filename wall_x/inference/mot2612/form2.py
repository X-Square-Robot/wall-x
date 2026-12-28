"""Physical-unit Form 2 adapter for synchronous dual-arm Task B."""

import numpy as np

from wall_x.robot_types import QUANTA, TELETWIN, public_robot_type

from .bundle import MANIFEST_SHA256, MODEL_ID, STEP

PROTOCOL = "2610-dualhead-v2"
ROW_DT = 0.0337
HORIZON = 32
VALID = 31
ARMS = ("left_ee", "right_ee")
QUANTA_GRIPPER = f"{QUANTA}/gripper-g"
TELETWIN_GRIPPER = f"{TELETWIN}/gripper-g"
EMBODIMENTS = (QUANTA_GRIPPER, TELETWIN_GRIPPER)
VIEWS = {
    "front": "face_view",
    "left_wrist": "left_wrist_view",
    "right_wrist": "right_wrist_view",
}


# Public observation key, internal state key and physical width.
BODY = {
    "car_pose": ("velocity_decomposed_odom", 3),
    "lift": ("lift", 1),
    "head_pose": ("head_pos", 2),
}


def metadata(robot_type=TELETWIN):
    robot_type = public_robot_type(robot_type)
    return dict(
        robot_type=robot_type,
        api_schema="public_v2",
        supported_schemas=(
            ["public_v2"] if robot_type == QUANTA else ["public_v2", "internal"]
        ),
        protocol_version=PROTOCOL,
        model_id=MODEL_ID,
        model_version=MODEL_ID,
        checkpoint_step=STEP,
        manifest_sha256=MANIFEST_SHA256,
        embodiments=(
            [QUANTA_GRIPPER]
            if robot_type == QUANTA
            else [TELETWIN_GRIPPER, QUANTA_GRIPPER]
        ),
        task="B",
        output_source="master",
        valid_rows=VALID,
        row_dt_s=ROW_DT,
        serialized_horizon=HORIZON,
        anchor_rows=0,
        trained_max_inference_delay=0,
    )


def _fields(obj, required, optional=()):
    if (
        not isinstance(obj, dict)
        or not set(required) <= obj.keys()
        or obj.keys() - set(required) - set(optional)
    ):
        raise ValueError(f"Expected fields {required} with optional fields {optional}")


def _state(frame, *, mobile=False, current=None):
    # Command and follow histories may omit any body channels. Only the
    # observation is required to supply the entire EX001 state.
    required = (*ARMS, *BODY) if mobile and current is None else ARMS
    _fields(frame, required, BODY if mobile else ())
    out = {}
    for i, arm in enumerate(ARMS, 1):
        item = frame[arm]
        _fields(item, ("position", "rotation_rpy", "gripper"))
        xyz, rpy, grip = (
            np.asarray(item[key], dtype=np.float64)
            for key in ("position", "rotation_rpy", "gripper")
        )
        if xyz.shape != (3,) or rpy.shape != (3,) or grip.shape not in ((), (1,)):
            raise ValueError(
                f"Expected {arm} xyz, roll/pitch/yaw and one gripper reading"
            )
        row = np.r_[xyz, rpy, grip]
        if not np.isfinite(row).all():
            raise ValueError(f"Non-finite {arm} reading")
        out[f"follow{i}_pos"] = row
    if mobile:
        for name, (key, width) in BODY.items():
            if name not in frame:
                out[key] = current[key].copy()
                continue
            value = np.asarray(frame[name], dtype=np.float64)
            if width == 1 and value.ndim == 0:
                value = value.reshape(1)
            if value.shape != (width,) or not np.isfinite(value).all():
                raise ValueError(f"Expected {width} finite values for {name}")
            out[key] = value
    return out


def _history_rows(rows, current=None):
    if isinstance(rows, dict):
        _fields(rows, ARMS, BODY if current is not None else ())
        sizes = set()
        for name, fields in rows.items():
            if name in BODY:
                columns = [fields]
            else:
                _fields(fields, ("position", "rotation_rpy", "gripper"))
                columns = fields.values()
            for column in columns:
                if not isinstance(column, (list, tuple, np.ndarray)) or (
                    isinstance(column, np.ndarray) and column.ndim == 0
                ):
                    raise ValueError("Expected a sequence for each history field")
                sizes.add(len(column))
        if len(sizes) != 1 or not 1 <= next(iter(sizes)) <= 4:
            raise ValueError("History trajectories require matching lengths of 1 to 4")
        rows = [
            {
                arm: fields[i] if arm in BODY else {k: v[i] for k, v in fields.items()}
                for arm, fields in rows.items()
            }
            for i in range(sizes.pop())
        ]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 4:
        raise ValueError("Provide 1 to 4 past rows, oldest first")
    return [_state(row, mobile=current is not None, current=current) for row in rows]


def _noise(options):
    import torch

    _fields(options, ("seed",), ("session_id", "request_id"))
    seed = str(options["seed"])
    if not seed.isascii() or not seed.isdecimal() or not 0 <= int(seed) < 2**63:
        raise ValueError("Replay seed must be an unsigned 63-bit integer")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn((1, HORIZON, 26), generator=generator, dtype=torch.float32)


def to_internal(payload, robot, *, robot_type=TELETWIN):
    """Validate a physical frame and convert explicit history like current proprioception."""
    _fields(
        payload,
        ("embodiment", "instruction", "observation"),
        (
            "api_schema",
            "normalization",
            "history",
            "use_history",
            "session_id",
            "infer_type",
            "return_body",
            "_sampling",
            "follow_gripper_zero",
            "image_wire_format",
            "action_horizon",
        ),
    )
    mobile = public_robot_type(robot_type) == QUANTA
    if mobile and payload["embodiment"] != QUANTA_GRIPPER:
        raise ValueError("quanta_x1_pro requires quanta_x1_pro/gripper-g")
    body = payload.get("return_body")
    if body is not None:
        _fields(body, (), ("car_pose", "lift", "head_pose", "head_pos"))
        if any(not isinstance(value, bool) for value in body.values()) or (
            mobile and "head_pose" in body and "head_pos" in body
        ):
            raise ValueError("Expected one boolean switch per body channel")
        if not mobile and any(body.values()):
            raise ValueError("Body actions are unavailable on teletwin_desktop")
    if payload["embodiment"] not in EMBODIMENTS:
        raise ValueError("Only dual-arm gripper-G requests are supported")
    if (
        payload.get("api_schema", "public_v2") != "public_v2"
        or payload.get("normalization", "provided") != "provided"
    ):
        raise ValueError("Use public_v2 with provided physical-unit normalization")
    if (
        payload.get("infer_type", "sync") != "sync"
        or payload.get("action_horizon", HORIZON) != HORIZON
    ):
        raise ValueError("Only synchronous 32-row requests are supported")
    if (
        not isinstance(payload["instruction"], str)
        or not payload["instruction"].strip()
    ):
        raise ValueError("Instruction is required")
    obs = payload["observation"]
    _fields(obs, ("state", "images"))
    images = obs["images"]
    _fields(images, VIEWS.keys())
    if payload.get("image_wire_format", "base64") not in ("base64", "jpeg") or any(
        not isinstance(v, (str, bytes)) for v in images.values()
    ):
        raise ValueError("Expected base64 or JPEG bytes for all three views")
    state = _state(obs["state"], mobile=mobile)
    current = state if mobile else None
    block = {}
    history = payload.get("history", {})
    if isinstance(history, bool):
        history = {"enabled": history}
    _fields(history, (), ("follow", "command", "enabled", "reset"))
    for obj, key in (
        (payload, "use_history"),
        (history, "enabled"),
        (history, "reset"),
    ):
        if key in obj and not isinstance(obj[key], bool):
            raise ValueError(f"{key} must be boolean")
    enabled = payload.get("use_history", history.get("enabled"))
    if "follow" in history or "command" in history:
        if (
            enabled is False
            or history.get("enabled") is False
            or history.get("reset")
            or "follow" not in history
        ):
            raise ValueError("Expected enabled explicit follow history without reset")
        block["hist_follow"] = _history_rows(history["follow"], current)
        if "command" in history:
            block["hist_cmd"] = _history_rows(history["command"], current)
            if len(block["hist_cmd"]) != len(block["hist_follow"]):
                raise ValueError("Mismatched history lengths")
    elif enabled or history.get("enabled"):
        raise ValueError("Supply explicit history; automatic caching is disabled")

    request = dict(
        state=state,
        views={v: images[k] for k, v in VIEWS.items()},
        instruction=payload["instruction"],
        physical_dynamics=block,
    )
    if "follow_gripper_zero" in payload:
        request["follow_gripper_zero"] = payload["follow_gripper_zero"]
    # Apply zero correction before converting history into 26D. The shared
    # engine separately corrects the current pose, never the master commands.
    if "hist_follow" in block:
        from wall_x.inference.dual_head._reference.serving import gripper_zero

        zeros = gripper_zero.resolve(request)
        if zeros is not None:
            corrected, _ = gripper_zero.correct_obs(request, zeros)
            block["hist_follow"] = corrected["physical_dynamics"]["hist_follow"]
        for name in tuple(block):
            block[name] = np.stack(
                [
                    robot.state_to_robot_state_action_data(row)
                    .get_agent_pos()
                    .reshape(26)
                    for row in block[name]
                ]
            )
    if "_sampling" in payload:
        block["init_noise"] = _noise(payload["_sampling"])
    return request


def response(embodiment, result, *, robot_type=TELETWIN, return_body=None):
    """Remove the internal anchor exactly once and retain one padding row."""
    mobile = public_robot_type(robot_type) == QUANTA
    info = result["pd_prediction"]
    if result["model_valid_rows"] != VALID or info["valid_master_rows"] != VALID:
        raise ValueError("Invalid model valid row count")
    actions = {}
    clipped = False
    for i, arm in enumerate(ARMS, 1):
        rows = np.asarray(result[f"follow{i}_pos"])
        start = 0 if mobile else 1
        if rows.shape != (HORIZON + start, 7) or not np.isfinite(rows).all():
            raise ValueError("Invalid arm command sequence")
        rows = rows[start:].copy()
        grip = rows[:VALID, 6]
        if (grip < 0).any() or (grip > 1.526).any():
            clipped = True
            np.clip(grip, 0.0, 1.526, out=grip)
        rows[-1] = rows[-2]
        actions[arm] = dict(
            position=rows[:, :3].tolist(),
            rotation_rpy=rows[:, 3:6].tolist(),
            gripper=rows[:, 6].tolist(),
        )
    if mobile:
        switches = return_body or {}
        for name, (key, width) in BODY.items():
            rows = np.array(result[key], dtype=np.float64, copy=True)
            if rows.shape != (HORIZON, width) or not np.isfinite(rows).all():
                raise ValueError(f"Invalid {key} sequence")
            rows[-1] = rows[-2]
            if name == "car_pose":
                rows[:, 1] = 0.0
            if switches.get(name, switches.get(key, True)):
                wire_name = key if name == "car_pose" else name
                actions[wire_name] = (rows[:, 0] if width == 1 else rows).tolist()
    length = info["history_rows"]
    return dict(
        embodiment=embodiment,
        normalization="provided",
        actions=actions,
        valid_rows=VALID,
        output_source="master",
        row_dt_s=ROW_DT,
        pd_prediction=info,
        server_timing=result.get("server_timing", {}),
        history=dict(
            enabled=bool(length), source="client" if length else "disabled", L=length
        ),
        rtc=dict(enabled=False, effective_delay=0, trained_max_delay=0),
        control_context=dict(source="none", slots_set=0),
        grip_check=dict(status="clipped" if clipped else "ok", max=1.526),
    )
