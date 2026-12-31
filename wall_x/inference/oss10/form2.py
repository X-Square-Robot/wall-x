"""Physical-unit Form 2 adapter for synchronous dual-arm Task B."""

import base64
import io
from dataclasses import dataclass

import numpy as np

from wall_x.embodiments import get_embodiment
from wall_x.robot_types import QUANTA, TELETWIN, public_robot_type

from .bundle import MODEL_ID
from .protocol import RequestError, normalize, validate

PROTOCOL = "2610-dualhead-v2"
_ARMS_PROFILE = get_embodiment(TELETWIN)
_MOBILE_PROFILE = get_embodiment(QUANTA)
ROW_DT = _ARMS_PROFILE.row_dt_s
VALID = _ARMS_PROFILE.valid_rows
HORIZON = VALID + 1
GRIP_MIN, GRIP_MAX = _ARMS_PROFILE.gripper_range
ARMS = ("left_ee", "right_ee")
QUANTA_GRIPPER = _MOBILE_PROFILE.name
TELETWIN_GRIPPER = _ARMS_PROFILE.name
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


@dataclass(frozen=True)
class LocalRGB:
    """In-process pixels only. MessagePack clients still supply encoded images."""

    pixels: np.ndarray


def wire_rows(profile, horizon=HORIZON):
    if profile not in ("x2robot_sync", "standard"):
        raise ValueError("Expected x2robot_sync or standard")
    return horizon - 1 if profile == "x2robot_sync" else horizon


def check_mode(robot_type, mode):
    if mode not in ("auto", "arms_only", "full_body"):
        raise ValueError("Expected auto, arms_only or full_body")
    if get_embodiment(robot_type).body == "none" and mode == "full_body":
        raise ValueError("teletwin_desktop cannot use full_body")


def requested_profile(name):
    try:
        profile = get_embodiment(name)
        if (
            name not in (profile.name, profile.robot_type)
            or profile.name not in PUBLIC_PROFILES
        ):
            raise ValueError
        return profile
    except ValueError:
        raise RequestError(
            "unsupported_embodiment", "Unknown public Form 2 embodiment"
        ) from None


PUBLIC_PROFILES = (
    *EMBODIMENTS,
    "teletwin_desktop/gripper-h",
    "quanta_x1_pro/gripper-h",
    "quanta_x1/gripper-g",
    "quanta_x1/gripper-h",
    "desktop_agilex/gripper",
    "desktop_yam/gripper",
)


def needs_body(request, robot_type, mode):
    """Select conditioning from measurements only. Output switches cannot enable inputs."""
    mobile = get_embodiment(robot_type).body != "none"
    if mobile and requested_profile(request.get("embodiment")).robot_type != QUANTA:
        raise RequestError("unsupported_embodiment", "Expected quanta_x1_pro")
    obs = request.get("observation")
    state = obs.get("state") if isinstance(obs, dict) else None
    if not isinstance(state, dict):
        raise RequestError("invalid_state", "Expected observation.state")
    supplied = BODY.keys() & state.keys()
    if supplied and (not mobile or supplied != BODY.keys()):
        raise RequestError(
            "invalid_state",
            "Only quanta_x1_pro accepts body state. Supply head_pose, lift and car_pose together.",
        )
    if mode == "full_body" and not supplied:
        raise RequestError(
            "invalid_state", "full_body requires head_pose, lift and car_pose"
        )
    return bool(supplied)


def metadata(
    robot_type=TELETWIN,
    response_profile="x2robot_sync",
    *,
    horizon=HORIZON,
    package=None,
):
    robot_type = public_robot_type(robot_type)
    profile = get_embodiment(robot_type)
    package = package or {}
    return dict(
        robot_type=robot_type,
        api_schema="public_v2",
        supported_schemas=(
            ["public_v2"] if robot_type == QUANTA else ["public_v2", "internal"]
        ),
        protocol_version=PROTOCOL,
        model_version=package.get("model_id", MODEL_ID),
        **{"model_id": MODEL_ID, "trained_max_inference_delay": 0, **package},
        embodiments=(
            [QUANTA_GRIPPER]
            if robot_type == QUANTA
            else [TELETWIN_GRIPPER, QUANTA_GRIPPER]
        ),
        task=profile.task,
        output_source=profile.output_source,
        valid_rows=horizon - 1,
        row_dt_s=get_embodiment(robot_type).row_dt_s,
        response_profile=response_profile,
        action_horizon=horizon,
        serialized_horizon=wire_rows(response_profile, horizon),
        terminal_repeat_rows=wire_rows(response_profile, horizon) - (horizon - 1),
        anchor_rows=0,
    )


def _fields(obj, required, optional=()):
    if (
        not isinstance(obj, dict)
        or not set(required) <= obj.keys()
        or obj.keys() - set(required) - set(optional)
    ):
        raise ValueError(f"Expected fields {required} with optional fields {optional}")


def _physical(value):
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError("Expected a numeric measurement")
    return array.astype(np.float64, copy=False)


def _state(
    frame,
    *,
    mobile=False,
    current=None,
    profile=_ARMS_PROFILE,
    wire=False,
    clamp_zero=True,
):
    # Command and follow histories may omit any body channels. Only the
    # observation is required to supply the entire EX001 state.
    required = (*ARMS, *BODY) if mobile and current is None else ARMS
    _fields(frame, required, BODY if mobile else ())
    out = {}
    for i, arm in enumerate(ARMS, 1):
        item = frame[arm]
        _fields(item, ("position", "rotation_rpy", "gripper"))
        xyz, rpy, grip = (
            _physical(item[key]) for key in ("position", "rotation_rpy", "gripper")
        )
        if xyz.shape != (3,) or rpy.shape != (3,) or grip.shape not in ((), (1,)):
            raise ValueError(
                f"Expected {arm} xyz, roll/pitch/yaw and one gripper reading"
            )
        row = np.r_[xyz, rpy, grip]
        if not np.isfinite(row).all():
            raise ValueError(f"Non-finite {arm} reading")
        lo, hi = profile.gripper_range
        tol = profile.gripper_zero_tolerance
        grip_val = float(row[-1])
        if not lo - tol <= grip_val <= hi:
            raise ValueError(
                f"Gripper {arm} {grip_val:.6g} outside [{lo - tol:g}, {hi:g}] "
                f"{profile.gripper_unit} (nominal [{lo:g}, {hi:g}], zero_tolerance={tol:g})"
            )
        if grip_val < lo and clamp_zero:
            row[-1] = lo
        if profile.yam_grasp_frame and not wire:
            from wall_x.inference.dual_head.wire import yam_pose

            row = yam_pose(row)
        out[f"follow{i}_pos"] = row
    if mobile:
        for name, (key, width) in BODY.items():
            if name not in frame:
                out[key] = current[key].copy()
                continue
            value = _physical(frame[name])
            if width == 1 and value.ndim == 0:
                value = value.reshape(1)
            if value.shape != (width,) or not np.isfinite(value).all():
                raise ValueError(f"Expected {width} finite values for {name}")
            out[key] = value
    return out


def _history_rows(rows, current=None, profile=_ARMS_PROFILE, *, clamp_zero=True):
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
    return [
        _state(
            row,
            mobile=current is not None,
            current=current,
            profile=profile,
            clamp_zero=clamp_zero,
        )
        for row in rows
    ]


def _noise(options, horizon):
    import torch

    _fields(options, ("seed",), ("session_id", "request_id"))
    seed = str(options["seed"])
    if not seed.isascii() or not seed.isdecimal() or not 0 <= int(seed) < 2**63:
        raise ValueError("Replay seed must be an unsigned 63-bit integer")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn((1, horizon, 26), generator=generator, dtype=torch.float32)


def to_internal(
    payload,
    robot,
    *,
    robot_type=TELETWIN,
    horizon=HORIZON,
    nfe=10,
    supported=EMBODIMENTS,
):
    """Validate a physical frame and convert explicit history like current proprioception."""
    payload = normalize(payload, horizon=horizon, nfe=nfe)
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
    mobile = get_embodiment(robot_type).body != "none"
    profile = requested_profile(payload["embodiment"])
    if profile.name not in supported or (mobile and profile.robot_type != QUANTA):
        raise RequestError(
            "unsupported_embodiment",
            "Missing model scope or incompatible control layout",
        )
    body = payload.get("return_body")
    if body is not None:
        _fields(body, (), ("car_pose", "lift", "head_pose", "head_pos"))
        if any(not isinstance(value, bool) for value in body.values()) or (
            mobile and "head_pose" in body and "head_pos" in body
        ):
            raise ValueError("Expected one boolean switch per body channel")
        if not mobile and any(body.values()):
            raise ValueError("Body actions are unavailable on teletwin_desktop")
    if (
        not isinstance(payload["instruction"], str)
        or not payload["instruction"].strip()
        or len(payload["instruction"]) > 4096
    ):
        raise ValueError("Instruction is required")
    obs = payload["observation"]
    if isinstance(obs, dict) and "images" not in obs:
        raise RequestError("invalid_image", "Missing observation images")
    if isinstance(obs, dict) and "state" not in obs:
        raise RequestError("invalid_state", "Missing observation state")
    _fields(obs, ("state", "images"))
    images = obs["images"]
    with validate("invalid_image", "Expected front, left_wrist and right_wrist images"):
        _fields(images, VIEWS.keys())
    if payload.get("image_wire_format", "base64") not in ("base64", "jpeg") or any(
        not isinstance(v, (str, bytes, LocalRGB)) for v in images.values()
    ):
        raise RequestError(
            "invalid_image", "Expected base64 or JPEG bytes for all three views"
        )
    clamp_follow = "follow_gripper_zero" not in payload
    with validate(
        "invalid_state", "Invalid arm or body state, dimensions or gripper range"
    ):
        state = _state(
            obs["state"],
            mobile=mobile,
            profile=profile,
            wire=True,
            clamp_zero=clamp_follow,
        )
    current = state if mobile else None
    block = {}
    with validate(
        "invalid_history",
        "Expected an aligned explicit history sequence of 1 to 4 rows",
    ):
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
                raise ValueError(
                    "Expected enabled explicit follow history without reset"
                )
            block["hist_follow"] = _history_rows(
                history["follow"], current, profile, clamp_zero=clamp_follow
            )
            if "command" in history:
                block["hist_cmd"] = _history_rows(history["command"], current, profile)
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
        from wall_x.inference.dual_head._reference.serving import gripper_zero

        request["follow_gripper_zero"] = payload["follow_gripper_zero"]
        with validate("invalid_state", "Invalid follow gripper calibration"):
            gripper_zero.resolve(request)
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
        block["init_noise"] = _noise(payload["_sampling"], horizon)
    return request


def response(
    embodiment, result, *, robot_type=TELETWIN, return_body=None, horizon=HORIZON
):
    """Remove the internal anchor exactly once and retain one padding row."""
    mobile = get_embodiment(robot_type).body != "none"
    lo, hi = requested_profile(embodiment).gripper_range
    info = result["pd_prediction"]
    if (
        result["model_valid_rows"] != horizon - 1
        or info["valid_master_rows"] != horizon - 1
    ):
        raise ValueError("Invalid model valid row count")
    actions = {}
    clipped = False
    for i, arm in enumerate(ARMS, 1):
        rows = np.asarray(result[f"follow{i}_pos"])
        start = 0 if mobile else 1
        if rows.shape != (horizon + start, 7) or not np.isfinite(rows).all():
            raise ValueError("Invalid arm command sequence")
        rows = rows[start:].copy()
        grip = rows[: horizon - 1, 6]
        if (grip < lo).any() or (grip > hi).any():
            clipped = True
            np.clip(grip, lo, hi, out=grip)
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
            if rows.shape != (horizon, width) or not np.isfinite(rows).all():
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
        valid_rows=horizon - 1,
        output_source=get_embodiment(robot_type).output_source,
        row_dt_s=get_embodiment(robot_type).row_dt_s,
        pd_prediction=info,
        server_timing=result.get("server_timing", {}),
        history=dict(
            enabled=bool(length), source="client" if length else "disabled", L=length
        ),
        rtc=dict(enabled=False, effective_delay=0, trained_max_delay=0),
        control_context=dict(source="none", slots_set=0),
        grip_check=dict(status="clipped" if clipped else "ok", max=hi),
    )


def decode_views(request):
    """Decode bounded JPEGs to the same BGR input used by the internal adapter."""
    import cv2
    from PIL import Image

    for key, value in request["views"].items():
        if isinstance(value, LocalRGB):
            request["views"][key] = cv2.cvtColor(value.pixels, cv2.COLOR_RGB2BGR)
            continue
        try:
            if isinstance(value, str):
                if value.lower().startswith("data:"):
                    header, _, value = value.partition(",")
                    if header.lower() not in (
                        "data:image/jpeg;base64",
                        "data:image/jpg;base64",
                    ):
                        raise ValueError
                if len(value) > 8 * 1024**2:
                    raise ValueError
                value = base64.b64decode(value, validate=True)
            if not value or len(value) > 6 * 1024**2:
                raise ValueError
            with Image.open(io.BytesIO(value), formats=["JPEG"]) as image:
                if image.width * image.height > 4096 * 2160:
                    raise ValueError
            decoded = cv2.imdecode(np.frombuffer(value, np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                raise ValueError
        except (
            ValueError,
            TypeError,
            OSError,
            cv2.error,
            Image.DecompressionBombError,
        ) as exc:
            raise RequestError(
                "invalid_image", f"Invalid or oversized JPEG for {key}"
            ) from exc
        request["views"][key] = decoded


def profiled_reply(standard, profile, horizon=HORIZON):
    """Apply wire framing after the canonical anchor and padding rules."""
    count = wire_rows(profile, horizon)

    def channel(rows):
        data = np.asarray(rows)
        if (
            len(data) != horizon
            or not np.isfinite(data).all()
            or not np.array_equal(data[-1], data[-2])
        ):
            raise RuntimeError(
                f"Expected {horizon} finite rows with one terminal repeat"
            )
        return rows[:count]

    actions = {}
    for key, values in standard["actions"].items():
        actions[key] = (
            {name: channel(rows) for name, rows in values.items()}
            if isinstance(values, dict)
            else channel(values)
        )
    return {**standard, "actions": actions}
