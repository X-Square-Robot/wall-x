#!/usr/bin/env python3
"""Send one synthetic WALL-OSS-1.0 request. No robot or Wall-X imports."""

import argparse
import base64
import io
import json
import re

QUANTA = "quanta_x1_pro/gripper-g"
TELETWIN = "teletwin_desktop/gripper-g"
MOBILE = (QUANTA, "quanta_x1_pro/gripper-h")
TOOLS = (
    TELETWIN,
    *MOBILE,
    "teletwin_desktop/gripper-h",
    "quanta_x1/gripper-g",
    "quanta_x1/gripper-h",
    "desktop_agilex/gripper",
    "desktop_yam/gripper",
)
ARMS = ("left_ee", "right_ee")


def check_handshake(
    meta, robot, embodiment, manifest=None, *, strict=False, expected_step=None
):
    profile = meta.get("response_profile", "standard")
    if profile not in ("standard", "x2robot_sync"):
        raise ValueError("Unknown response_profile")
    length = 31 if profile == "x2robot_sync" else 32
    expected = dict(
        api_schema="public_v2",
        protocol_version="2610-dualhead-v2",
        task="B",
        robot_type=robot,
        infer_type="sync",
        rtc_enabled=(
            meta.get("prefix_conditioning") == "full_row_pin"
            and isinstance(meta.get("max_inference_delay"), int)
            and not isinstance(meta["max_inference_delay"], bool)
            and 1 <= meta["max_inference_delay"] <= 6
        ),
        output_source="master",
        action_horizon=32,
        serialized_horizon=length,
        valid_rows=31,
        row_dt_s=0.0337,
        anchor_rows=0,
        terminal_repeat_rows=length - 31,
        gripper_unit="radians",
        explicit_history_max_rows=4,
    )
    for key, value in expected.items():
        if not strict and key in (
            "protocol_version",
            "task",
            "explicit_history_max_rows",
        ):
            continue
        if meta.get(key) != value:
            raise ValueError(f"Unexpected server {key}: {meta.get(key)!r}")
    if embodiment not in meta.get("embodiments", []) or (
        robot == "quanta_x1_pro" and embodiment not in MOBILE
    ):
        raise ValueError("Incompatible embodiment")
    digest = meta.get("manifest_sha256")
    if manifest is not None and digest != manifest:
        raise ValueError("Server does not match the requested manifest")
    if not strict and expected_step is None:
        return
    if not isinstance(meta.get("model_id"), str) or not meta["model_id"].strip():
        raise ValueError("Missing model_id")
    nfe = meta.get("num_inference_timesteps")
    if not isinstance(nfe, int) or isinstance(nfe, bool) or nfe < 1:
        raise ValueError("Invalid denoising steps")
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Invalid manifest digest")
    step = meta.get("finetune_step")
    if step is not None and (
        not isinstance(step, int) or isinstance(step, bool) or step <= 0
    ):
        raise ValueError("Invalid fine-tuning identity")
    actual = meta.get("checkpoint_step")
    if (
        not isinstance(actual, int)
        or isinstance(actual, bool)
        or actual < 0
        or (expected_step is not None and actual != expected_step)
    ):
        raise ValueError("Unexpected checkpoint_step")


def make_request(robot, embodiment, history, instruction):
    from PIL import Image, ImageDraw

    def state(t):
        frame = {}
        for name, y in zip(ARMS, (0.12, -0.12)):
            frame[name] = dict(
                position=[0.30 + 0.001 * t, y, 0.22],
                rotation_rpy=[0.1, 0.2, 0.0],
                gripper=0.45,
            )
        if robot == "quanta_x1_pro":
            frame.update(car_pose=[0.0, 0.0, 0.0], lift=0.42, head_pose=[0.0, 0.12])
        return frame

    images = {}
    for i, key in enumerate(("front", "left_wrist", "right_wrist")):
        image = Image.new("RGB", (640, 480), "slategray")
        x = 250 + 50 * i
        ImageDraw.Draw(image).ellipse((x, 180, x + 70, 250), fill="orange")
        buf = io.BytesIO()
        image.save(buf, format="JPEG")
        images[key] = base64.b64encode(buf.getvalue()).decode("ascii")
    request = dict(
        api_schema="public_v2",
        infer_type="sync",
        normalization="provided",
        action_horizon=32,
        embodiment=embodiment,
        instruction=instruction,
        observation=dict(state=state(0), images=images),
        use_history=bool(history),
    )
    if history:
        request["history"] = dict(
            follow=[state(t) for t in range(-history, 0)],
            command=[state(t + 0.2) for t in range(-history, 0)],
        )
    return request


def parse_reply(reply, robot, embodiment, history, *, metadata=None):
    import numpy as np

    if "error" in reply:
        raise RuntimeError(reply["error"])
    length = (metadata or {}).get("serialized_horizon", 32)
    if length not in (31, 32):
        raise ValueError("Invalid serialized horizon")
    count = reply.get("valid_rows")
    if (
        count != 31
        or reply.get("embodiment") != embodiment
        or reply.get("output_source") != "master"
        or reply.get("normalization") != "provided"
        or reply.get("row_dt_s") != 0.0337
        or reply.get("history", {}).get("L") != history
        or reply.get("rtc", {}).get("enabled") is not False
    ):
        raise ValueError("Unexpected response metadata")
    actions = reply["actions"]

    def rows(obj, key, width):
        v = np.asarray(obj[key], dtype=np.float64)
        if (
            v.shape != ((length, width) if width > 1 else (length,))
            or not np.isfinite(v).all()
            or (length == 32 and not np.array_equal(v[-1], v[-2]))
        ):
            raise ValueError(f"Invalid shape, values or padding for {key}")
        return v[:count]

    limit = (
        5.5
        if embodiment.endswith("-h")
        else 1.526 if embodiment.endswith("-g") else 1.0
    )
    result = {}
    for arm in ARMS:
        cmd = actions[arm]
        grip = rows(cmd, "gripper", 1)
        if np.any((grip < 0) | (grip > limit)):
            raise ValueError("Gripper out of range")
        result[arm] = np.column_stack(
            (rows(cmd, "position", 3), rows(cmd, "rotation_rpy", 3), grip)
        )
    if robot == "quanta_x1_pro" and (metadata or {}).get("control_mode") != "arms_only":
        velocity = rows(actions, "velocity_decomposed_odom", 3)
        if velocity[:, 1].any():
            raise ValueError("quanta_x1_pro expects zero lateral velocity")
        result["body_prediction"] = np.column_stack(
            (velocity, rows(actions, "lift", 1), rows(actions, "head_pose", 2))
        )
    elif set(actions) != set(ARMS):
        raise ValueError("Unexpected body action in arms-only response")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default="ws://127.0.0.1:43821")
    parser.add_argument(
        "--robot-type",
        choices=("teletwin_desktop", "quanta_x1_pro"),
        default="teletwin_desktop",
        help="Robot mode (default: %(default)s).",
    )
    parser.add_argument(
        "--embodiment",
        choices=TOOLS,
        help="Default: the selected robot type with /gripper-g.",
    )
    parser.add_argument(
        "--history",
        type=int,
        choices=range(5),
        default=0,
        help="Explicit past rows, oldest first",
    )
    parser.add_argument("--instruction", default="Pick up the orange ball.")
    parser.add_argument(
        "--manifest-sha256",
        "--expected-manifest-sha256",
        help="Pin a particular export's mot.json digest",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Also verify release identity and exact package metadata.",
    )
    parser.add_argument(
        "--arms-only",
        action="store_true",
        help="Send only arm observations, including to a Quanta auto endpoint.",
    )
    parser.add_argument(
        "--expected-step", type=int, help="Expected checkpoint step in strict mode"
    )
    args = parser.parse_args()
    if args.embodiment is None:
        args.embodiment = TELETWIN if args.robot_type == "teletwin_desktop" else QUANTA
    if args.robot_type == "quanta_x1_pro" and args.embodiment not in MOBILE:
        parser.error("Full body requires a Quanta X1 Pro gripper")
    import msgpack
    from websockets.sync.client import connect

    def receive(ws):
        raw = ws.recv(timeout=180)
        if isinstance(raw, str):
            raise RuntimeError(raw)
        return msgpack.unpackb(raw, raw=False)

    with connect(args.uri, max_size=32 * 1024**2, proxy=None) as ws:
        meta = receive(ws)
        check_handshake(
            meta,
            args.robot_type,
            args.embodiment,
            args.manifest_sha256,
            strict=args.strict,
            expected_step=args.expected_step,
        )
        print(
            "Connected to WALL-OSS-1.0",
            args.robot_type,
            args.embodiment,
            meta.get("manifest_sha256", "unverified"),
            flush=True,
        )
        if args.arms_only and meta.get("control_mode") == "full_body":
            parser.error("This endpoint requires complete body observations")
        inputs = "teletwin_desktop" if args.arms_only else args.robot_type
        request = make_request(inputs, args.embodiment, args.history, args.instruction)
        ws.send(msgpack.packb(request, use_bin_type=True))
        reply = receive(ws)
    output = parse_reply(reply, inputs, args.embodiment, args.history, metadata=meta)
    print(
        json.dumps(
            dict(
                valid_rows=reply["valid_rows"],
                row_dt_s=reply["row_dt_s"],
                history=args.history,
                finetune_step=meta.get("finetune_step"),
                channels={
                    k: dict(shape=v.shape, first=v[0].tolist())
                    for k, v in output.items()
                },
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
