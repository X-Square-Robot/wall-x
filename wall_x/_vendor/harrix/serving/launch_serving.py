#!/usr/bin/env python3
"""
Server script for Wall-X model.

This script serves a Wall-X model using a websocket server, allowing
clients to connect and get action predictions from observations.

"""

import dataclasses
import enum
import inspect
import logging
import os
import sys
from typing import Annotated, Literal

import tyro

from wall_x._vendor.harrix.serving.websocket_policy_server import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    WebsocketPolicyServer,
)
from wall_x.inference.routing import is_oss10_checkpoint
from wall_x.robot_types import TELETWIN, internal_robot_type


def _server_model_config_to_infer_kwargs(model_config) -> dict:
    from wall_x._vendor.harrix.serving._wallx_infer.infer_config import InferConfig

    infer_params = inspect.signature(InferConfig.__init__).parameters
    kwargs = {
        k: v
        for k, v in vars(model_config).items()
        if v is not None and k in infer_params
    }
    if model_config.robot_type != "turtle":
        kwargs["robot_type"] = internal_robot_type(model_config.robot_type)
    return kwargs


def get_wallx_policy(
    model_config, image_passing_mode, serialize_actions=True, *, dual=None
):
    if dual is None:
        dual = is_oss10_checkpoint(model_config.checkpoint_path)
    if dual:
        if model_config.robot_type == "libero_panda":
            raise ValueError(
                "LIBERO requires WallOSSPolicy or scripts/eval_libero_oss10.py"
            )
        if not serialize_actions:
            raise ValueError("WALL-OSS-1.0 requires serialized commands")
        defaults = ServerModelConfig()
        if model_config.robot_type == "turtle":
            raise ValueError("WALL-OSS-1.0 expects teletwin_desktop or quanta_x1_pro")
        allowed = {
            "checkpoint_path",
            "model_device",
            "num_inference_timesteps",
            "control_mode",
            "response_profile",
            "accelerate",
            "enable_rtc",
            "max_inference_delay",
            "selfcheck",
            "robot_id",
            "robot_type",
        }
        unsupported = [
            key
            for key, value in vars(model_config).items()
            if key not in allowed and value != getattr(defaults, key)
        ]
        if unsupported:
            raise ValueError(
                f"WALL-OSS-1.0 does not support these overrides: {unsupported}"
            )

        from wall_x.inference.oss10.engine import OSS10Engine

        engine = OSS10Engine(
            model_config.checkpoint_path,
            model_config.model_device,
            model_config.robot_id,
            internal_robot_type(model_config.robot_type),
            model_config.response_profile,
            model_config.control_mode,
            num_inference_timesteps=model_config.num_inference_timesteps,
            accelerate=model_config.accelerate,
            enable_rtc=model_config.enable_rtc,
            max_inference_delay=model_config.max_inference_delay,
        )
        if model_config.selfcheck:
            from wall_x.inference.oss10.engine import run_selfcheck

            run_selfcheck(engine, model_config.selfcheck)
        return engine

    if model_config.enable_rtc or model_config.max_inference_delay != 4:
        raise ValueError("Session RTC flags require WALL-OSS-1.0")
    if model_config.accelerate != "none":
        raise ValueError("--accelerate requires WALL-OSS-1.0")
    if model_config.control_mode != "auto":
        raise ValueError("--control-mode requires WALL-OSS-1.0")
    if model_config.response_profile != "x2robot_sync":
        raise ValueError("--response-profile requires WALL-OSS-1.0")
    if model_config.selfcheck or model_config.robot_id:
        raise ValueError("--selfcheck and --robot-id require a WALL-OSS-1.0 checkpoint")
    from wall_x._vendor.harrix.serving._wallx_infer.infer_config import InferConfig
    from wall_x._vendor.harrix.serving.policy.wall_x_policy import WallXPolicy

    config = InferConfig(**_server_model_config_to_infer_kwargs(model_config))
    return WallXPolicy(
        config=config,
        image_passing_mode=image_passing_mode,
        serialize_actions=serialize_actions,
    )


logger = logging.getLogger(__name__)


class EnvMode(enum.Enum):
    """Supported environments/datasets."""

    X2ROBOT = "x2robot"
    LIBERO = "libero"


@dataclasses.dataclass
class ServerModelConfig:
    """Configuration for loading a Wall-X model."""

    checkpoint_path: str | None = None
    train_config_path: str | None = None
    robot_type: Annotated[
        str,
        tyro.conf.arg(
            help="teletwin_desktop, quanta_x1_pro or turtle (Wall-OSS-0.5 only)"
        ),
    ] = TELETWIN
    robot_action_start_ratio: float = (
        0.0  # proportion of action execution to start from
    )
    robot_action_end_ratio: float = 1.0  # proportion of action execution to end at
    robot_action_interpolate_multiplier: int = 1  # action interpolation multiplier
    robot_use_joint_angle_control: bool = (
        False  # use joint angle control (model must predict joints)
    )
    turtle_as_desktop: Annotated[bool, tyro.conf.arg(name="turtle-as-dual-arm")] = False
    ex001_as_desktop: Annotated[
        bool, tyro.conf.arg(name="quanta-x1-pro-as-dual-arm")
    ] = False
    action_horizon: int = 32  # specify the correct horizon for the model
    action_dim: int | None = None
    model_device: str = "cuda"
    num_inference_timesteps: int = 10
    num_inference_steps: int | None = None
    cfg_scale: float | None = None
    seed: int | None = None
    save_video_dir: str = "./videos"

    # Please specify explicitly if the checkpoint was not trained on the x2robot dataset.
    norm_key: str | None = None
    # Model cameras; None = infer from train config ``data.key_mappings.camera``.
    cam_names: list[str] | None = None
    # Robot camera keys in incoming websocket observations.
    camera_front_key: str = "camera_front"
    camera_left_key: str = "camera_left"
    camera_right_key: str = "camera_right"
    # Serving prompt controls. If the client request has no instruction,
    # default_instruction is used. prompt_template follows train-config semantics.
    default_instruction: str | None = None
    prompt_template: str | None = None
    qwen25_prompt_template: str | None = None
    prompt_priority_order: str | None = None
    enable_rtc: bool = False
    max_inference_delay: int = 4
    accelerate: Literal["none", "cached", "cuda_graph"] = "none"
    control_mode: Literal["auto", "arms_only", "full_body"] = "auto"
    response_profile: Literal["x2robot_sync", "standard"] = "x2robot_sync"
    selfcheck: str | None = None
    robot_id: str | None = None


@dataclasses.dataclass
class Args:
    """Arguments for the serve_wall_x script."""

    # Environment mode (used for default configurations)
    env: EnvMode = EnvMode.X2ROBOT

    # The checkpoint directory selects the model family.
    model_config: ServerModelConfig | None = None

    # Default text prompt to use if not provided in observation
    default_prompt: str | None = None

    # Port to serve the policy on
    port: int = DEFAULT_PORT

    # Host to bind the server to
    host: str = DEFAULT_HOST

    # Enable debug logging
    debug: bool = False

    # Image passing mode
    image_passing_mode: str = "base64"  # ["numpy", "base64"]

    # Model type
    model_type: str = (
        "wallx"  # Checkpoint metadata selects Qwen2.5 or Wall-OSS (Qwen3.5)
    )

    # Serialize actions via robot_preprocessor (True for robot control, False for raw output)
    serialize_actions: bool = True
    auto_serialize_actions: bool = False

    # -- Dynamic batching -----------------------------------------
    # Set max_batch_size to enable dynamic batching. None = single mode.
    max_batch_size: int | None = None
    max_wait_time_ms: float = 0
    max_queue_size: int = 100
    timeout_ms: float = 30000

    # -- Engine flags ---------------------------------------------
    enable_experimental_engine: bool = False
    enable_cuda_graph: bool = False


def get_model_config(args: Args) -> ServerModelConfig:
    config = args.model_config
    if config is None or not config.checkpoint_path:
        raise ValueError("Provide --checkpoint-path via scripts/run_serving.sh")
    return config


def create_policy(args: Args):
    """Create a policy from the given arguments."""
    model_config = get_model_config(args)
    if not args.host.strip() or not 1 <= args.port <= 65535:
        raise ValueError("Specify a host and a port between 1 and 65535")
    if args.image_passing_mode not in ("base64", "numpy"):
        raise ValueError("Expected base64 or numpy image mode")
    if args.max_batch_size is not None and args.max_batch_size <= 0:
        raise ValueError("Batch size must be positive")
    if args.model_type != "wallx":
        raise ValueError(
            f"Unsupported model type: {args.model_type!r}. "
            "The public package only supports model_type='wallx'."
        )
    dual = is_oss10_checkpoint(model_config.checkpoint_path)
    if dual and (
        args.env != EnvMode.X2ROBOT
        or args.enable_cuda_graph
        or args.enable_experimental_engine
        or args.max_batch_size is not None
        or args.default_prompt is not None
    ):
        raise ValueError(
            "WALL-OSS-1.0 supports synchronous X2ROBOT serving without batching, graphs or prompt overrides"
        )
    if args.auto_serialize_actions:
        args.serialize_actions = dual
    policy = get_wallx_policy(
        model_config, args.image_passing_mode, args.serialize_actions, dual=dual
    )
    return policy


def main(args: Args) -> None:
    """Main function to start the Wall-X model server."""
    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Set engine environment variables
    if args.enable_experimental_engine:
        os.environ["ENABLE_EXPERIMENTAL_INFERENCE_ENGINE"] = "true"
        logger.info("ENABLE_EXPERIMENTAL_INFERENCE_ENGINE=true")

    if args.enable_cuda_graph:
        os.environ["ENABLE_CUDA_GRAPH"] = "true"
        logger.info("ENABLE_CUDA_GRAPH=true")

    logger.info("Starting model server")
    logger.info(f"Model type: {args.model_type}")
    logger.info(f"Environment: {args.env.value}")
    logger.info(f"Port: {args.port}")
    logger.info(f"Host: {args.host}")

    # Create policy
    try:
        policy = create_policy(args)
    except Exception:
        logger.exception("Failed to create policy")
        sys.exit(1)

    # Get policy metadata
    logger.info(f"Serialize actions: {args.serialize_actions}")
    policy_metadata = policy.metadata
    policy_metadata["env"] = args.env.value

    batching_str = (
        f"batch_size={args.max_batch_size}, wait={args.max_wait_time_ms}ms"
        if args.max_batch_size
        else "disabled"
    )
    logger.info(f"Batching: {batching_str}")

    # Create and start server
    server = WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=policy_metadata,
        max_batch_size=args.max_batch_size,
        max_wait_time_ms=args.max_wait_time_ms,
        max_queue_size=args.max_queue_size,
        timeout_ms=args.timeout_ms,
    )

    logger.info("Starting server...")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception:
        logger.exception("Server failed")
        sys.exit(1)


if __name__ == "__main__":
    # Accept the old Wall-OSS-0.5 flags without advertising them in --help.
    aliases = {
        f"--model-config.{prefix}{old}-as-desktop": f"--model-config.{prefix}{new}-as-dual-arm"
        for prefix in ("", "no-")
        for old, new in (("ex001", "quanta-x1-pro"), ("turtle", "turtle"))
    }
    main(tyro.cli(Args, args=[aliases.get(arg, arg) for arg in sys.argv[1:]]))
