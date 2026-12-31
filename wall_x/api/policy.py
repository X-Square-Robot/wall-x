"""Small in-process adapters around the same policies used by run_serving.sh."""

import errno
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class PolicyOutput:
    """Only future actions are exposed in actions. raw retains transport framing."""

    actions: dict
    valid_rows: int
    row_dt_s: float | None
    embodiment: str
    robot_type: str
    control_mode: str
    output_source: str
    metadata: dict
    raw: dict


def _checkpoint(source, revision, local_files_only):
    path = Path(source).expanduser()
    if path.is_dir():
        return path, None
    if (
        not isinstance(source, str)
        or path.is_absolute()
        or source.startswith(".")
        or path.exists()
    ):
        raise FileNotFoundError(f"Expected a local checkpoint directory: {path}")

    from huggingface_hub import snapshot_download

    root = Path(
        snapshot_download(
            repo_id=source, revision=revision, local_files_only=local_files_only
        )
    )
    if not ((root / "model/mot.json").is_symlink() or (root / "mot.json").is_symlink()):
        return root, None
    # Hub cache snapshots point into a sibling blobs directory. Project only
    # those blobs to a private, link-free package without weakening local checks.
    if root.parent.name != "snapshots" or root.is_symlink():
        raise ValueError("Unexpected linked manifest outside the Hub cache")
    package = root if (root / "mot.json").exists() else root / "model"
    if package.is_symlink():
        raise ValueError("Unexpected linked model directory")
    blobs = root.parent.parent / "blobs"
    if blobs.is_symlink():
        raise ValueError("Unexpected linked blobs directory")
    try:
        temp = TemporaryDirectory(prefix="wall-x-", dir=root.parent.parent)
    except OSError as exc:
        if not isinstance(exc, PermissionError) and exc.errno != errno.EROFS:
            raise
        temp = TemporaryDirectory(prefix="wall-x-")
    try:
        for entry in package.rglob("*"):
            rel = entry.relative_to(package)
            if rel.parts[0] in (".cache", ".git"):
                continue
            target = Path(temp.name) / rel
            if entry.is_dir() and not entry.is_symlink():
                target.mkdir(exist_ok=True)
                continue
            src = entry.resolve(strict=True)
            if not src.is_file() or (
                entry.is_symlink() and src.parent != blobs.resolve()
            ):
                raise ValueError("Unexpected file in Hub snapshot")
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                target.hardlink_to(src)
            except OSError as exc:
                if exc.errno not in (
                    errno.EXDEV,
                    errno.EROFS,
                    errno.EPERM,
                    errno.EACCES,
                ):
                    raise
                shutil.copyfile(src, target)
    except BaseException:
        temp.cleanup()
        raise
    return Path(temp.name), temp


def _images(images):
    import numpy as np
    from PIL import Image

    from wall_x.inference.oss10.form2 import LocalRGB

    result = {}
    for name, value in images.items():
        if isinstance(value, (str, bytes)):
            result[name] = value
            continue
        if isinstance(value, Image.Image):
            value = np.asarray(value.convert("RGB"))
        if (
            not isinstance(value, np.ndarray)
            or value.dtype != np.uint8
            or value.ndim != 3
            or value.shape[2] != 3
            or not value.size
            or value.shape[0] * value.shape[1] > 4096 * 2160
        ):
            raise ValueError(f"Expected HWC uint8 RGB pixels for {name}")
        result[name] = LocalRGB(value)
    return result


def _future(value, count, start=0):
    if isinstance(value, dict):
        return {key: _future(rows, count, start) for key, rows in value.items()}
    if len(value) < start + count:
        raise ValueError("Incomplete action channel")
    return value[start : start + count]


class WallOSSPolicy:
    """Load a local or Hub checkpoint once. No robot or network service is started."""

    def __init__(self, engine, profile, robot_type, control_mode, dual):
        self.engine = engine
        self.profile = profile
        self.robot_type = robot_type
        self.control_mode = control_mode
        self._dual = dual

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        *,
        robot_type="teletwin_desktop",
        embodiment=None,
        control_mode="auto",
        response_profile="x2robot_sync",
        device="cuda:0",
        num_inference_timesteps=None,
        accelerate="none",
        enable_rtc=False,
        max_inference_delay=4,
        revision=None,
        local_files_only=False,
        train_config_path=None,
        norm_key=None,
    ):
        from wall_x._vendor.harrix.serving.launch_serving import (
            ServerModelConfig,
            get_wallx_policy,
        )
        from wall_x.embodiments import get_embodiment
        from wall_x.inference.oss10.form2 import PUBLIC_PROFILES
        from wall_x.inference.routing import is_oss10_checkpoint
        from wall_x.robot_types import public_robot_type

        profile = get_embodiment(robot_type if embodiment is None else embodiment)
        robot = get_embodiment(robot_type).robot_type
        if profile.name not in PUBLIC_PROFILES:
            public_robot_type(profile.name)
        if profile.robot_type != robot and (
            robot != "teletwin_desktop" or profile.name not in PUBLIC_PROFILES
        ):
            raise ValueError("Incompatible embodiment and robot type")
        path, temporary = _checkpoint(
            pretrained_model_name_or_path, revision, local_files_only
        )
        try:
            dual = is_oss10_checkpoint(path)
            if not dual and (
                robot != profile.robot_type
                or robot not in ("teletwin_desktop", "quanta_x1_pro")
                or profile.name != get_embodiment(robot).name
            ):
                raise ValueError("Select the matching Wall-OSS-0.5 robot type")
            cfg = ServerModelConfig(
                checkpoint_path=str(path),
                robot_type=(
                    robot
                    if robot in ("quanta_x1_pro", "libero_panda")
                    else "teletwin_desktop"
                ),
                model_device=device,
                control_mode=control_mode,
                response_profile=response_profile,
                accelerate=accelerate,
                enable_rtc=enable_rtc,
                max_inference_delay=max_inference_delay,
                norm_key=norm_key,
                train_config_path=str(train_config_path) if train_config_path else None,
            )
            if num_inference_timesteps is not None:
                cfg.num_inference_timesteps = num_inference_timesteps
            if robot == "libero_panda":
                from wall_x.inference.oss10.panda import PandaEngine

                if enable_rtc or max_inference_delay != 4:
                    raise ValueError("RTC is unavailable for Panda")
                if accelerate != "none":
                    raise ValueError("Panda does not support acceleration")
                if (
                    not dual
                    or control_mode != "auto"
                    or response_profile != "x2robot_sync"
                ):
                    raise ValueError(
                        "Expected a local LIBERO WALL-OSS-1.0 policy with default control settings"
                    )
                engine = PandaEngine(path, device, cfg.num_inference_timesteps)
            else:
                engine = get_wallx_policy(cfg, image_passing_mode="numpy", dual=dual)
            policy = cls(engine, profile, robot, control_mode, dual)
            policy._snapshot = temporary
        except BaseException:
            if temporary is not None:
                temporary.cleanup()
            raise
        return policy

    @property
    def metadata(self):
        return dict(self.engine.metadata)

    def predict(
        self,
        instruction,
        images,
        state,
        *,
        history=None,
        return_body=None,
        embodiment=None,
        seed=None,
        session_id=None,
        use_rtc=False,
        inference_delay=0,
        executed_trajectory=None,
    ) -> PolicyOutput:
        """Use RGB HWC uint8 / PIL or JPEG bytes, Base64 or a JPEG data URI.

        WALL-OSS-1.0 accepts public_v2 state, history and body switches.
        Wall-OSS-0.5 accepts its native state, or public_v2 arm observations.
        """
        from wall_x.embodiments import get_embodiment
        from wall_x.inference.oss10 import form2

        profile = self.profile if embodiment is None else get_embodiment(embodiment)
        frames = _images(images)
        if (
            session_id is not None
            or use_rtc
            or inference_delay
            or executed_trajectory is not None
        ):
            if not self._dual or profile.internal_robot_type == "libero_panda":
                raise ValueError("Session RTC requires a dual-arm WALL-OSS-1.0 profile")
            if executed_trajectory is not None and not use_rtc:
                raise ValueError("Set use_rtc=True with a committed trajectory")
        if self._dual:
            request = dict(
                api_schema="public_v2",
                embodiment=profile.name,
                instruction=instruction,
                observation=dict(images=frames, state=state),
            )
            if session_id is not None:
                request["session_id"] = session_id
            if use_rtc or inference_delay:
                request.update(
                    use_rtc=use_rtc,
                    inference_delay=inference_delay,
                    executed_trajectory=executed_trajectory,
                )
            if history is not None:
                request["history"] = history
            if return_body is not None:
                request["return_body"] = return_body
            if seed is not None:
                request["_sampling"] = {"seed": seed}
            raw = self.engine.infer(request)
            count = raw["valid_rows"]
            actions = _future(raw["actions"], count)
            dt = raw["row_dt_s"]
            source = raw["output_source"]
        else:
            if profile != self.profile or any(
                x is not None for x in (history, return_body, seed)
            ):
                raise ValueError("Per-request overrides require WALL-OSS-1.0")
            if "left_ee" in state or "right_ee" in state:
                state = form2._state(state, mobile=profile.body != "none")
            obs = dict(
                views={
                    form2.VIEWS.get(key, key): value for key, value in frames.items()
                }
            )
            form2.decode_views(obs)
            views = {
                key: value[:, :, ::-1].copy() for key, value in obs["views"].items()
            }
            raw = self.engine.infer(
                dict(instruction=instruction, state=state, views=views)
            )
            # Desktop prepends measured state. The mobile serializer already drops it.
            start = int(profile.body == "none")
            count = len(raw["follow1_pos"]) - start
            actions = _future(raw, count, start)
            dt = raw.get("row_dt_s")
            source = "follow"
        return PolicyOutput(
            actions,
            count,
            dt,
            profile.name,
            self.robot_type,
            self.control_mode,
            source,
            self.metadata,
            raw,
        )
