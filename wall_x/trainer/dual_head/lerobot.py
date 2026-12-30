"""Map video-backed LeRobot recordings to the dual-arm Task-B fields."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from wall_x.embodiments import get_embodiment
from wall_x.inference.dual_head._dataset.physical_dynamics.se3 import (
    R_to_row6d,
    euler_zyx_to_R,
)
from wall_x.robot_types import TELETWIN, internal_robot_type, public_robot_type

from .data import CAMERAS, source_frame, validate_rotations

VIEWS = get_embodiment(TELETWIN).views


def check_keys(options, allowed, name):
    if not isinstance(options, dict) or options.keys() - set(allowed):
        raise ValueError(f"Invalid {name} options. Supported keys: {sorted(allowed)}")


def read_config(path, checkpoint_path=None):
    from wall_x.inference.mot2612.bundle import model_directory

    config = yaml.safe_load(Path(path).read_text())
    checkpoint = checkpoint_path or config.get("checkpoint_path")
    if checkpoint:
        config["checkpoint_path"] = str(model_directory(checkpoint))
    return normalize_config(config)


def sampling_options(options=None):
    """Normalize the sampling distribution without rewriting a resume contract."""
    options = {} if options is None else options
    check_keys(
        options,
        {
            "horizons",
            "horizon_probs",
            "hist_lens",
            "hist_probs",
            "rtc_prob",
            "rtc_max_delay",
            "row_pin_prob",
        },
        "sampling",
    )

    def probability(p):
        return isinstance(p, (int, float)) and not isinstance(p, bool) and 0 <= p <= 1

    rtc = options.get("rtc_prob", 0.0)
    if not probability(rtc):
        raise ValueError("sampling.rtc_prob must be in [0, 1]")
    pin = options.get("row_pin_prob", 0.7)
    delay = options.get("rtc_max_delay", 5)
    if not probability(pin):
        raise ValueError("sampling.row_pin_prob must be in [0, 1]")
    if isinstance(delay, bool) or not isinstance(delay, int) or not 1 <= delay <= 7:
        raise ValueError(
            "sampling.rtc_max_delay must be an integer in [1, 7] including the anchor"
        )
    result = dict(rtc_prob=rtc, row_pin_prob=pin, rtc_max_delay=delay)
    for lengths, probs, default, low, high in (
        ("horizons", "horizon_probs", (8, 16, 32), 2, 32),
        ("hist_lens", "hist_probs", (0, 2, 4), 0, 4),
    ):
        values = options.get(lengths, default)
        if (
            not isinstance(values, (list, tuple))
            or not values
            or any(
                isinstance(n, bool) or not isinstance(n, int) or not low <= n <= high
                for n in values
            )
            or sorted(set(values)) != list(values)
        ):
            raise ValueError(
                f"sampling.{lengths} must increase strictly within [{low}, {high}]"
            )
        weights = options.get(probs)
        if probs not in options:
            weights = (
                (0.35, 0.25, 0.40)
                if lengths == "hist_lens" and tuple(values) == default
                else (1 / len(values),) * len(values)
            )
        if (
            not isinstance(weights, (list, tuple))
            or len(weights) != len(values)
            or not all(map(probability, weights))
            or not np.isclose(sum(weights), 1, rtol=0, atol=1e-9)
        ):
            raise ValueError(f"sampling.{probs} must match {lengths} and sum to one")
        active = [(v, w) for v, w in zip(values, weights) if w > 0]
        result[lengths], result[probs] = map(tuple, zip(*active))
    return result


def normalize_config(config):
    """Resolve public options to the worker contract without changing the input."""
    cfg = dict(config)
    sampling_options(cfg.get("sampling"))
    if not isinstance(cfg.get("cpu_offload", False), bool):
        raise ValueError("cpu_offload must be a boolean")
    keep = cfg.get("keep_last_checkpoints")
    if keep is not None and (
        isinstance(keep, bool) or not isinstance(keep, int) or keep < 1
    ):
        raise ValueError("keep_last_checkpoints must be a positive integer or null")
    for key in (
        "gradient_checkpointing",
        "foreach",
        "sync_each_micro_step",
        "auto_export_final",
        "export_every_save",
    ):
        if key in cfg and not isinstance(cfg[key], bool):
            raise ValueError(f"{key} must be a boolean")
    micro = cfg.get("micro_batch_size", 1)
    if (
        isinstance(micro, bool)
        or not isinstance(micro, int)
        or micro not in (1, 2, 4, 8)
    ):
        raise ValueError("micro_batch_size must be 1, 2, 4 or 8")
    if "dataset" not in cfg:
        return cfg
    conflicts = {
        "dataset_roots",
        "episode_metadata",
        "gripper_policy",
        "gripper_zero_table",
        "data_cache",
        "stats_sample_anchors",
    } & cfg.keys()
    if conflicts:
        raise ValueError(f"Do not mix dataset with legacy options: {sorted(conflicts)}")
    data = cfg["dataset"]
    check_keys(
        data,
        (
            "root",
            "roots",
            "repo_id",
            "revision",
            "local_files_only",
            "embodiment",
            "fps",
            "state",
            "action",
            "cameras",
            "alignment",
            "controller",
            "gripper_calibration",
            "cache",
            "instruction",
        ),
        "dataset",
    )
    for key in ("repo_id", "revision"):
        if key in data and not (isinstance(data[key], str) and data[key].strip()):
            raise ValueError(f"Expected a nonempty dataset.{key}")
    if not isinstance(data.get("local_files_only", False), bool):
        raise ValueError("dataset.local_files_only must be boolean")
    if "root" in data and "roots" in data:
        raise ValueError("Provide only one of dataset.root or dataset.roots")
    roots = [data["root"]] if "root" in data else data.get("roots")
    if roots is None and "repo_id" not in data:
        raise ValueError("Provide dataset.root, dataset.roots or dataset.repo_id")
    if ("root" in data or "roots" in data) and (
        not isinstance(roots, list)
        or not roots
        or not all(isinstance(x, str) and x.strip() for x in roots)
    ):
        raise ValueError("Expected nonempty LeRobot paths")
    # Keep stored recipes, cache fingerprints and DCP equality stable, including
    # legacy configs where the default embodiment key was absent.
    robot = internal_robot_type(data.get("embodiment", TELETWIN))
    if "embodiment" in data:
        cfg["dataset"] = dict(data, embodiment=robot)
    if "instruction" in data and not (
        isinstance(data["instruction"], str) and data["instruction"].strip()
    ):
        raise ValueError("Expected a nonempty instruction")
    cache = data.get("cache", {})
    check_keys(cache, ("directory", "auto_prepare", "enabled"), "cache")
    if cache.get("enabled", True) is not True:
        raise ValueError("Training requires a prepared cache")
    if not isinstance(cache.get("auto_prepare", True), bool):
        raise ValueError("auto_prepare must be a boolean")
    if "directory" in cache and not (
        isinstance(cache["directory"], str) and cache["directory"].strip()
    ):
        raise ValueError("Invalid cache directory")
    cfg["dataset_roots"] = roots or []
    profile = get_embodiment(robot)
    cfg.setdefault("prompt_robot_id", profile.default_robot_id)
    if (profile.body != "none" or robot == "libero_panda") and str(
        cfg["prompt_robot_id"]
    ) != profile.default_robot_id:
        raise ValueError(
            f"{profile.robot_type} requires prompt_robot_id {profile.default_robot_id}"
        )
    return cfg


def training_recipe(config):
    """Remove derived fields so the saved recipe can be passed to the launcher."""
    recipe = dict(config)
    if "dataset" in recipe:
        recipe.pop("dataset_roots", None)
        recipe.pop("data_cache", None)
        if "embodiment" in recipe["dataset"]:
            data = recipe["dataset"]
            recipe["dataset"] = dict(
                data, embodiment=public_robot_type(data["embodiment"])
            )
    return recipe


def public_conditions(data):
    controller = data.get("controller", {})
    check_keys(controller, ("ctrl_id",), "controller")
    ctrl = controller.get("ctrl_id", 0)
    if (
        not isinstance(ctrl, int)
        or isinstance(ctrl, bool)
        or ctrl
        not in (
            0,
            1,
            2,
        )
    ):
        raise ValueError("ctrl_id must be 0, 1 or 2")
    calibration = data.get("gripper_calibration", {})
    check_keys(calibration, ("enabled", "offsets"), "gripper_calibration")
    enabled = calibration.get("enabled", False)
    offsets = calibration.get("offsets", {})
    check_keys(offsets, ("left", "right"), "offsets")
    if not isinstance(enabled, bool) or enabled != bool(offsets):
        raise ValueError("Provide offsets only with enabled: true")
    for z in offsets.values():
        if type(z) not in (int, float) or not 0 < abs(z) <= 1.52:
            raise ValueError("Expected nonzero signed follower offsets in radians")
    # Include every semantic option in both preparation and training checks.
    return dict(
        gripper_policy="fixed_follow" if enabled else "disabled",
        ctrl_id=ctrl,
        gripper_zeros={"follow_" + k: v for k, v in offsets.items()},
        mapping={k: v for k, v in data.items() if k not in ("root", "roots", "cache")},
    )


class Vector:
    """Resolve names or indices once per source. Input is absolute EEF pose + grip."""

    def __init__(self, info, options, default, *, body=False):
        check_keys(options, ("key", "columns", "rotation", "gripper_scale"), default)
        self.key = options.get("key", default)
        feature = info["features"].get(self.key, {})
        shape = feature.get("shape", [])
        if len(shape) != 1 or not isinstance(shape[0], int):
            raise ValueError(f"Expected a vector feature for {self.key}")
        self.width = shape[0]
        # Infer only from the width of the selected absolute arm vector.
        columns = options.get("columns", list(range(self.width)))
        width = len(columns) if isinstance(columns, list) else 0
        self.rotation = options.get(
            "rotation", "rpy" if width == (20 if body else 14) else "row6d"
        )
        if self.rotation not in ("row6d", "rpy"):
            raise ValueError("Expected row6d or rpy (roll, pitch, yaw in radians)")
        size = 20 if self.rotation == "row6d" else 14
        self.body = body
        if body:
            size += 6
        if not isinstance(columns, list) or len(columns) != size:
            raise ValueError(
                f"{self.key} needs {size} mapped columns for {self.rotation}"
            )
        names = feature.get("names")
        self.indices = []
        for col in columns:
            if (
                isinstance(col, str)
                and isinstance(names, list)
                and names.count(col) == 1
            ):
                col = names.index(col)
            if (
                not isinstance(col, int)
                or isinstance(col, bool)
                or not 0 <= col < self.width
                or col in self.indices
            ):
                raise ValueError(f"Unknown or repeated {self.key} column {col!r}")
            self.indices.append(col)
        scale = options.get("gripper_scale", 1.0)
        if type(scale) not in (int, float) or not np.isfinite(scale) or scale <= 0:
            raise ValueError("gripper_scale must be a positive radians conversion")
        self.scale = scale

    def convert(self, x):
        out = x[:, self.indices].astype(np.float32)
        if not np.isfinite(out).all():
            raise ValueError(f"Nonfinite active channel in {self.key}")
        if self.rotation == "rpy":
            parts = []
            for arm in np.split(out[:, :14], 2, axis=1):
                parts.extend(
                    [arm[:, :3], R_to_row6d(euler_zyx_to_R(arm[:, 3:6])), arm[:, 6:]]
                )
            if self.body:
                parts.append(out[:, 14:])
            out = np.column_stack(parts).astype(np.float32)
        out[:, [9, 19]] *= self.scale
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite converted pose or gripper")
        validate_rotations(out)
        if self.body:
            from wall_x.inference.dual_head._dataset.physical_dynamics.tail import (
                DEFAULT_TAIL_CFG,
                clean_tail,
            )

            # Every row can be a prompt anchor. Do not substitute zeros for
            # invalid odometry or sentinel head angles in the observation.
            _, valid = clean_tail(
                dict(velocity=out[:, 20:23], height=out[:, 23], head=out[:, 24:]),
                len(out),
                DEFAULT_TAIL_CFG,
            )
            if not valid.all():
                raise ValueError(
                    f"Invalid quanta_x1_pro body state at aligned row {np.where(~valid)[0][0]}"
                )
        return out


class Layout:
    def __init__(self, info, data):
        profile = get_embodiment(data.get("embodiment", TELETWIN))
        self.panda = profile.robot_type == "libero_panda"
        if self.panda:
            from types import SimpleNamespace

            if any(
                k in data
                for k in (
                    "state",
                    "action",
                    "alignment",
                    "gripper_calibration",
                    "controller",
                )
            ):
                raise ValueError("LIBERO has fixed EE state and OSC action semantics")
            self.state = SimpleNamespace(key="observation.state", width=8)
            self.action = SimpleNamespace(key="action", width=7)
            self.fps = float(info["fps"])
            if self.fps not in (10, 20) or float(data.get("fps", self.fps)) != self.fps:
                raise ValueError("Expected LIBERO video clock of 10 or 20 Hz")
            self.offset = 0
            self.instruction = data.get("instruction")
            cameras = data.get("cameras", {})
            check_keys(cameras, profile.views, "cameras")
            self.cameras = {
                "faceImg": cameras.get("front", "observation.images.image"),
                "rightImg": cameras.get("right_wrist", "observation.images.image2"),
            }
            if len(set(self.cameras.values())) != 2 or any(
                info["features"][k]["dtype"] != "video" for k in self.cameras.values()
            ):
                raise ValueError("Expected two distinct LIBERO videos")
            return
        self.state = Vector(
            info,
            data.get("state", {}),
            "observation.state",
            body=profile.body != "none",
        )
        self.action = Vector(info, data.get("action", {}), "action")
        if self.state.key == self.action.key:
            raise ValueError("Task B requires separate state and command features")
        cameras = data.get("cameras", {})
        check_keys(cameras, profile.views, "cameras")
        slots = dict(zip(VIEWS, CAMERAS, strict=True))
        check_keys(dict.fromkeys(profile.views), slots, "view names")
        self.cameras = {
            slots[view]: cameras.get(view, f"observation.images.{view}")
            for view in profile.views
        }
        if (
            not all(isinstance(k, str) and k for k in self.cameras.values())
            or len(set(self.cameras.values())) != len(profile.views)
            or any(
                info["features"].get(k, {}).get("dtype") != "video"
                for k in self.cameras.values()
            )
        ):
            raise ValueError(
                "Expected distinct LeRobot video features for the selected embodiment"
            )
        self.fps = float(info["fps"])
        if (
            not np.isfinite(self.fps)
            or self.fps < 20
            or float(data.get("fps", self.fps)) != self.fps
        ):
            raise ValueError("Verify dataset.fps against info.json (at least 20 Hz)")
        align = data.get("alignment", {"action_offset": 0})
        check_keys(align, ("action_offset", "resample_to_20hz"), "alignment")
        self.offset = align.get("action_offset")
        if not isinstance(self.offset, int) or isinstance(self.offset, bool):
            raise ValueError("Specify integer alignment.action_offset in source frames")
        if self.fps != 20 and align.get("resample_to_20hz") is not True:
            raise ValueError("Faster sources require explicit resample_to_20hz: true")

    def align(self, states, actions, times):
        if not np.isfinite(times).all() or not np.allclose(
            np.diff(times), 1 / self.fps, atol=3e-4, rtol=0
        ):
            raise ValueError("Non-contiguous LeRobot timestamps")
        if self.panda:
            from wall_x.embodiments.libero import align

            return align(states, actions)
        # action[i] represents the command at observation time i + offset.
        first = max(self.offset, 0)
        length = len(times) - abs(self.offset)
        if length < 9:
            raise ValueError("Too few aligned frames")
        grid = np.arange(int(np.floor((length - 1) * 20 / self.fps)) + 1)
        obs = source_frame(grid, self.fps, first)
        if len(obs) < 9:
            raise ValueError("Need at least nine aligned frames at 20 Hz")
        return self.state.convert(states[obs]), self.action.convert(
            actions[obs - self.offset]
        )


def vectors(column, width):
    arr = column.combine_chunks()
    if arr.null_count:
        raise ValueError("Null state or action vector")
    if pa.types.is_fixed_size_list(arr.type):
        valid = arr.type.list_size == width
    elif pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type):
        valid = np.all(np.diff(arr.offsets.to_numpy()) == width)
    else:
        valid = False
    if not valid:
        raise ValueError(f"Expected fixed-width vectors of length {width}")
    return arr.flatten().to_numpy(zero_copy_only=False).reshape(-1, width)


def episode_metadata(root, info, instruction):
    """Normalize video-backed v2.1 indices to the shared v3 episode fields."""
    if info["codebase_version"] == "v2.1":

        def records(name):
            with (root / "meta" / (name + ".jsonl")).open() as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)

        rows = records("episodes")
        tasks = [] if instruction else records("tasks")
    elif info["codebase_version"] == "v3.0":
        rows = (
            r
            for path in sorted((root / "meta/episodes").rglob("*.parquet"))
            for r in pq.read_table(path).to_pylist()
        )
        tasks = (
            []
            if instruction
            else pq.read_table(root / "meta/tasks.parquet").to_pylist()
        )
    else:
        raise ValueError("Expected LeRobot v2.1 or v3.0")
    metadata = {}
    for row in rows:
        ep = int(row["episode_index"])
        if ep in metadata or ep < 0:
            raise ValueError(f"Duplicate or invalid episode {ep}")
        metadata[ep] = row
    labels = {}
    for row in tasks:
        idx = int(row["task_index"])
        label = row.get("task", row.get("__index_level_0__"))
        if idx in labels or not isinstance(label, str) or not label.strip():
            raise ValueError(f"Invalid task {idx}")
        labels[idx] = label
    return metadata, labels


def file_path(info, meta, key=None):
    template = info["video_path" if key else "data_path"]
    if info["codebase_version"] == "v2.1":
        ep = int(meta["episode_index"])
        return template.format(
            episode_index=ep,
            episode_chunk=ep // int(info["chunks_size"]),
            video_key=key,
        )
    prefix = f"videos/{key}" if key else "data"
    return template.format(
        chunk_index=meta[prefix + "/chunk_index"],
        file_index=meta[prefix + "/file_index"],
        video_key=key,
    )


def video_index(root, info, meta, cameras):
    videos = {}
    for camera, key in cameras.items():
        path = root / file_path(info, meta, key)
        if not path.is_file():
            raise FileNotFoundError(f"Missing video or broken symlink: {path}")
        start = (
            0.0
            if info["codebase_version"] == "v2.1"
            else float(meta[f"videos/{key}/from_timestamp"])
        )
        if not np.isfinite(start) or start < 0:
            raise ValueError(f"Invalid start time for {path}")
        videos[camera] = {"path": str(path), "start": start}
    return videos
