"""Bind controller identity and dated per-channel gripper zeros to recorded trajectories."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from .data import END_EFFECTOR, fingerprint

CHANNELS = {
    "follow_left": (0, 9),
    "follow_right": (0, 19),
    "master_left": (1, 9),
    "master_right": (1, 19),
}


def trajectory_digest(follow, master):
    # Rotations are converted to row6d. Positions and grippers survive losslessly.
    cols = [0, 1, 2, 9, 10, 11, 12, 19]
    values = np.column_stack((follow[:, cols], master[:, cols]))
    return digest_columns(values)


def digest_columns(values):
    if values.ndim != 2 or values.shape[1] != 16 or not np.isfinite(values).all():
        raise ValueError("Expected finite dual-arm XYZ and gripper values")
    return hashlib.sha256(values.astype("<f4").tobytes()).hexdigest()


def day(value):
    if len(str(value)) != 8:
        raise ValueError("Expected YYYYMMDD")
    return datetime.strptime(str(value), "%Y%m%d").date()


class GripperTable:
    """WALL-OSS-1.0 subtract mode. Each channel is independently eligible."""

    def __init__(self, table):
        self.excluded = defaultdict(list)
        self.rows = defaultdict(list)
        for w in table.get("excluded_windows", []):
            self.excluded[str(w["robot_id"])].append(
                (day(w["start_date"]), day(w["end_date"]))
            )
        for row in table["rows"]:
            if (
                row.get("embodiment") != "DESKTOP"
                or row.get("end_effector") != END_EFFECTOR
            ):
                continue
            zero = float(row["zero"])
            channel = row.get("channel", "follow") + "_" + row["side"]
            start, end = day(row["start_date"]), day(row["end_date"])
            if channel not in CHANNELS or not np.isfinite(zero) or start > end:
                raise ValueError("Invalid gripper calibration row")
            if abs(zero) < 0.02 or row.get("confidence", "high") not in (
                "medium",
                "high",
            ):
                continue
            self.rows[str(row["robot_id"]), channel].append((start, end, zero))

    def lookup(self, robot, date):
        if any(a <= date <= b for a, b in self.excluded.get(robot, ())):
            return {}
        zeros = {}
        for key in CHANNELS:
            for start, end, zero in self.rows.get((robot, key), ()):
                if start <= date <= end:
                    if key in zeros:
                        raise ValueError(
                            f"Ambiguous gripper zero for {robot} {date} {key}"
                        )
                    zeros[key] = zero
        return zeros


class TrajectoryGripperTable:
    """One explicit follower-only decision per source episode, including raw passthrough."""

    def __init__(self, table):
        if table.get("format") != "trajectory_follow_v1" or "excluded_windows" in table:
            raise ValueError("Expected a trajectory_follow_v1 table")
        self.rows = {}
        for row in table["rows"]:
            key = (row["source"], row["source_episode"])
            if (
                any(not isinstance(k, int) or isinstance(k, bool) or k < 0 for k in key)
                or key in self.rows
            ):
                raise ValueError(f"Invalid or duplicate trajectory key {key}")
            self.rows[key] = row

    def lookup(self, source, episode, metadata):
        key = source, episode
        entry = self.rows.pop(key, None)
        stamp = metadata.get("recorded_at")
        if (
            not isinstance(stamp, str)
            or len(stamp) != 14
            or not stamp.isascii()
            or not stamp.isdigit()
        ):
            raise ValueError(f"Expected recorded_at YYYYMMDDHHMMSS for {key}")
        datetime.strptime(stamp, "%Y%m%d%H%M%S")
        if entry is None or any(
            entry.get(name) != metadata[name]
            for name in ("robot_id", "recorded_at", "trajectory_sha256")
        ):
            raise ValueError(f"Missing or mismatched trajectory calibration for {key}")
        zeros = entry.get("gripper_zeros")
        if not isinstance(zeros, dict):
            raise ValueError(f"Expected explicit gripper_zeros for {key}")
        for channel, zero in zeros.items():
            if (
                channel not in ("follow_left", "follow_right")
                or type(zero) not in (float, int)
                or not np.isfinite(zero)
                or not 0.02 <= abs(zero) <= 1.52
            ):
                raise ValueError(f"Invalid follower gripper zero for {key}: {channel}")
        return zeros


def calibrate(follow, master, zeros):
    """Apply once to fresh aligned arrays, before constructing G, history and labels."""
    for key, zero in zeros.items():
        arm, col = CHANNELS[key]
        x = (follow, master)[arm][:, col]
        np.maximum(x - np.float32(zero), 0, out=x)


def load_conditions(config):
    if "stats_sample_anchors" in config:
        raise ValueError("Remove stats_sample_anchors and prepare a new v2 cache")
    if "dataset" in config:
        from .lerobot import public_conditions

        return None, public_conditions(config["dataset"])
    paths = config["episode_metadata"]
    if not isinstance(paths, list) or len(paths) != len(config["dataset_roots"]):
        raise ValueError("Supply one episode_metadata JSON file per dataset root")
    policy = config.get("gripper_policy", "require_all")
    if policy not in ("require_all", "allow_unmatched", "trajectory_follow"):
        raise ValueError("Unknown gripper_policy")
    table = json.loads(Path(config["gripper_zero_table"]).read_text())
    by_episode = policy == "trajectory_follow"
    if not by_episode and table.get("format") == "trajectory_follow_v1":
        raise ValueError(
            "Trajectory calibration requires gripper_policy=trajectory_follow"
        )
    lookup = TrajectoryGripperTable(table) if by_episode else GripperTable(table)
    sources = []
    digests = []
    for source_id, path in enumerate(paths):
        rows = json.loads(Path(path).read_text())
        digests.append(fingerprint(rows))
        source = {}
        for ep, row in rows.items():
            ctrl = row["ctrl_id"]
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
                raise ValueError(f"Invalid ctrl_id in {path}, episode {ep}")
            if (
                row["end_effector"] != END_EFFECTOR
                or row["gripper_input"] != "raw_radians"
            ):
                raise ValueError("Expected uncorrected dual gripper-G readings")
            robot = row["robot_id"]
            if not isinstance(robot, str) or not robot.strip() or str(int(ep)) != ep:
                raise ValueError("Invalid robot or episode identifier")
            zeros = (
                lookup.lookup(source_id, int(ep), row)
                if by_episode
                else lookup.lookup(robot, day(row["date"]))
            )
            if policy == "require_all" and len(zeros) != len(CHANNELS):
                raise ValueError(
                    f"Incomplete gripper calibration for {robot}, episode {ep}"
                )
            source[int(ep)] = dict(
                ctrl_id=ctrl,
                gripper_zeros=zeros,
                trajectory_sha256=row["trajectory_sha256"],
            )
        sources.append(source)
    if by_episode and lookup.rows:
        raise ValueError("Unexpected extra trajectory calibration rows")
    return sources, {
        **({"train_ids_sha256": table["train_ids_sha256"]} if by_episode else {}),
        "episode_metadata_sha256": digests,
        "gripper_table_sha256": fingerprint(table),
        "gripper_policy": policy,
        "gripper_mode": "subtract_clip_min_0",
    }
