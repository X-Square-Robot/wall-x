"""Read prepared dual-arm episodes without loading an entire dataset into RAM."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import av
import numpy as np

from wall_x.embodiments import get_embodiment
from wall_x.inference.dual_head._dataset.physical_dynamics.se3 import row6d_to_R
from wall_x.robot_types import internal_robot_type, public_robot_type

CAMERAS = ("faceImg", "leftImg", "rightImg")
EMBODIMENT, END_EFFECTOR = get_embodiment("teletwin_desktop").scope
CACHE_VERSION = 2
# Measured vx, vy, wz, lift, yaw, pitch. EX001 has no lateral drive.
EX001_BODY_MASK = get_embodiment("quanta_x1_pro").dof_mask[20:]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_frame(index, fps, first):
    """Nearest source frame on the 20 Hz training grid, rounding ties forward."""
    return first + np.floor(index * fps / 20 + 0.5).astype(np.int64)


def align_episode(states, actions, timestamps):
    """Undo the converter's action[t] = raw_master[t+1] storage convention.

    Result row k contains raw_follow[k+1] and raw_master[k+1]. Its observation
    image is stored frame k+1. No synthetic master label or extrapolation is used.
    The unavailable first master and final follower are excluded.
    """
    states = np.asarray(states, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    timestamps = np.asarray(timestamps)
    if states.shape != actions.shape or states.ndim != 2 or states.shape[1] != 26:
        raise ValueError("Expected equally sized [T,26] state/action arrays")
    if len(states) < 10 or len(timestamps) != len(states):
        raise ValueError("Episode is too short or has inconsistent timestamps")
    if not np.isfinite(states[:, :20]).all() or not np.isfinite(actions[:, :20]).all():
        raise ValueError("Non-finite active dual-arm fields")
    if not (states[:, 20:] == 0).all() or not np.isnan(actions[:, 20:]).all():
        raise ValueError("Expected inactive tail: zero state and NaN action")
    if not np.allclose(np.diff(timestamps), 0.05, atol=3e-4, rtol=0):
        raise ValueError("Expected contiguous 20 Hz observations")
    follow, master = states[1:, :20].copy(), actions[:-1, :20].copy()
    for values in (follow, master):
        validate_rotations(values)
    return follow, master


def validate_rotations(values):
    for start in (3, 13):
        _, valid = row6d_to_R(values[:, start : start + 6])
        if not valid.all():
            raise ValueError("Invalid row-major 6D rotation")


def to_arms(follow, master):
    """Convert aligned physical values to the reference PD codec interface."""
    arms = {}
    for side, offset in (("left", 0), ("right", 10)):
        arms[side] = {
            "pS": follow[:, offset : offset + 3],
            "RS": row6d_to_R(follow[:, offset + 3 : offset + 9])[0],
            "gS": follow[:, offset + 9],
            "pM": master[:, offset : offset + 3],
            "RM": row6d_to_R(master[:, offset + 3 : offset + 9])[0],
            "gM": master[:, offset + 9],
        }
    arms["_master_ok"] = np.ones((len(follow), 4), dtype=bool)
    if follow.shape[1] == 26:
        arms["tail"] = dict(
            val=follow[:, 20:],
            ok=np.broadcast_to(EX001_BODY_MASK, (len(follow), 6)),
        )
    return arms


class PreparedEpisodes:
    """Small manifest plus bounded episode cache; source videos stay read-only."""

    def __init__(self, cache_dir, *, require_complete=True):
        self.root = Path(cache_dir)
        if require_complete and not (self.root / "_SUCCESS").is_file():
            raise ValueError("Data cache is incomplete; run the prepare entry point")
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest["version"] != CACHE_VERSION:
            raise ValueError("Unsupported data cache version")
        self.episodes = self.manifest["episodes"]
        self.fingerprint = self.manifest["fingerprint"]
        if (
            fingerprint(self.manifest["signature"]) != self.fingerprint
            or fingerprint(self.episodes) != self.manifest["episodes_sha256"]
        ):
            raise ValueError("Cache manifest integrity check failed")
        signature = self.manifest["signature"]
        mapping = signature.get("conditioning", {}).get("mapping", {})
        self.robot_type = internal_robot_type(mapping.get("embodiment", "desktop"))
        expected_tail = {
            "libero_panda": "masked",
            "desktop": "masked",
            "ex001": "ex001_state_v1",
        }
        if (
            self.robot_type not in expected_tail
            or signature.get("tail", "masked") != expected_tail[self.robot_type]
        ):
            raise ValueError("Inconsistent cache embodiment and body layout")
        self.train_ids = [
            i for i, ep in enumerate(self.episodes) if ep["split"] == "train"
        ]
        self.val_ids = [
            i for i, ep in enumerate(self.episodes) if ep["split"] == "validation"
        ]
        self.fps = 20.0

    @lru_cache(maxsize=8)
    def arrays(self, index):
        with np.load(
            self.root / self.episodes[index]["array_file"], allow_pickle=False
        ) as z:
            follow, master = z["follow"], z["master"]
        width = 26 if self.robot_type == "ex001" else 20
        if follow.shape != (len(follow), width) or master.shape != (len(follow), 20):
            raise ValueError(
                f"Unexpected {public_robot_type(self.robot_type)} cache shapes for episode {index}"
            )
        return follow, master

    def arms(self, index):
        return to_arms(*self.arrays(index))

    def image(self, episode, aligned_frame, camera):
        info = self.episodes[episode]["videos"][camera]
        # Legacy conversions drop observation 0. Mapped data may start at frame 0.
        ep = self.episodes[episode]
        fps = ep.get("source_fps", self.fps)
        frame = int(source_frame(aligned_frame, fps, ep.get("image_offset", 1)))
        if self.robot_type == "libero_panda":
            frame = aligned_frame
        stamp = info["start"] + frame / fps
        with av.open(info["path"]) as container:
            stream = container.streams.video[0]
            stream.thread_count = 2
            container.seek(int(stamp / stream.time_base), stream=stream, backward=True)
            best, error = None, float("inf")
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                actual = float(frame.pts * stream.time_base)
                if abs(actual - stamp) < error:
                    best, error = frame, abs(actual - stamp)
                if actual >= stamp:
                    break
            if best is None or error > 0.5 / fps + 1e-4:
                raise ValueError(
                    f"Video alignment failed: episode={episode}, camera={camera}"
                )
            return best.to_image()
