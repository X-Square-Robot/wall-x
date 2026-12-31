"""Create portable per-episode metadata from an indexed recording manifest."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from wall_x.inference.dual_head._dataset.physical_dynamics.fetch import (
    episode_controller,
)

from .conditions import digest_columns
from .data import END_EFFECTOR


def recording(row):
    """Read raw, uncorrected action sidecars. The converter drops both boundary rows after alignment."""
    episode = Path(row["source"])
    meta = json.loads((episode / (episode.name + ".npy.meta.json")).read_text())
    raw = np.load(episode / (episode.name + ".npy"), allow_pickle=False)
    columns = {x["raw_key"]: slice(x["start"], x["end"]) for x in meta["columns"]}
    values = np.column_stack(
        [
            raw[1:-1, columns[f"{role}_{side}_{field}"]]
            for role in ("follow", "master")
            for side in ("left", "right")
            for field in ("position", "gripper")
        ]
    )
    if row["end_effector"] != END_EFFECTOR:
        raise ValueError(f"Unsupported end effector in {episode}")
    return str(row["episode_index"]), {
        "robot_id": row["robot_id"],
        **({"recorded_at": row["recorded_at"]} if "recorded_at" in row else {}),
        "date": row["date"],
        "end_effector": row["end_effector"],
        "gripper_input": "raw_radians",
        "ctrl_id": episode_controller(str(episode)),
        "trajectory_sha256": digest_columns(values),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    recordings = json.loads(args.recordings.read_text())
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = dict(pool.map(recording, recordings))
    if not rows or len(rows) != len(recordings):
        raise ValueError("Expected unique episode indices and nonempty recordings")
    with args.output.open("x") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
