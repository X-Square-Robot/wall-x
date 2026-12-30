"""Prepare aligned dual-arm training data once before starting distributed workers."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from wall_x.inference.dual_head._dataset.physical_dynamics.fetch import MODEL_DT_SEC
from wall_x.inference.dual_head.bundle import sha256

from .cache import resolve_cache
from .conditions import CHANNELS, calibrate, load_conditions, trajectory_digest
from .data import CACHE_VERSION, CAMERAS, align_episode, fingerprint
from .lerobot import (
    Layout,
    episode_metadata,
    file_path,
    normalize_config,
    read_config,
    vectors,
    video_index,
)
from .normalization import load_normalizer, snapshot

LOG = logging.getLogger(__name__)


@dataclass
class Source:
    root: Path
    info: dict
    metadata: dict
    tasks: dict
    train: set
    files: list
    signature: dict
    layout: Layout | None
    videos: dict


def read_source(root, fraction, seed, data=None):
    root = Path(root).resolve()
    info = json.loads((root / "meta/info.json").read_text())
    if data is None:
        if info["codebase_version"] != "v3.0" or float(info["fps"]) != 20:
            raise ValueError(f"{root}: expected LeRobot v3 at 20 Hz")
        for key, prefix in (("observation.state", "follow"), ("action", "master")):
            feature = info["features"][key]
            names = feature["names"]
            if feature["shape"] != [26] or not (
                names[0] == f"{prefix}_left_ee_cartesian_pos_x"
                and names[10] == f"{prefix}_right_ee_cartesian_pos_x"
                and names[9] == f"{prefix}_left_gripper"
                and names[19] == f"{prefix}_right_gripper"
            ):
                raise ValueError(f"{root}: unsupported {key} layout")
    layout = Layout(info, data) if data is not None else None
    metadata, tasks = episode_metadata(root, info, (data or {}).get("instruction"))
    if len(metadata) != info["total_episodes"]:
        raise ValueError(f"{root}: incomplete episode index")
    ids = np.array(sorted(metadata))
    np.random.default_rng(seed).shuffle(ids)
    cut = int(len(ids) * fraction)
    if not 0 < cut < len(ids):
        raise ValueError("Each source needs nonempty train and validation splits")
    train = set(ids[:cut].tolist())
    files = sorted({file_path(info, m) for m in metadata.values()})
    if layout and layout.panda and info["codebase_version"] == "v3.0":
        # Re-sharded releases can retain stale data/file_index entries. Resolve
        # actual parquet shards, retaining the full per-episode checks below.
        files = [
            p.relative_to(root).as_posix()
            for p in sorted((root / "data").glob("*/*.parquet"))
        ]
    signature = {
        "root": str(root),
        "info": info,
        "train_ids": sorted(train),
        "files": [
            {
                "path": rel,
                "bytes": (root / rel).stat().st_size,
                "mtime_ns": (root / rel).stat().st_mtime_ns,
            }
            for rel in files
        ],
    }
    cameras = (
        layout.cameras
        if layout
        else {cam: f"observation.images.{cam}" for cam in CAMERAS}
    )
    videos = {ep: video_index(root, info, m, cameras) for ep, m in metadata.items()}
    if layout:
        # Include instruction text, video offsets, file versions and episode routing.
        paths = {Path(v["path"]) for entry in videos.values() for v in entry.values()}
        index = {
            ep: (m["length"], file_path(info, m), videos[ep])
            for ep, m in metadata.items()
        }
        video_files = [
            (str(path), path.stat().st_size, path.stat().st_mtime_ns)
            for path in sorted(paths)
        ]
        signature["index_sha256"] = fingerprint([index, tasks, video_files])
    return Source(root, info, metadata, tasks, train, files, signature, layout, videos)


def read_episodes(source, instruction):
    layout = source.layout
    state, action = (
        ("observation.state", "action")
        if not layout
        else (layout.state.key, layout.action.key)
    )
    seen = set()
    columns = [state, action, "timestamp", "episode_index", "frame_index"]
    if not instruction:
        columns.append("task_index")
    for rel in source.files:
        table = pq.read_table(source.root / rel, columns=columns)
        states = vectors(table[state], layout.state.width if layout else 26)
        actions = vectors(table[action], layout.action.width if layout else 26)
        ep_ids = table["episode_index"].to_numpy()
        frame_ids = table["frame_index"].to_numpy()
        stamps = table["timestamp"].to_numpy()
        task_ids = None if instruction else table["task_index"].to_numpy()
        for ep, start, count in zip(
            *np.unique(ep_ids, return_index=True, return_counts=True)
        ):
            ep, start, count = int(ep), int(start), int(count)
            rows = slice(start, start + count)
            if ep in seen or not (ep_ids[rows] == ep).all():
                raise ValueError(f"Noncontiguous or split episode {ep}")
            seen.add(ep)
            meta = source.metadata[ep]
            if (
                (not (layout and layout.panda) and file_path(source.info, meta) != rel)
                or count != int(meta["length"])
                or not np.array_equal(frame_ids[rows], np.arange(count))
            ):
                raise ValueError(f"Episode length/file/frame mismatch: {ep}")
            task = instruction
            if not task:
                if len(np.unique(task_ids[rows])) != 1:
                    raise ValueError(f"Multiple instructions in episode {ep}")
                task = source.tasks[int(task_ids[start])]
            align = layout.align if layout else align_episode
            follow, master = align(states[rows], actions[rows], stamps[rows])
            yield ep, task, follow, master
        LOG.info("Prepared %s episodes=%d", rel, len(seen))
    if seen != set(source.metadata):
        raise ValueError(f"Missing episodes for {source.root}")


def write_cache(cache, sources, conditions, signature, digest, stats):
    (cache / "episodes").mkdir()
    episodes = []
    context = signature["conditioning"]
    for idx, source in enumerate(sources):
        for ep, task, follow, master in read_episodes(
            source, context.get("mapping", {}).get("instruction")
        ):
            sha = trajectory_digest(follow, master)
            if source.layout:
                condition = dict(
                    ctrl_id=context["ctrl_id"],
                    gripper_zeros=context["gripper_zeros"],
                    trajectory_sha256=sha,
                    source_fps=source.layout.fps,
                    image_offset=max(source.layout.offset, 0),
                )
            else:
                condition = conditions[idx][ep]
                if sha != condition["trajectory_sha256"]:
                    raise ValueError(f"Wrong trajectory metadata for {idx}/{ep}")
            calibrate(follow, master, condition["gripper_zeros"])
            array_file = f"episodes/{idx:02d}_{ep:06d}.npz"
            np.savez(cache / array_file, follow=follow, master=master)
            if source.layout:
                condition["array_sha256"] = sha256(cache / array_file)
            episodes.append(
                {
                    **condition,
                    "source": idx,
                    "source_episode": ep,
                    "length": len(follow),
                    "array_file": array_file,
                    "instruction": task,
                    "split": "train" if ep in source.train else "validation",
                    "videos": source.videos[ep],
                }
            )
    episodes.sort(key=lambda x: (x["source"], x["source_episode"]))
    manifest = {
        "version": CACHE_VERSION,
        "fingerprint": digest,
        "signature": signature,
        "episodes": episodes,
        "episodes_sha256": fingerprint(episodes),
    }
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (cache / "pd_stats.json").write_text(json.dumps(stats, allow_nan=False) + "\n")
    (cache / "_SUCCESS").write_text("complete\n")


def resume_statistics(resume_from, stats):
    """Preserve the original cache key only for a matching, intact run snapshot."""
    if not resume_from:
        return stats
    step = Path(resume_from)
    path = step.parent / "pd_stats.json"
    if not path.is_file():
        return stats
    from .normalization import same_scales

    saved = json.loads(path.read_text())
    contract = json.loads((step / "trainer.json").read_text())["contract"]
    if not same_scales(stats, saved) or sha256(path) != contract["stats_sha256"]:
        raise ValueError("Incompatible resume statistics")
    return saved


def prepare(config, *, automatic=False, resume_from=None):
    if "dataset_roots" not in config:
        config = normalize_config(config)
    if not config["dataset_roots"] and config.get("dataset", {}).get("repo_id"):
        # Only the preparation writer resolves remote data. Other ranks reuse
        # the absolute snapshot paths in the verified cache manifest.
        from huggingface_hub import snapshot_download

        data = config["dataset"]
        path = snapshot_download(
            repo_id=data["repo_id"],
            repo_type="dataset",
            revision=data.get("revision"),
            local_files_only=data.get("local_files_only", False),
        )
        config = dict(config, dataset_roots=[path])
    roots = [str(Path(p).resolve()) for p in config["dataset_roots"]]
    if not roots or len(set(roots)) != len(roots):
        raise ValueError("Expected unique dataset roots")
    fraction = float(config.get("train_fraction", 0.95))
    if not 0 < fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    seed = int(config.get("seed", 42))
    if resume_from and "seed" not in config:
        previous = Path(resume_from).parent / "data_manifest.json"
        if previous.is_file():
            seed = int(json.loads(previous.read_text())["signature"]["seed"])
    robot = config.get("dataset", {}).get("embodiment", "desktop")
    if (
        robot == "ex001"
        and not (Path(config["checkpoint_path"]) / "mot.json").is_file()
    ):
        raise ValueError("quanta_x1_pro training requires the WALL-OSS-1.0 package")
    conditions, conditioning = load_conditions(config)
    sources = [
        read_source(root, fraction, seed + i, config.get("dataset"))
        for i, root in enumerate(roots)
    ]
    if conditions is not None:
        for source, records in zip(sources, conditions, strict=True):
            if set(source.metadata) != set(records):
                raise ValueError(f"Episode metadata coverage mismatch: {source.root}")
    if "train_ids_sha256" in conditioning:
        train_ids = [s.signature["train_ids"] for s in sources]
        if fingerprint(train_ids) != conditioning["train_ids_sha256"]:
            raise ValueError("Training split differs from trajectory calibration")
    if robot == "libero_panda":
        from wall_x.trainer.mot2612.panda import training_base

        config = dict(config, checkpoint_path=training_base(config, sources))
    stats = resume_statistics(
        resume_from,
        snapshot(
            load_normalizer(
                config["checkpoint_path"],
                config.get("dataset", {}).get("embodiment", "desktop"),
            )
        ),
    )
    signature = {
        "version": CACHE_VERSION,
        "sources": [s.signature for s in sources],
        "alignment": (
            f"mapped_{robot}_v1"
            if "dataset" in config
            else "follow=state[1:], master=action[:-1], image_frame=aligned_frame+1"
        ),
        "rotation": "row6d",
        "conditioning": conditioning,
        "observation_hz": 20,
        "model_dt_sec": 0.05 if robot == "libero_panda" else MODEL_DT_SEC,
        "normalizer_sha256": fingerprint(stats),
        "tail": "ex001_state_v1" if robot == "ex001" else "masked",
        "seed": seed,
        "train_fraction": fraction,
    }
    digest = fingerprint(signature)

    def build(path):
        write_cache(path, sources, conditions, signature, digest, stats)

    data = resolve_cache(config, digest, stats, build, automatic=automatic)
    report_conditions(data.episodes, conditioning["gripper_policy"])
    LOG.info(
        "CACHE_READY %s episodes=%d train=%d validation=%d",
        data.root,
        len(data.episodes),
        len(data.train_ids),
        len(data.val_ids),
    )
    return data


def report_conditions(episodes, policy):
    counts = {k: sum(ep["ctrl_id"] == k for ep in episodes) for k in (0, 1, 2)}
    hits = {k: sum(k in ep["gripper_zeros"] for ep in episodes) for k in CHANNELS}
    LOG.info("Episodes per controller %s, calibrated channels %s", counts, hits)
    if counts[0]:
        LOG.warning("%d episodes have unknown controller identity", counts[0])
    if policy == "trajectory_follow":
        corrected = sum(bool(ep["gripper_zeros"]) for ep in episodes)
        LOG.info(
            "Trajectory calibration: %d corrected, %d unchanged, all master commands raw",
            corrected,
            len(episodes) - corrected,
        )
    elif policy in ("require_all", "allow_unmatched") and min(hits.values()) < len(
        episodes
    ):
        LOG.warning("Unmatched gripper channels retain raw radians")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    prepare(read_config(args.config))


if __name__ == "__main__":
    main()
