#!/usr/bin/env python3
"""Write two tiny synchronized LeRobot v2.1 episodes and a two-step smoke recipe."""

import argparse
import json
from pathlib import Path

FPS, LENGTH, SIZE = 20, 48, 224
TASK = "Move the orange ball."
CAMERAS = {
    view: "observation.images." + view
    for view in ("front", "left_wrist", "right_wrist")
}
DATA = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def video(path, view, episode):
    import av
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    y, x = np.ogrid[:SIZE, :SIZE]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=FPS)
        stream.width = stream.height = SIZE
        stream.pix_fmt = "yuv420p"
        for frame in range(LENGTH):
            image = np.full((SIZE, SIZE, 3), 60 + 20 * view, np.uint8)
            image[
                (x - 50 - 2 * frame) ** 2 + (y - 90 - 20 * episode) ** 2 < 25**2
            ] = [255, 140, 20]
            container.mux(
                stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24"))
            )
        container.mux(stream.encode())
    # Compute statistics on the same decoded pixels that a reader sees.
    with av.open(str(path)) as container:
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    if len(frames) != LENGTH:
        raise ValueError(f"Unexpected frame count in {path}")
    return stats(np.stack(frames).astype(np.float32) / 255, video=True)


def stats(values, video=False):
    import numpy as np

    result = {"count": [len(values)]}
    for key, fn in (
        ("min", np.min),
        ("max", np.max),
        ("mean", np.mean),
        ("std", np.std),
    ):
        result[key] = (
            fn(values, axis=(0, 1, 2) if video else 0)
            .reshape((3, 1, 1) if video else (-1,))
            .tolist()
        )
    return result


def generate(output, robot, checkpoint):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = output / "dataset"
    meta = root / "meta"
    meta.mkdir(parents=True)
    arms = [
        f"{arm}_{axis}"
        for arm in ("left", "right")
        for axis in ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
    ]
    body = (
        ["vx", "vy", "wz", "lift", "head_yaw", "head_pitch"]
        if robot == "quanta_x1_pro"
        else []
    )
    features = {
        k: dict(dtype="float32", shape=[len(names)], names=names)
        for k, names in (("observation.state", arms + body), ("action", arms))
    }
    for key in CAMERAS.values():
        features[key] = dict(
            dtype="video",
            shape=[SIZE, SIZE, 3],
            names=["height", "width", "channels"],
            info={
                "video.fps": FPS,
                "video.codec": "mpeg4",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
                "video.height": SIZE,
                "video.width": SIZE,
                "video.channels": 3,
            },
        )
    for key in ("timestamp", "episode_index", "frame_index", "task_index", "index"):
        features[key] = dict(
            dtype="float32" if key == "timestamp" else "int64", shape=[1], names=None
        )
    info = dict(
        codebase_version="v2.1",
        robot_type=robot,
        total_episodes=2,
        total_frames=2 * LENGTH,
        total_tasks=1,
        total_videos=2 * len(CAMERAS),
        total_chunks=1,
        chunks_size=1000,
        fps=FPS,
        splits={"train": "0:2"},
        data_path=DATA,
        video_path=VIDEO,
        features=features,
    )
    (meta / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    episodes, statistics = [], []
    for ep in range(2):
        fmt = dict(episode_chunk=0, episode_index=ep)
        episodes.append(dict(episode_index=ep, tasks=[TASK], length=LENGTH))
        index = np.arange(LENGTH, dtype=np.int64)
        pose = np.tile(
            np.array(
                [
                    0.30,
                    0.12,
                    0.22,
                    0.1,
                    0.2,
                    0.0,
                    0.45,
                    0.30,
                    -0.12,
                    0.22,
                    0.1,
                    0.2,
                    0.0,
                    0.45,
                ],
                np.float32,
            ),
            (LENGTH, 1),
        )
        pose[:, 0] += 0.02 * np.sin(index / 12 + ep)
        action = pose.copy()
        action[:, 0] += 0.001
        if body:
            pose = np.column_stack(
                (pose, np.tile([0, 0, 0, 0.42, 0, 0.12], (LENGTH, 1)))
            ).astype(np.float32)
        fields = {
            "observation.state": pose,
            "action": action,
            "timestamp": (index / FPS).astype(np.float32),
            "frame_index": index,
            "task_index": index * 0,
            "episode_index": index * 0 + ep,
            "index": index + ep * LENGTH,
        }
        table = pa.table(
            {
                k: (
                    pa.FixedSizeListArray.from_arrays(pa.array(v.ravel()), v.shape[1])
                    if v.ndim == 2
                    else pa.array(v)
                )
                for k, v in fields.items()
            }
        )
        data = root / DATA.format(**fmt)
        data.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, data)
        measures = {k: stats(v) for k, v in fields.items()}
        for view, key in enumerate(CAMERAS.values()):
            measures[key] = video(root / VIDEO.format(video_key=key, **fmt), view, ep)
        statistics.append(dict(episode_index=ep, stats=measures))
    for name, records in (
        ("tasks", [dict(task_index=0, task=TASK)]),
        ("episodes", episodes),
        ("episodes_stats", statistics),
    ):
        (meta / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in records)
        )
    cfg = dict(
        output_dir=str(output / "run"),
        dataset=dict(
            root=str(root),
            embodiment=robot,
            fps=FPS,
            cameras=CAMERAS,
            state=dict(key="observation.state", rotation="rpy"),
            action=dict(key="action", rotation="rpy"),
            alignment=dict(action_offset=0),
            cache=dict(directory=str(output / "cache")),
        ),
        train_fraction=0.5,
        num_training_steps=2,
        warmup_steps=1,
        learning_rate=1e-5,
        gradient_accumulation_steps=1,
        save_interval=1,
        eval_interval=1,
        eval_samples_per_rank=1,
    )
    if checkpoint:
        cfg["checkpoint_path"] = str(Path(checkpoint).absolute())
    path = output / "train.yml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New directory (must not exist)"
    )
    parser.add_argument(
        "--robot-type",
        choices=("teletwin_desktop", "quanta_x1_pro"),
        default="teletwin_desktop",
        help="Robot mode (default: %(default)s).",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        help="Hub root or model directory; otherwise pass it to the training launcher",
    )
    args = parser.parse_args()
    path = generate(args.output_dir, args.robot_type, args.checkpoint_path)
    print(f"Synthetic {args.robot_type} data only. Training config: {path}")


if __name__ == "__main__":
    main()
