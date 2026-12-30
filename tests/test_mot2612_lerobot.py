"""Public LeRobot mapping, video timing and automatic cache generation."""

import json

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from wall_x.trainer.dual_head import prepare as prep
from wall_x.trainer.dual_head.lerobot import Layout, public_conditions, read_config


def video(path, fps, count):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for i in range(count):
            image = av.VideoFrame.from_ndarray(
                np.full((32, 32, 3), (i * 71) % 256, np.uint8), format="rgb24"
            )
            container.mux(stream.encode(image))
        container.mux(stream.encode())


def assert_decoded_frame(data, episode, anchor, camera, expected):
    path = data.episodes[episode]["videos"][camera]["path"]
    with av.open(path) as container:
        frames = [
            frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)
        ]
    assert not np.array_equal(frames[expected], frames[expected - 1])
    np.testing.assert_array_equal(
        np.asarray(data.image(episode, anchor, camera)), frames[expected]
    )


def recording(root, version="v3.0", fps=20):
    (root / "meta/episodes").mkdir(parents=True)
    keys = {"front": "camera_a", "left_wrist": "camera_b", "right_wrist": "camera_c"}
    features = {k: dict(dtype="video") for k in keys.values()}
    names = [f"field{i}" for i in range(16)]
    for key in ("measured", "command"):
        features[key] = dict(shape=[16], dtype="float32", names=names)
    packed = version == "v3.0"
    file_id = "{file_index}" if packed else "{episode_index}"
    info = dict(
        codebase_version=version,
        fps=fps,
        features=features,
        total_episodes=2,
        chunks_size=1000,
        data_path=file_id + ".parquet",
        video_path="{video_key}-" + file_id + ".mp4",
    )
    (root / "meta/info.json").write_text(json.dumps(info))
    labels = [dict(task="pick", task_index=0)]
    episodes = []
    n = 30
    for i in range(2):
        row = dict(episode_index=i, length=n)
        if packed:
            row.update({"data/chunk_index": 0, "data/file_index": 0})
            for k in keys.values():
                for suffix, v in (
                    ("chunk_index", 0),
                    ("file_index", 0),
                    ("from_timestamp", i * n / fps),
                ):
                    row[f"videos/{k}/{suffix}"] = v
        episodes.append(row)
    if packed:
        pq.write_table(
            pa.Table.from_pylist(episodes), root / "meta/episodes/part.parquet"
        )
        pq.write_table(pa.Table.from_pylist(labels), root / "meta/tasks.parquet")
    else:
        for key, items in (("episodes", episodes), ("tasks", labels)):
            (root / f"meta/{key}.jsonl").write_text(
                "".join(json.dumps(x) + "\n" for x in items)
            )
    for i in range(1 if packed else 2):
        size = n * 2 if packed else n
        ix = np.arange(size)
        t = ix % n
        state = np.zeros((size, 16), np.float32)
        state[:, 1] = t
        state[:, 7] = 0.125
        state[:, 14] = -0.1
        state[:, 15] = np.nan  # unused tail
        action = state.copy()
        action[:, 1] += 100
        table = pa.table(
            {
                "episode_index": i + ix // n,
                "frame_index": t,
                "timestamp": t / fps,
                "task_index": ix * 0,
                "measured": pa.array(state.tolist(), type=pa.list_(pa.float32(), 16)),
                "command": pa.array(action.tolist(), type=pa.list_(pa.float32())),
            }
        )
        pq.write_table(table, root / f"{i}.parquet")
        for k in keys.values():
            video(root / f"{k}-{i}.mp4", fps, size)
    data = dict(
        root=str(root),
        state=dict(
            key="measured", columns=names[1:15], rotation="rpy", gripper_scale=2.0
        ),
        action=dict(key="command", columns=list(range(1, 15)), rotation="rpy"),
        cameras=keys,
        alignment=dict(action_offset=0),
        cache=dict(directory=str(root.parent / "cache")),
    )
    return dict(
        dataset=data, output_dir=str(root.parent / "run"), checkpoint_path="unused"
    )


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "load_normalizer", lambda p, embodiment: {})
    monkeypatch.setattr(prep, "snapshot", lambda n: n)

    def write(cfg):
        path = tmp_path / "train.yml"
        path.write_text(yaml.safe_dump(cfg))
        return read_config(path)

    return write


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_video_mapping_and_alignment(tmp_path, config, version, offset):
    raw = recording(tmp_path / "source", version)
    raw["dataset"]["alignment"]["action_offset"] = offset
    data = prep.prepare(config(raw))
    f, m = data.arrays(1)
    first = max(offset, 0)
    assert f.shape == m.shape == (30 - abs(offset), 20)
    np.testing.assert_array_equal(f[:, 0], np.arange(len(f)) + first)
    np.testing.assert_array_equal(m[:, 0], f[:, 0] + 100 - offset)
    np.testing.assert_array_equal(f[0, 3:9], [1, 0, 0, 0, 1, 0])
    assert (f[:, 9] == 0.25).all() and (m[:, 9] == 0.125).all()
    assert (f[:, 19] < 0).all()
    e = data.episodes[1]
    assert e["instruction"] == "pick" and e["ctrl_id"] == 0 and e["gripper_zeros"] == {}
    assert e["videos"]["leftImg"]["path"].endswith(
        f"camera_b-{int(version == 'v2.1')}.mp4"
    )
    expected = (30 if version == "v3.0" else 0) + first + 5
    assert_decoded_frame(data, 1, 5, "leftImg", expected)


def test_downsample_requires_opt_in_and_tracks_camera(tmp_path, config):
    raw = recording(tmp_path / "source", fps=30)
    with pytest.raises(ValueError, match="resample"):
        prep.prepare(config(raw))
    raw["dataset"]["alignment"].update(action_offset=1, resample_to_20hz=True)
    data = prep.prepare(config(raw))
    f, m = data.arrays(0)
    np.testing.assert_array_equal(f[:4, 0], [1, 3, 4, 6])
    np.testing.assert_array_equal(m[:, 0], f[:, 0] + 99)
    assert_decoded_frame(data, 0, 9, "faceImg", 15)


def test_cache_reuse_invalidation_and_recovery(tmp_path, config):
    raw = recording(tmp_path / "source")
    d = raw["dataset"]
    d["cache"]["auto_prepare"] = False
    with pytest.raises(ValueError, match="auto_prepare"):
        prep.prepare(config(raw), automatic=True)
    old = prep.prepare(config(raw))
    assert prep.prepare(config(raw), automatic=True).root == old.root
    d["cache"]["auto_prepare"] = True
    d.update(
        controller=dict(ctrl_id=2),
        gripper_calibration=dict(enabled=True, offsets={"left": 0.08}),
    )
    new = prep.prepare(config(raw), automatic=True)
    assert new.root != old.root and new.episodes[0]["ctrl_id"] == 2
    f, m = new.arrays(0)
    np.testing.assert_allclose(f[:, 9], 0.17)
    np.testing.assert_array_equal(m, old.arrays(0)[1])
    np.testing.assert_array_equal(f[:, 19], old.arrays(0)[0][:, 19])
    file = new.root / new.episodes[0]["array_file"]
    file.write_bytes(b"broken")
    rebuilt = prep.prepare(config(raw), automatic=True)
    assert rebuilt.root != new.root and file.read_bytes() == b"broken"
    assert prep.prepare(config(raw), automatic=True).root == rebuilt.root
    pq.write_table(
        pa.Table.from_pylist([dict(task_index=0, task="changed")]),
        tmp_path / "source/meta/tasks.parquet",
    )
    updated = prep.prepare(config(raw), automatic=True)
    assert (
        updated.fingerprint != rebuilt.fingerprint
        and updated.episodes[0]["instruction"] == "changed"
    )


def test_invalid_data_contract(tmp_path, config):
    raw = recording(tmp_path / "source")
    d = raw["dataset"]
    with pytest.raises(ValueError, match="mix"):
        config(dict(raw, episode_metadata=[]))
    with pytest.raises(ValueError, match="ctrl_id"):
        public_conditions(dict(d, controller={"ctrl_id": True}))
    with pytest.raises(ValueError, match="offsets"):
        public_conditions(
            dict(d, gripper_calibration={"enabled": False, "offsets": {"left": 0.02}})
        )
    info = json.loads((tmp_path / "source/meta/info.json").read_text())
    for bad in [
        dict(alignment={}),
        dict(cameras={}),
        dict(fps=30),
        dict(action={"key": "command", "columns": [1] * 20}),
        dict(state={"key": "measured"}),
    ]:
        with pytest.raises(ValueError):
            Layout(info, dict(d, **bad))
    with pytest.raises(ValueError, match="timestamps"):
        Layout(info, d).align(None, None, np.zeros(30))
    (tmp_path / "source/camera_b-0.mp4").unlink()
    with pytest.raises(FileNotFoundError, match="Missing video"):
        prep.prepare(config(raw))
    assert not list(tmp_path.rglob("_SUCCESS"))


def test_failure_never_publishes_partial_cache(tmp_path, config, monkeypatch):
    cfg = config(recording(tmp_path / "source"))

    def fail(*args):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(prep, "calibrate", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        prep.prepare(cfg)
    assert not list(tmp_path.rglob("_SUCCESS"))
    assert not list((tmp_path / "cache").glob("*.tmp-*"))


def test_launch_prepares_once_and_forwards_resume(tmp_path, config, monkeypatch):
    from wall_x.trainer.mot2612 import launch

    verified = []
    monkeypatch.setattr(launch, "verify_release", verified.append)
    from wall_x.trainer.dual_head.lerobot import training_recipe

    raw = recording(tmp_path / "source")
    raw["eval_samples_per_rank"] = 1
    cfg = config(raw)
    path = tmp_path / "train.yml"
    hub = tmp_path / "hub"
    model = hub / "model"
    model.mkdir(parents=True)
    (model / "mot.json").touch()
    base = ["launch", "--config", str(path), "--checkpoint-path", str(hub)]
    calls = []
    monkeypatch.setenv("NPROC_PER_NODE", "2")
    monkeypatch.setattr(
        launch.os, "execvp", lambda executable, argv: calls.append(argv)
    )
    monkeypatch.setattr("sys.argv", base + ["--prepare-only"])
    launch.main()
    assert not calls
    assert verified == [str(model)]
    monkeypatch.setattr(
        prep, "write_cache", lambda *a: pytest.fail("unexpected rebuild")
    )
    args = ["--resume-from", "step_000001", "--max-steps", "2"]
    monkeypatch.setattr("sys.argv", base + args)
    launch.main()
    (cmd,) = calls
    data = prep.prepare(raw)
    assert cmd[cmd.index("-m") + 1] == "wall_x.trainer.mot2612.train"
    assert cmd[:3] == ["torchrun", "--nproc_per_node", "2"]
    assert cmd[-4:] == args
    assert cmd[cmd.index("--checkpoint-path") + 1] == str(model)
    assert cmd[cmd.index("--prepared-cache") + 1] == str(data.root)
    assert cmd[cmd.index("--expected-fingerprint") + 1] == data.fingerprint
    resolved = dict(cfg, data_cache=str(data.root))
    assert config(training_recipe(resolved)) == cfg
    assert resolved["data_cache"] == str(data.root)
    monkeypatch.setenv("NPROC_PER_NODE", "32")
    with pytest.raises(SystemExit):
        launch.main()
    assert len(calls) == 1


def test_concurrent_cache_writers(tmp_path, config, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    cfg = config(recording(tmp_path / "source"))
    calls = []
    build = prep.write_cache
    barrier = Barrier(2)

    def count(*args):
        calls.append(args[0])
        build(*args)

    def worker():
        barrier.wait(timeout=10)
        return prep.prepare(cfg, automatic=True).root

    monkeypatch.setattr(prep, "write_cache", count)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = [pool.submit(worker) for _ in range(2)]
        assert a.result() == b.result()
    assert len(calls) == 1


def test_portable_assets_ignore_recording_tables_but_require_pd_stats(
    tmp_path, monkeypatch
):
    from wall_x.inference.dual_head._reference.serving import (
        reference_assets_loader as loader,
    )

    monkeypatch.setenv("HARRIX_REFERENCE_CACHE_DIR", str(tmp_path / "runtime"))
    processor = tmp_path / "processor"
    processor.mkdir()
    (processor / "processor_config.json").write_text("{}")
    stats = tmp_path / "scales.json"
    stats.write_text("{}")
    missing = str(tmp_path / "private.json")
    config_path = tmp_path / "data_config.yml"

    def dataset(path):
        return {
            "dataset": {
                "processors": {
                    "action": {
                        "params": {
                            "physical_dynamics": {"stats_file": path},
                            "robot_gripper_zero_table": {
                                "enabled": True,
                                "path": missing,
                            },
                        }
                    },
                    "text": {"params": {"task_augment": {"repair_table": missing}}},
                    "vision": {"params": {"timesync": {"robot_link_table": missing}}},
                }
            }
        }

    config_path.write_text(yaml.safe_dump(dataset(stats.name)))
    embedded = dataset(missing)
    data = dict(dataset_config_effective=embedded, dataset_config_path=str(config_path))
    cfg = dict(processor_path=str(processor), data=data)
    loader.heal_missing_infer_config_paths(cfg)
    assert data["dataset_config_effective"] == dataset(missing)
    with open(data["dataset_config_path"]) as stream:
        processors = yaml.safe_load(stream)["dataset"]["processors"]
    assert processors["action"]["params"]["physical_dynamics"]["stats_file"] == str(
        stats
    )
    with pytest.raises(FileNotFoundError, match="data config"):
        loader.resolve_portable_data_config_path(str(tmp_path / "absent.yml"))
    stats.unlink()
    with pytest.raises(FileNotFoundError, match="scales.json"):
        loader.resolve_portable_data_config_path(str(config_path))


def test_cpu_offload_requires_a_boolean(tmp_path):
    path = tmp_path / "train.yml"
    path.write_text('cpu_offload: "false"\n')
    with pytest.raises(ValueError, match="cpu_offload"):
        read_config(path)
    path.write_text("cpu_offload: true\n")
    assert read_config(path)["cpu_offload"] is True


def test_multinode_command(tmp_path, monkeypatch):
    from wall_x.trainer.dual_head import lerobot
    from wall_x.trainer.mot2612 import launch

    monkeypatch.setattr(
        lerobot, "read_config", lambda *args: {"checkpoint_path": str(tmp_path)}
    )
    monkeypatch.setattr(
        prep,
        "prepare",
        lambda *a, **k: pytest.fail("launcher must not prepare per node"),
    )
    monkeypatch.setattr("sys.argv", ["launch", "--config", "train.yml"])
    commands = []
    monkeypatch.setattr(launch.os, "execvp", lambda exe, cmd: commands.append(cmd))
    for key, val in dict(
        NNODES="2",
        NODE_RANK="1",
        NPROC_PER_NODE="4",
        MASTER_ADDR="node-0",
        MASTER_PORT="29201",
    ).items():
        monkeypatch.setenv(key, val)
    launch.main()
    cmd = commands[0]
    assert "--shared-prepare" in cmd
    for key, val in dict(
        nnodes="2",
        node_rank="1",
        nproc_per_node="4",
        master_addr="node-0",
        master_port="29201",
    ).items():
        assert cmd[cmd.index("--" + key) + 1] == val
    monkeypatch.setenv("NODE_RANK", "2")
    with pytest.raises(SystemExit):
        launch.main()
    monkeypatch.delenv("NODE_RANK")
    with pytest.raises(SystemExit):
        launch.main()


def _shared_worker(rank, root):
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch.distributed as dist

    from wall_x.trainer.mot2612.launch import prepare_shared

    def build(cfg, automatic, resume_from=None):
        assert automatic and rank == 0
        with (root / "writer").open("x") as f:
            f.write(str(rank))
        return SimpleNamespace(
            root=root,
            fingerprint="test",
            episodes=[{"length": 100}],
            train_ids=[0],
            val_ids=[0],
        )

    dist.init_process_group(
        "gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2
    )
    try:
        with patch.object(prep, "prepare", build):
            assert prepare_shared({}) == (str(root.resolve()), "test")
            with pytest.raises(ValueError, match="differs"):
                prepare_shared({"seed": rank})
            with pytest.raises(ValueError, match="differs"):
                prepare_shared({}, max_steps=rank + 1)
        with patch.object(prep, "prepare", side_effect=ValueError("bad cache")):
            with pytest.raises(RuntimeError, match="bad cache"):
                prepare_shared({})
    finally:
        dist.destroy_process_group()


def test_shared_writer_gloo(tmp_path, monkeypatch):
    import sys

    import torch.multiprocessing as mp

    if sys.platform.startswith("linux"):
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    mp.spawn(_shared_worker, args=(tmp_path,), nprocs=2, join=True)
    assert (tmp_path / "writer").read_text() == "0"


def test_hub_cache_writer_and_local_precedence(tmp_path, config, monkeypatch):
    raw = recording(tmp_path / "source")
    dataset = raw["dataset"]
    dataset.pop("cache")
    path = dataset.pop("root")
    dataset.update(repo_id="owner/recording", revision="r1", local_files_only=True)
    calls = []

    def download(**kw):
        calls.append(kw)
        return path

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    cfg = config(raw)
    assert not calls
    cache = prep.prepare(cfg, automatic=True)
    assert cache.root.parent == tmp_path / "run/data_cache"
    assert calls == [
        dict(
            repo_id="owner/recording",
            revision="r1",
            local_files_only=True,
            repo_type="dataset",
        )
    ]
    dataset["root"] = path
    prep.prepare(config(raw), automatic=True)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "views",
    [("front",), ("front", "right_wrist"), ("front", "left_wrist", "right_wrist")],
)
def test_layout_defaults_with_partial_mapping(views, monkeypatch):
    from dataclasses import replace

    from wall_x.embodiments import get_embodiment, register_embodiment, registry

    for key in ("_profiles", "_lookup"):
        monkeypatch.setattr(registry, key, getattr(registry, key).copy())
    p = replace(
        get_embodiment("desktop"), views=views, name="test/hand", aliases=("test",)
    )
    register_embodiment(p)
    features = {
        "observation.state": dict(shape=[14]),
        "action": dict(shape=[20]),
        "top": dict(dtype="video"),
    }
    for key in views[1:]:
        features[f"observation.images.{key}"] = dict(dtype="video")
    layout = Layout(
        dict(features=features, fps=20),
        dict(embodiment="test", cameras={"front": "top"}),
    )
    assert len(layout.cameras) == len(views) and layout.cameras["faceImg"] == "top"
    assert layout.state.rotation == "rpy" and layout.action.rotation == "row6d"
    assert layout.offset == 0


@pytest.mark.parametrize("auto_export", [True, False])
def test_train_direct_automatic_preparation(monkeypatch, tmp_path, auto_export):
    import sys

    from wall_x.trainer.mot2612 import launch, train

    path = tmp_path / "train.yml"
    path.write_text(
        yaml.safe_dump(
            dict(
                checkpoint_path=str(tmp_path),
                dataset=dict(root="data"),
                output_dir="run",
                auto_export_final=auto_export,
            )
        )
    )
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(path)])
    for var in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(train.torch.cuda, "set_device", lambda rank: None)
    groups = []
    monkeypatch.setattr(
        train.dist, "init_process_group", lambda *args, **kw: groups.append(kw)
    )
    monkeypatch.setattr(train.dist, "destroy_process_group", lambda: None)

    def fail(code):
        raise AssertionError(f"trainer aborted with exit {code}")

    monkeypatch.setattr(train.os, "_exit", fail)
    calls = []

    def shared(cfg, **kwargs):
        calls.append(cfg["dataset_roots"])
        return "published", "fingerprint"

    monkeypatch.setattr(launch, "prepare_shared", shared)

    def run(cfg, args, *rest):
        assert cfg["data_cache"] == "published"
        assert args.expected_fingerprint == "fingerprint"
        return tmp_path / "step_000001"

    exported = []
    monkeypatch.setattr(train.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(train, "export_final", exported.append)
    monkeypatch.setattr(train, "run", run)
    train.main()
    assert exported == ([tmp_path / "step_000001"] if auto_export else [])
    assert calls == [["data"]] and groups[0]["world_size"] == 1
