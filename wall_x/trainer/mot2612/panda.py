"""Build a portable LIBERO initialization from the training split only."""

import fcntl
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import load_file, save_file

from wall_x.embodiments import get_embodiment
from wall_x.embodiments.libero import PANDA
from wall_x.inference.dual_head._dataset.physical_dynamics.normalizer import (
    G_ANCHOR_KEYS,
    PD_M_KEYS,
    PD_R_KEYS,
    PD_S_KEYS,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.se3 import (
    R_to_row6d,
    row6d_to_R,
)
from wall_x.inference.dual_head.bundle import NORMALIZERS, WEIGHTS, sha256
from wall_x.inference.mot2612.bundle import encoded, read_manifest, verify_release
from wall_x.trainer.dual_head.data import fingerprint
from wall_x.trainer.dual_head.export import PREFIX

from .export import asset_hashes


def limits(x):
    lo, hi = np.quantile(x, [0.001, 0.999], axis=0)
    return dict(q001=lo.tolist(), delta_001=np.maximum(hi - lo, 1e-5).tolist())


def fields(anchor, goal):
    origin = row6d_to_R(anchor[:, 13:19])[0].transpose(0, 2, 1)
    result = goal.copy()
    result[:, 10:13] = np.einsum(
        "bij,bj->bi", origin, goal[:, 10:13] - anchor[:, 10:13]
    )
    result[:, 13:19] = R_to_row6d(origin @ row6d_to_R(goal[:, 13:19])[0])
    return result


def fit(sources):
    from wall_x.trainer.dual_head.prepare import read_episodes

    states, commands, ends = [], [], []
    for src in sources:
        for idx, _, s, r in read_episodes(src, src.layout.instruction):
            if idx in src.train:
                states.append(s)
                commands.append(r)
                ends.append(len(s))
    s, r = np.concatenate(states), np.concatenate(commands)
    # Bounded, deterministic pool of training anchors. Never cross an episode.
    t = np.random.default_rng(0).choice(len(s), min(len(s), 32768), replace=False)
    end = np.cumsum(ends)
    start = np.r_[0, end[:-1]]
    ep = np.searchsorted(end, t, side="right")
    tables = []
    for values, keys, offsets in [
        (s, PD_S_KEYS, [i for i in range(-4, 33) if i]),
        (r, PD_M_KEYS, list(range(-4, 33))),
    ]:
        rows = []
        for i in offsets:
            a = t[(t + i >= start[ep] + int(values is r)) & (t + i < end[ep])]
            if len(a) == 0:
                raise ValueError(
                    "Need LIBERO training trajectories longer than 33 frames"
                )
            rows.append(limits(fields(s[a], values[a + i])))
        tables.append(
            {
                key: dict(
                    offsets=offsets,
                    **{k: [row[k][sl] for row in rows] for k in rows[0]},
                )
                for sl, key in keys
            }
        )
    # Master mode never supervises the residual channel. Keep neutral compatibility rows.
    for sl, key in PD_R_KEYS:
        tables[0][key] = limits(np.zeros((2, sl.stop - sl.start)))
    history = {key: limits(s[:, sl]) for sl, key in G_ANCHOR_KEYS}
    # Measured fingers are metres, R targets are binary. Use independent grip spans.
    for key, entry in tables[1].items():
        if key.endswith("gripper"):
            entry.update(q001=[[0.0]] * 37, delta_001=[[1.0]] * 37)
    current = np.where(np.concatenate([np.arange(n) > 0 for n in ends]))[0]
    return tables, history, limits(s), limits(fields(s[current - 1], r[current]))


def build(root, base, sources, signature):
    manifest = read_manifest(base)
    verify_release(base)
    tables, history, propri, action = fit(sources)
    profile = get_embodiment(PANDA)
    for name in manifest["files"]:
        if name.startswith("processor/") or name in (
            "config.json",
            "config.yml",
            "data_config.yml",
        ):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base / name, root / name)
    (root / "stats").mkdir()
    for name, table in zip(
        ("state", "master", "history", "flat"), [*tables, history, history]
    ):
        (root / "stats" / f"{name}.json").write_text(
            json.dumps({PANDA: {profile.end_effector: table}}, allow_nan=False)
        )
    (root / "stats/tail.json").write_text("{}")
    for filename in ("config.yml", "data_config.yml"):
        file = root / filename
        cfg = yaml.safe_load(file.read_text())
        if filename == "config.yml":
            cfg["task"].update(norm_key=PANDA, end_effector_type=profile.end_effector)
        else:
            params = cfg["dataset"]["processors"]["action"]["params"]
            params["mask_action_dims"] = {}
            params["cerebellum"]["master_stats"].update(mode="own", pose_only=False)
        file.write_text(yaml.safe_dump(cfg, sort_keys=False))
    model = load_file(base / WEIGHTS)
    for name in NORMALIZERS:
        stats = action if name.endswith("action") else propri
        ref = torch.load(base / (name + ".pth"), map_location="cpu", weights_only=True)
        meta = json.loads(bytes(ref["_normalizer_metadata"].tolist()))
        meta["scopes"] = {PANDA: [PANDA, None], profile.name: list(profile.scope)}
        values = {
            "_normalizer_metadata": torch.tensor(
                list(json.dumps(meta).encode()), dtype=torch.uint8
            )
        }
        for k in list(model):
            if k.startswith(PREFIX + name + "."):
                del model[k]
        for scope in meta["scopes"]:
            for key, tensor in dict(
                min=torch.tensor(stats["q001"] + [0.0] * 6),
                delta=torch.tensor(stats["delta_001"] + [1.0] * 6),
                method=torch.zeros(26),
                center=torch.zeros(26),
                scale=torch.ones(26),
            ).items():
                values[key + "." + scope] = model[
                    PREFIX + name + "." + key + "." + scope
                ] = tensor
        torch.save(values, root / (name + ".pth"))
    save_file(model, root / WEIGHTS)
    manifest.pop("finetune_step", None)
    manifest.update(
        files=asset_hashes(root),
        embodiment=profile.name,
        fit_signature=signature,
        row_dt_s=profile.row_dt_s,
    )
    (root / "mot.json").write_bytes(encoded(manifest))
    verify_release(root)


def training_base(cfg, sources):
    base = Path(cfg["checkpoint_path"])
    target = Path(cfg["output_dir"]) / "libero_base"
    signature = fingerprint([sha256(base / "mot.json"), [s.signature for s in sources]])
    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent / ".libero.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                root = Path(tmp) / "base"
                build(root, base, sources, signature)
                root.rename(target)
        if read_manifest(target).get("fit_signature") != signature:
            raise ValueError("Base or training split changed. Choose a new output_dir.")
    return str(target)


def write_fixture(step, destination):
    """Freeze four held-out RGB frames and deterministic noise seeds for DCP parity."""
    import base64
    import io

    from scipy.spatial.transform import Rotation

    from wall_x.trainer.dual_head.data import PreparedEpisodes

    config = json.loads((step / "trainer.json").read_text())["contract"]["config"]
    data = PreparedEpisodes(Path(config["data_cache"]))
    if data.robot_type != PANDA or not data.val_ids:
        raise ValueError("A LIBERO validation split is required")
    requests = []
    for i in range(4):
        episode = data.val_ids[i % len(data.val_ids)]
        s = data.arrays(episode)[0]
        t = len(s) * (i + 1) // 5
        a = s[t, 10:]
        rot = Rotation.from_matrix(row6d_to_R(a[3:9])[0]).as_rotvec()
        state = np.r_[a[:3], rot, a[9] / 2, -a[9] / 2]
        images = {}
        for key, camera in (("front", "faceImg"), ("right_wrist", "rightImg")):
            buf = io.BytesIO()
            data.image(episode, t, camera).save(buf, format="JPEG", quality=95)
            images[key] = base64.b64encode(buf.getvalue()).decode("ascii")
        requests.append(
            dict(
                instruction=data.episodes[episode]["instruction"],
                embodiment=get_embodiment(PANDA).name,
                observation=dict(images=images, state=state.tolist()),
                _sampling=dict(seed=i),
            )
        )
    destination.mkdir(parents=True, exist_ok=False)
    path = destination / "requests.json"
    path.write_text(json.dumps(requests, allow_nan=False))
    (destination / "manifest.json").write_text(
        json.dumps(
            dict(
                schema_version=2,
                image_color_space="RGB",
                cases=len(requests),
                sha256={path.name: sha256(path)},
            )
        )
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=write_fixture.__doc__)
    parser.add_argument("--step", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    args = parser.parse_args()
    write_fixture(args.step, args.fixture)
