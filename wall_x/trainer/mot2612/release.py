"""Build the public teletwin_desktop and quanta_x1_pro package from the pinned original release."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch
import yaml
from safetensors import safe_open

from wall_x.inference.dual_head.bundle import NORMALIZERS, PROCESSOR, WEIGHTS, sha256
from wall_x.inference.mot2612 import bundle
from wall_x.trainer.dual_head.export import (
    desktop_normalizer,
    desktop_shapes,
    write_config,
    write_desktop_weights,
)


def write_assets(base, root):
    """Select only the runtime assets shared by both Gripper-G embodiments."""
    (root / "processor").mkdir()
    for name in PROCESSOR:
        shutil.copyfile(base / "processor" / name, root / "processor" / name)
    shutil.copyfile(base / "config.json", root / "config.json")
    cfg = yaml.safe_load((base / "config.yml").read_text())
    cfg["model"].pop("action_tokenizer_config_dir")
    write_config(root / "config.yml", cfg)

    data = yaml.safe_load((base / "data_config.yml").read_text())
    params = data["dataset"]["processors"]["action"]["params"]
    masks = params["mask_action_dims"]
    params["mask_action_dims"] = {"ex_normal": masks["ex_normal"]}
    pd = params["cerebellum"]
    for key in ("outliers", "history_rest_aug", "residual_exclusions"):
        pd.pop(key)
    pd["master_stats"].pop("exclude_dataset_types")
    write_config(root / "data_config.yml", data)

    (root / "stats").mkdir()
    for name in ("master", "state", "tail", "flat", "history"):
        path = Path("stats") / (name + ".json")
        raw = json.loads((base / path).read_text())
        scope = raw["ex_normal"]
        if name in ("master", "state"):
            scope = {"gripper-G": scope["gripper-G"]}
        subset = {"ex_normal": scope}
        if name == "master":
            subset["_metadata"] = {"offsets": raw["_metadata"]["offsets"]}
        (root / path).write_text(json.dumps(subset, sort_keys=True))

    counts = {}
    for name in NORMALIZERS:
        path = name + ".pth"
        ref = torch.load(base / path, map_location="cpu", weights_only=True)
        compact = desktop_normalizer(ref)
        torch.save(compact, root / path)
        counts[name.removeprefix("normalizer_")] = len(compact) - 1
    return counts


def asset_hashes(root):
    return {
        p.relative_to(root).as_posix(): sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def build(base, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    manifest = bundle.read_manifest(base)
    if manifest["format"] != 1 or "finetune_step" in manifest:
        raise ValueError("Expected the original pretrained bundle")
    bundle.verify_release(base)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp) / "model"
        root.mkdir()
        counts = write_assets(base, root)
        with safe_open(base / WEIGHTS, framework="pt") as source:
            shapes = desktop_shapes(
                {k: source.get_slice(k).get_shape() for k in source.keys()}
            )
            write_desktop_weights(
                {k: source.get_tensor(k) for k in shapes}, root, shapes
            )
        files = asset_hashes(root)
        manifest.update(format=2, files=files, normalizers=counts)
        (root / "mot.json").write_bytes(bundle.encoded(manifest))
        print(sha256(root / "mot.json"), files[WEIGHTS], len(shapes), flush=True)
        bundle.verify_public(root)
        root.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    build(args.base, args.out)
