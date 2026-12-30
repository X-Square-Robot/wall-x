"""Export a completed Task B step as a standalone WALL-OSS-1.0 inference directory."""

import argparse
import shutil
import tempfile
from pathlib import Path

from safetensors import safe_open

from wall_x.inference.dual_head.bundle import WEIGHTS, sha256
from wall_x.inference.mot2612.bundle import (
    encoded,
    model_directory,
    read_manifest,
    verify_public,
    verify_release,
)
from wall_x.trainer.dual_head.export import (
    canonicalize,
    desktop_shapes,
    read_model,
    verified_training_step,
    write_desktop_weights,
)
from wall_x.trainer.dual_head.normalization import load_normalizer, snapshot


def asset_hashes(root):
    return {
        p.relative_to(root).as_posix(): sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def export(base, step, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    base = model_directory(base)
    manifest = read_manifest(base)
    verify_release(base)
    profile = manifest.get("embodiment")
    normalizer = load_normalizer(base, profile) if profile else load_normalizer(base)
    trainer, _, _ = verified_training_step(step, snapshot(normalizer))

    if trainer["contract"]["config"].get("base_manifest_sha256") != sha256(
        base / "mot.json"
    ):
        raise ValueError("Checkpoint was not trained from the expected release")
    with safe_open(base / WEIGHTS, framework="pt") as file:
        shapes = {k: tuple(file.get_slice(k).get_shape()) for k in file.keys()}
    state = canonicalize(read_model(step, shapes), base)
    if set(state) != set(shapes):
        raise ValueError("Unexpected fine-tuned model keys")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".mot-export-") as tmp:
        root = Path(tmp) / "model"
        root.mkdir()
        for name in manifest["files"]:
            if name != WEIGHTS:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(base / name, root / name)
        write_desktop_weights(
            state,
            root,
            (
                shapes
                if manifest.get("embodiment") == "libero_panda/gripper"
                else desktop_shapes(shapes)
            ),
        )
        manifest["files"] = asset_hashes(root)
        manifest["finetune_step"] = trainer["step"]
        # Older checkpoints carry no evidence of full-row RTC training.
        manifest["trained_max_inference_delay"] = trainer.get(
            "trained_max_inference_delay", 0
        )
        (root / "mot.json").write_bytes(encoded(manifest))
        verify_public(root)
        root.rename(out)
    print(f"Exported WALL-OSS-1.0 fine-tuning step {trainer['step']} to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        "--checkpoint-path",
        required=True,
        type=Path,
        help="Base or fine-tuned Hub root or model directory",
    )
    for key in ("step", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    export(args.base, args.step, args.out)


if __name__ == "__main__":
    main()
