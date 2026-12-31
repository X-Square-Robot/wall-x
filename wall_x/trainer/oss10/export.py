"""Export a completed Task B step as a standalone WALL-OSS-1.0 inference directory."""

import argparse
import ctypes
import errno
import json
import os
import shutil
import tempfile
from pathlib import Path

from safetensors import safe_open

from wall_x.inference.dual_head.bundle import WEIGHTS, sha256
from wall_x.inference.oss10.bundle import (
    encoded,
    model_directory,
    read_manifest,
    verify_public,
    verify_release,
)
from wall_x.trainer.dual_head.export import (
    canonicalize,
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


def _recorded_base(step):
    if not (step / "_SUCCESS").is_file():
        raise ValueError(f"Incomplete training checkpoint: {step}")
    trainer = json.loads((step / "trainer.json").read_text())
    path = trainer["contract"]["config"].get("checkpoint_path")
    if not path or not Path(path).is_dir():
        raise ValueError(
            f"Recorded checkpoint_path {path!r} is unavailable. "
            "Pass --base with the relocated original model or fitted libero_base."
        )
    return Path(path)


def _exchange(left, right):
    """Swap two directories without a visibility gap where supported."""
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if rename is None:
        return False
    # AT_FDCWD and RENAME_EXCHANGE on Linux.
    if rename(-100, os.fsencode(left), -100, os.fsencode(right), 2) == 0:
        return True
    error = ctypes.get_errno()
    if error in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
        return False
    raise OSError(error, os.strerror(error), str(right))


def _check_destination(out, overwrite):
    if out.is_symlink():
        raise FileExistsError(out)
    if out.parent.is_symlink():
        raise ValueError(f"Refusing to publish through a symbolic link: {out}")
    if out.exists():
        if not overwrite:
            raise FileExistsError(out)
        manifest = out / "mot.json"
        if manifest.is_symlink() or not manifest.is_file():
            raise FileExistsError(f"Refusing to replace a non-package directory: {out}")


def _publish(root, out, overwrite):
    _check_destination(out, overwrite)
    if not out.exists():
        root.rename(out)
        return
    if not out.is_dir():
        raise NotADirectoryError(out)
    if _exchange(root, out):
        return
    # Filesystems without directory exchange need two renames. Keep the
    # backup outside the staging tree in case even restoration fails.
    backup = root.parent.with_name(root.parent.name + ".previous")
    out.rename(backup)
    try:
        root.rename(out)
    except BaseException:
        backup.rename(out)
        raise
    shutil.rmtree(backup)


def export(base=None, step=None, out=None, overwrite=False):
    """Export an FSDP step. Explicit paths still support relocated runs."""
    if step is None:
        raise ValueError("Provide a training step directory")
    step = Path(step)
    out = Path(out) if out is not None else step.parent / "inference" / step.name
    _check_destination(out, overwrite)
    base = model_directory(_recorded_base(step) if base is None else base)
    target = out.resolve()
    if (
        base.resolve().is_relative_to(target)
        or target.is_relative_to(base.resolve())
        or step.resolve().is_relative_to(target)
        or (target.is_relative_to(step.resolve()) and (step / "trainer.json").exists())
    ):
        raise ValueError(
            "Export destination must be separate from the base and training step"
        )
    manifest = read_manifest(base)
    try:
        verify_release(base)
    except PermissionError as exc:
        raise PermissionError(
            f"Cannot read {exc.filename}. Pass --base with a readable copy of the same base."
        ) from exc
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
        write_desktop_weights(state, root, shapes)
        manifest["files"] = asset_hashes(root)
        manifest["finetune_step"] = trainer["step"]
        # Older checkpoints carry no evidence of full-row RTC training.
        manifest["trained_max_inference_delay"] = trainer.get(
            "trained_max_inference_delay", 0
        )
        (root / "mot.json").write_bytes(encoded(manifest))
        verify_public(root)
        _publish(root, out, overwrite)
    print(f"Exported WALL-OSS-1.0 fine-tuning step {trainer['step']} to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        "--checkpoint-path",
        type=Path,
        help="Original Hub root or model directory (default: checkpoint_path in trainer.json)",
    )
    parser.add_argument(
        "--step", type=Path, required=True, help="Completed FSDP training step"
    )
    parser.add_argument(
        "--out", type=Path, help="Destination (default: RUN/inference/STEP)"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing package after verification",
    )
    args = parser.parse_args()
    export(**vars(args))


if __name__ == "__main__":
    main()
