"""Validate the WALL-OSS-1.0 packages before constructing a model."""

import json
import logging
import re
from pathlib import Path

from wall_x.inference.dual_head.bundle import sha256

MODEL_ID = "2612-mot-2b-api"
LOG = logging.getLogger(__name__)


def encoded(manifest):
    return (json.dumps(manifest, indent=2) + "\n").encode()


def identity(root):
    root = model_directory(root)
    manifest = read_manifest(root)
    result = dict(
        model_id=manifest["model_id"],
        checkpoint_step=manifest["step"],
        manifest_sha256=sha256(root / "mot.json"),
    )
    if "finetune_step" in manifest:
        result["finetune_step"] = manifest["finetune_step"]
    if "trained_max_inference_delay" in manifest:
        result["trained_max_inference_delay"] = manifest["trained_max_inference_delay"]
    return result


def model_directory(path):
    """Keep standalone checkpoints intact. Unwrap only a Hub model subdirectory."""
    root = Path(path)
    marker = root / "mot.json"
    nested = root / "model"
    # A standalone config takes precedence, including Wall-OSS-0.5 checkpoints.
    if marker.exists() or marker.is_symlink() or (root / "config.json").is_file():
        return root
    child = nested / "mot.json"
    if not (child.exists() or child.is_symlink()):
        return root
    if root.is_symlink() or nested.is_symlink():
        raise ValueError("Cannot load a linked directory")
    return nested


def _check_tree(root, manifest):
    expected = {Path(name) for name in manifest["files"]} | {Path("mot.json")}
    directories = {parent for name in expected for parent in name.parents}
    for entry in root.rglob("*"):
        name = entry.relative_to(root)
        allowed = directories if entry.is_dir() else expected
        if entry.is_symlink() or name not in allowed:
            raise ValueError(f"Unexpected public asset: {name}")


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate release manifest key")
    return result


def read_manifest(root: Path):
    root = model_directory(root)
    if root.is_symlink():
        raise ValueError("Cannot load a linked directory")
    path = root / "mot.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError(
            "Missing WALL-OSS-1.0 mot.json. Pass the complete release directory."
        )
    data = json.loads(path.read_bytes(), object_pairs_hook=_unique_keys)
    if not isinstance(data, dict) or data.get("format") != 2:
        raise ValueError("Expected a format 2 WALL-OSS-1.0 release manifest")
    if not isinstance(data.get("model_id"), str) or not data["model_id"].strip():
        raise ValueError("Invalid model_id")
    for field in ("step", "finetune_step"):
        value = data.get(field, 1 if field == "finetune_step" else None)
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < int(field == "finetune_step")
        ):
            raise ValueError(f"Invalid {field}")
    delay = data.get("trained_max_inference_delay", 0)
    if not isinstance(delay, int) or isinstance(delay, bool) or not 0 <= delay <= 6:
        raise ValueError("Invalid trained_max_inference_delay")
    files = data.get("files")
    if not isinstance(files, dict) or "model.safetensors" not in files:
        raise ValueError("Missing model.safetensors in release manifest")
    for name, digest in files.items():
        if (
            not name
            or name in (".", "mot.json")
            or "\\" in name
            or "\0" in name
            or ":" in name
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or Path(name).as_posix() != name
        ):
            raise ValueError(f"Invalid release path: {name!r}")
        if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError(f"Invalid checksum: {name}")
    _check_tree(root, data)
    return data


def verify_release(root: Path):
    root = model_directory(root)
    manifest = read_manifest(root)
    root = root.resolve()
    files = manifest["files"]
    for name, expected in files.items():
        path = root / name
        if (
            not path.resolve().is_relative_to(root)
            or path.is_symlink()
            or not path.is_file()
        ):
            raise ValueError(f"Missing or external release asset: {name}")
        if name == "model.safetensors":
            LOG.info(
                "Checking WALL-OSS-1.0 weights (%s bytes) before loading",
                path.stat().st_size,
            )
        if sha256(path) != expected:
            raise ValueError(f"WALL-OSS-1.0 checksum mismatch: {name}")
    from safetensors import safe_open

    with safe_open(root / "model.safetensors", framework="pt", device="cpu") as source:
        if not source.keys():
            raise ValueError("Empty safetensors checkpoint")


verify_public = verify_release


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Verify a WALL-OSS-1.0 Hub root or standalone model directory"
    )
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    verify_public(args.directory)
    print(json.dumps(identity(args.directory)))
