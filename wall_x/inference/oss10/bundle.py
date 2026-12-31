"""Validate the WALL-OSS-1.0 packages before constructing a model."""

import json
import logging
import re
import shlex
from pathlib import Path

from wall_x.inference.dual_head.bundle import sha256

MODEL_ID = "wall-oss-1.0"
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


def _training_hint(root):
    """Explain common training paths before routing an unknown directory to 0.5."""
    if (root / "trainer.json").is_file() and (root / "distributed").is_dir():
        step, run = root, root.parent
        message = f"{root} is an FSDP training checkpoint for resume, not a standalone inference package."
    elif (root / "train_config.yml").is_file() or (root / "final/mot.json").is_file():
        run = root
        message = f"{root} is a training output directory. Pass an exported inference package."
        step = max(
            (
                p
                for p in run.iterdir()
                if re.fullmatch(r"step_[0-9]{6,}", p.name)
                and not p.is_symlink()
                and (p / "_SUCCESS").is_file()
                and (p / "trainer.json").is_file()
                and (p / "distributed").is_dir()
            ),
            key=lambda p: int(p.name[5:]),
            default=None,
        )
    else:
        return
    candidates = [run / "final"]
    if step and not (run / "inference").is_symlink():
        candidates.insert(0, run / "inference" / step.name)
    for folder in candidates:
        manifest = folder / "mot.json"
        if not folder.is_symlink() and not manifest.is_symlink() and manifest.is_file():
            message += f" Available package: {folder}."
    if step:
        message += (
            f"\npython -m wall_x.trainer.oss10.export --step {shlex.quote(str(step))}"
        )
    else:
        message += " Export a completed step_XXXXXX with python -m wall_x.trainer.oss10.export --step <step_path>."
    raise ValueError(message)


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
        if root.is_dir() and not root.is_symlink():
            _training_hint(root)
        return root
    if root.is_symlink() or nested.is_symlink():
        raise ValueError("Cannot load a linked directory")
    return nested


_HUB_METADATA_FILES = frozenset(
    {
        Path(".gitattributes"),
        Path(".gitignore"),
        Path("README.md"),
        Path("LICENSE"),
        Path("SHA256SUMS"),
    }
)
_HUB_METADATA_DIRS = frozenset({".cache", ".git"})


def _check_tree(root, manifest):
    expected = {Path(name) for name in manifest["files"]} | {Path("mot.json")}
    directories = {parent for name in expected for parent in name.parents}
    for entry in root.rglob("*"):
        name = entry.relative_to(root)
        if name.parts[0] in _HUB_METADATA_DIRS:
            if len(name.parts) == 1 and (entry.is_symlink() or not entry.is_dir()):
                raise ValueError(f"Unexpected public asset: {name}")
            continue
        if name in _HUB_METADATA_FILES:
            if entry.is_symlink() or not entry.is_file():
                raise ValueError(f"Unexpected public asset: {name}")
            continue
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
