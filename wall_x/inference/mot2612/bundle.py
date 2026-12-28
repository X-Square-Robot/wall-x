"""Validate the WALL-OSS-1.0 packages before constructing a model."""

import hashlib
import json
import logging
from pathlib import Path

from wall_x.inference.dual_head.bundle import sha256

MODEL_ID = "2612-mot-2b-api"
STEP = 100000
# Pin the release manifest, including its processor, statistics and weights.
MANIFEST_SHA256 = "e018ac7f3cd650c57a5d757d29c41c405e416c252504c8fc2d48810f85a6e621"
BASE_WEIGHTS_SHA256 = "dece7dead5e2f7c2778d68f2a03062a9045ec32e7a913542370c46a70d5b96c8"
PUBLIC_MANIFEST_SHA256 = (
    "9da8d7d925818636a9f327464e319b480e14fd4264f85711baed08b4792656af"
)
PUBLIC_WEIGHTS_SHA256 = (
    "f60ec38ba62eb6fcb32df87bd9512ffe86e46d451fe70711d117b9f6e43d347f"
)
PUBLIC_SCHEMA_SHA256 = (
    "4b512eb394be7892f415988bce261c84d434b253c55c074d1f410c73e2d6047c"
)
LOG = logging.getLogger(__name__)


def encoded(manifest):
    return (json.dumps(manifest, indent=2) + "\n").encode()


def identity(root):
    """Distinguish local training steps from the pinned pretraining release."""
    manifest = read_manifest(Path(root))
    step = manifest.get("finetune_step")
    if step is None:
        return {"manifest_sha256": base_digest(manifest)}
    return {
        "finetune_step": step,
        "manifest_sha256": hashlib.sha256(encoded(manifest)).hexdigest(),
    }


def base_digest(manifest):
    return PUBLIC_MANIFEST_SHA256 if manifest["format"] == 2 else MANIFEST_SHA256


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


def read_manifest(root: Path):
    root = model_directory(root)
    if root.is_symlink():
        raise ValueError("Cannot load a linked directory")
    path = root / "mot.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError(
            "Missing WALL-OSS-1.0 mot.json. Pass the complete release directory."
        )
    raw = path.read_bytes()
    data = json.loads(raw)
    if data.get("format") not in (1, 2) or (data.get("model_id"), data.get("step")) != (
        MODEL_ID,
        STEP,
    ):
        raise ValueError("Expected WALL-OSS-1.0 MoT step 100000")
    base_weights = PUBLIC_WEIGHTS_SHA256 if data["format"] == 2 else BASE_WEIGHTS_SHA256
    if "finetune_step" in data:
        # Only parameters may vary. Reconstruct the original manifest so the
        # processor, normalizers, configs and file paths remain pinned.
        base = dict(data)
        step = base.pop("finetune_step")
        if (
            not isinstance(step, int)
            or isinstance(step, bool)
            or step <= 0
            or raw != encoded(data)
        ):
            raise ValueError("Invalid fine-tuning manifest")
        base["files"] = dict(data["files"])
        digest = base["files"].get("model.safetensors")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
            or digest == base_weights
        ):
            raise ValueError("Invalid fine-tuned weight digest")
        base["files"]["model.safetensors"] = base_weights
        raw = encoded(base)
    if hashlib.sha256(raw).hexdigest() != base_digest(data):
        raise ValueError("Unrecognized WALL-OSS-1.0 release manifest")
    if data["format"] == 2:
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
    if (
        manifest["format"] == 2
        and schema_digest(root / "model.safetensors") != PUBLIC_SCHEMA_SHA256
    ):
        raise ValueError("Unexpected public weight schema")


def schema_digest(path):
    """Fingerprint the exported tensor names, dtypes and shapes without loading values."""
    from safetensors import safe_open

    with safe_open(path, framework="pt") as source:
        if source.metadata():
            raise ValueError("Unexpected safetensors metadata")
        schema = []
        for key in sorted(source.keys()):
            tensor = source.get_slice(key)
            schema.append((key, tensor.get_dtype(), tensor.get_shape()))
    return hashlib.sha256(encoded(schema)).hexdigest()


def verify_public(root):
    """Require the pinned public assets, exact directory tree and weight schema."""
    root = model_directory(root)
    manifest = read_manifest(root)
    if manifest["format"] != 2:
        raise ValueError("Original assets are not a public release")
    verify_release(root)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Verify a WALL-OSS-1.0 Hub root or standalone model directory"
    )
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    verify_public(args.directory)
    print(json.dumps(identity(args.directory)))
