#!/usr/bin/env python3
"""Check a prepared 2606 inference bundle and optionally write/verify SHA-256 hashes.

This checks file inventory and metadata, not model numerics or tensor contents.
It never loads pickle normalizers, modifies weights or downloads remote files.
"""

import argparse
import hashlib
import json
from pathlib import Path

import yaml

REQUIRED = (
    "config.json",
    "config.yml",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "normalizer_action.pth",
    "normalizer_propri.pth",
)
OPTIONAL = (
    "processor_config.json",
    "video_preprocessor_config.json",
    "chat_template.jinja",
    "chat_template.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
    "README.md",
    "LICENSE",
    "NOTICE",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_bundle(root, public=False):
    issues = []
    names = list(REQUIRED) + [n for n in OPTIONAL if (root / n).exists()]
    if public:
        for name in ("README.md", "LICENSE"):
            if name not in names:
                names.append(name)
    for name in names:
        path = root / name
        if path.is_symlink():
            issues.append(f"{name}: materialize symlinks before release")
        if not path.is_file() or path.stat().st_size == 0:
            issues.append(f"{name}: missing or empty")
    config = root / "config.json"
    if config.is_file():
        try:
            if json.loads(config.read_text()).get("model_type") != "qwen3_5":
                issues.append("config.json: expected model_type=qwen3_5")
        except (ValueError, UnicodeError) as exc:
            issues.append(f"config.json: invalid JSON ({type(exc).__name__})")
    training = root / "config.yml"
    if training.is_file():
        try:
            if not isinstance(yaml.safe_load(training.read_text()), dict):
                issues.append("config.yml: expected a YAML mapping")
        except (yaml.YAMLError, UnicodeError):
            issues.append("config.yml: must use safe YAML without Python-specific tags")
    if public:
        for name in names:
            if Path(name).suffix not in (".json", ".yml", ".md", ".jinja"):
                continue
            path = root / name
            if not path.is_file():
                continue
            text = path.read_text()
            if any(
                marker in text
                for marker in (
                    "/mnt/cpfs/",
                    "/mnt/cpfs-",
                    "/mnt/nas/",
                    "/workspace/hayden",
                    "wandb.plat.x2robot.com",
                )
            ):
                issues.append(
                    f"{name}: internal path or service reference; review a release copy"
                )
    return names, issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", required=True, type=Path)
    parser.add_argument(
        "--public",
        action="store_true",
        help="Also require model card/license and flag known internal paths",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write-manifest", type=Path)
    group.add_argument("--verify-manifest", type=Path)
    parser.add_argument("--model-id", default="qwen35-2606")
    parser.add_argument("--code-revision", default="unspecified")
    args = parser.parse_args()
    root = args.checkpoint_path.expanduser().resolve()
    names, issues = inspect_bundle(root, args.public)
    if issues:
        parser.exit(1, "\n".join(issues) + "\n")
    if args.write_manifest:
        if args.write_manifest.exists():
            parser.error("Manifest already exists; choose a new output path")
        manifest = {
            "schema_version": 1,
            "model_id": args.model_id,
            "code_revision": args.code_revision,
            "files": {
                name: {
                    "bytes": (root / name).stat().st_size,
                    "sha256": sha256(root / name),
                }
                for name in sorted(names)
            },
        }
        with args.write_manifest.open("x") as stream:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
    if args.verify_manifest:
        manifest = json.loads(args.verify_manifest.read_text())
        if manifest.get("schema_version") != 1 or not isinstance(
            manifest.get("files"), dict
        ):
            parser.error("Unsupported manifest format")
        entries = manifest["files"]
        if set(entries) != set(names):
            parser.error("Manifest file inventory does not match the bundle")
        for name in names:
            expected = entries[name]
            if (root / name).stat().st_size != expected["bytes"] or sha256(
                root / name
            ) != expected["sha256"]:
                parser.exit(1, f"Checksum mismatch: {name}\n")
    print(
        f"Bundle inventory passed ({len(names)} files); tensor/numerical checks are separate."
    )


if __name__ == "__main__":
    main()
