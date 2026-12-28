"""Select a serving implementation without importing either model or CUDA."""

import json
from pathlib import Path

from .mot2612.bundle import model_directory, read_manifest


def is_mot2612_checkpoint(path):
    """Keep Wall-OSS-0.5 routing, but reject obsolete Qwen3.5 releases."""
    if not path:
        return False
    root = Path(path)
    if root.is_file():
        root = root.parent
    root = model_directory(root)
    if (root / "mot.json").is_symlink() or (
        root.is_symlink() and (root / "mot.json").exists()
    ):
        raise ValueError("Cannot load a linked model directory or manifest")
    config = root / "config.json"
    if (root / "mot.json").exists() and config.is_symlink():
        raise ValueError("Unexpected linked model configuration")
    cfg = json.loads(config.read_text()) if config.is_file() else {}
    if cfg.get("model_type") != "qwen3_5":
        if (root / "mot.json").exists():
            raise ValueError("Missing or inconsistent Qwen3.5 config.json")
        # An unrelated manifest is valid alongside a Wall-OSS-0.5 checkpoint.
        legacy = root / "manifest.json"
        if legacy.is_file() and not legacy.is_symlink():
            try:
                info = json.loads(legacy.read_bytes())
            except ValueError:
                info = None
            if isinstance(info, dict):
                fmt = str(info.get("format", ""))
                if fmt.startswith("wall-x.") and fmt.endswith(".desktop.v1"):
                    raise ValueError(
                        "Unsupported legacy dual-arm bundle. Use the complete WALL-OSS-1.0 directory with mot.json."
                    )
        return False
    if not Path(path).is_dir():
        raise ValueError("Pass the entire WALL-OSS-1.0 checkpoint directory")
    pd = (cfg.get("vla_config") or {}).get("physical_dynamics") or {}
    if pd.get("enabled") is not True or pd.get("token_layout") != "dual":
        raise ValueError(
            "Qwen3.5 single-head models are unsupported. Use a WALL-OSS-1.0 dual-head checkpoint."
        )
    read_manifest(root)
    return True
