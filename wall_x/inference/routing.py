"""Select a serving implementation without importing either model or CUDA."""

import json
from pathlib import Path

from .mot2612.bundle import read_manifest


def is_mot2612_checkpoint(path):
    """Keep Wall-OSS-0.5 routing, but reject obsolete Qwen3.5 releases."""
    if not path:
        return False
    root = Path(path)
    if root.is_file():
        root = root.parent
    config = root / "config.json"
    cfg = json.loads(config.read_text()) if config.is_file() else {}
    if cfg.get("model_type") != "qwen3_5":
        if (root / "mot.json").exists() or (
            (root / "manifest.json").is_file()
            and str(
                json.loads((root / "manifest.json").read_text()).get("format")
            ).startswith("wall-x.tr072.")
        ):
            raise ValueError("Missing or inconsistent Qwen3.5 config.json")
        return False
    if not Path(path).is_dir():
        raise ValueError("Pass the entire 2612-2B checkpoint directory")
    pd = (cfg.get("vla_config") or {}).get("physical_dynamics") or {}
    if pd.get("enabled") is not True or pd.get("token_layout") != "dual":
        raise ValueError(
            "Expected a dual-head 2612-2B checkpoint, single-head models are unsupported"
        )
    read_manifest(root)
    return True
