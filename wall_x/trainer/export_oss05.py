"""Export a Wall-OSS-0.5 LeRobot full checkpoint for standalone inference."""

import argparse
import json
import math
import re
import tempfile
from pathlib import Path, PureWindowsPath

import torch
import yaml
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from wall_x._vendor.harrix.utils.train_config import (
    resolve_max_length,
    resolve_state_bins,
    resolve_use_state_string_representation,
)

# The serving loader rebuilds these buffers from the two quantile pairs.
_BUFFER = re.compile(
    r"action_preprocessor\.normalizer_(action|propri)\.(min|delta)\..+"
)
_ASSETS = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "norm_stats.json",
)


def _check_paths(value):
    if isinstance(value, dict):
        for key, item in value.items():
            _check_paths(key)
            _check_paths(item)
    elif isinstance(value, list):
        for item in value:
            _check_paths(item)
    elif isinstance(value, str) and (
        Path(value).is_absolute()
        or PureWindowsPath(value).is_absolute()
        or value.startswith(("~/", "file:", "../"))
        or "://" in value
    ):
        raise ValueError("Unexpected external path in serving metadata")


def _select(values, fields):
    return {k: values[k] for k in fields if k in values}


def _serving_config(config):
    if config.get("model_type") != "qwen2_5":
        raise ValueError("Expected a Wall-OSS-0.5 qwen2_5 training checkpoint")
    model, data = config["model"], config["data"]
    if data.get("dataset_type") != "lerobot" or data.get("use_fast_tokenizer"):
        raise ValueError(
            "Expected standard LeRobot preprocessing without a FAST tokenizer"
        )
    if any(
        value
        for section in (config, model, data)
        for key, value in section.items()
        if key.startswith("action_tokenizer")
    ):
        raise ValueError("External action tokenizers are not supported")
    result = {
        "model_type": "qwen2_5",
        "task": _select(
            config["task"],
            (
                "dof_config",
                "agent_pos_config",
                "ar_dof_config",
                "action_horizon",
                "action_horizon_flow",
                "noise_scheduler",
            ),
        ),
        "model": _select(
            model,
            (
                "backbone",
                "attn_implementation",
                "attn_deterministic",
                "ar_loss_weight",
                "flow_loss_weight",
                "new_special_tokens",
                "enable_customized_robot_config",
                "customized_robot_config",
            ),
        ),
        "data": _select(
            data,
            (
                "dataset_type",
                "resolution",
                "key_mappings",
                "camera_name_mapping",
                "padding_side",
                "noise_scheduler",
            ),
        ),
    }
    result["model"].update(config_path="config.json", processor_path=".")
    # Resolve legacy aliases before removing the training-only sections.
    result["task"]["use_state_string_representation"] = (
        resolve_use_state_string_representation(config)
    )
    result["data"].update(
        norm_stats_path="norm_stats.json",
        use_fast_tokenizer=False,
        state_bins=resolve_state_bins(config),
        max_length=resolve_max_length(config),
    )
    _check_paths(result)
    return result


def _validate_stats(stats, task):
    for name, field in (
        ("action", "dof_config"),
        ("observation.state", "agent_pos_config"),
    ):
        layout = task[field]
        if not layout or any(
            not isinstance(n, int) or isinstance(n, bool) or n <= 0
            for n in layout.values()
        ):
            raise ValueError(f"Invalid {field}")
        size = sum(layout.values())
        real = size - layout.get("action_padding", 0)
        lo, hi = stats[name]["q01"], stats[name]["q99"]
        if not real or len(lo) != len(hi) or len(lo) not in (real, size):
            raise ValueError(f"Invalid {name} quantile dimensions")
        if not all(
            math.isfinite(a) and math.isfinite(b) and a <= b for a, b in zip(lo, hi)
        ):
            raise ValueError(f"Invalid {name} quantiles")


def _weights(source, target, action_dim):
    with safe_open(source, framework="pt") as src:
        names = [key for key in src.keys() if not _BUFFER.fullmatch(key)]
        head = "action_preprocessor.action_proj_back.weight"
        required = {head, "model.embed_tokens.weight", "visual.patch_embed.proj.weight"}
        if (
            not required.issubset(names)
            or src.get_slice(head).get_shape()[0] != action_dim
        ):
            raise ValueError(
                "Expected full Wall-OSS-0.5 weights matching task.dof_config"
            )
        if any(
            "/" in key
            or "\\" in key
            or key.startswith("action_preprocessor.normalizer_")
            for key in names
        ):
            raise ValueError("Unexpected tensor name or unsupported normalizer state")
        weights = {key: src.get_tensor(key) for key in names}
        save_file(weights, target, metadata={"format": "pt"})
        with safe_open(target, framework="pt") as saved:
            if set(saved.keys()) != set(names):
                raise ValueError("Exported weight names differ")
            for name, expected in weights.items():
                value = saved.get_tensor(name)
                if value.dtype != expected.dtype or not torch.equal(value, expected):
                    raise ValueError(f"Exported tensor mismatch for {name}")
        return len(names), len(src.keys()) - len(names)


def export(checkpoint: Path, out: Path):
    """Create a new serving directory. Never modify the training checkpoint."""
    checkpoint = checkpoint.resolve(strict=True)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if out.resolve().is_relative_to(checkpoint):
        raise ValueError("Output must be outside the checkpoint directory")
    if (checkpoint / "model.safetensors.index.json").exists() or any(
        checkpoint.glob("model-*-of-*.safetensors")
    ):
        raise ValueError("Merge sharded weights before export")
    for name in (*_ASSETS, "config.yml", "model.safetensors"):
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(checkpoint / name)
    config = _serving_config(yaml.safe_load((checkpoint / "config.yml").read_text()))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".oss05-") as directory:
        tmp = Path(directory)
        (tmp / "config.yml").write_text(yaml.safe_dump(config, sort_keys=False))
        for name in _ASSETS:
            payload = json.loads((checkpoint / name).read_bytes())
            if name == "config.json" and payload.get("model_type") != "qwen2_5_vl":
                raise ValueError("Unexpected vision-language backbone")
            if name == "norm_stats.json":
                _validate_stats(payload["norm_stats"], config["task"])
            # Vocabulary items can themselves be path-like strings.
            if name not in ("tokenizer.json", "vocab.json"):
                for key in ("_name_or_path", "name_or_path", "tokenizer_file"):
                    payload.pop(key, None)
                _check_paths(payload)
            (tmp / name).write_text(
                json.dumps(payload, ensure_ascii=False, allow_nan=False)
            )
        kept, removed = _weights(
            checkpoint / "model.safetensors",
            tmp / "model.safetensors",
            sum(config["task"]["dof_config"].values()),
        )
        tmp.rename(out)
    return kept, removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        kept, removed = export(args.checkpoint_path, args.out)
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        SafetensorError,
        yaml.YAMLError,
    ) as exc:
        parser.error(f"Cannot export checkpoint ({type(exc).__name__}) {exc}")
    print(
        f"Exported {kept} verified tensors to {args.out}, omitted {removed} normalizer buffers"
    )


if __name__ == "__main__":
    main()
