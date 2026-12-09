#!/usr/bin/env python3
"""Create a Qwen3.5 desktop post-training YAML without changing the source template."""

import argparse
import sysconfig
from pathlib import Path

import yaml


def asset_root():
    source = Path(__file__).resolve().parents[1]
    if (source / "train_configs/qwen35_posttrain.yml").is_file():
        return source
    return Path(sysconfig.get_path("data")) / "share/wall_x"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--save-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--norm-stats", type=Path)
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--run-name", default="qwen35_posttrain")
    args = parser.parse_args()
    checkpoint = args.checkpoint_path.expanduser().resolve()
    dataset = args.dataset_root.expanduser().resolve()
    norm = (
        args.norm_stats or asset_root() / "train_configs/assets/qwen35_ex_normal.json"
    )
    norm = norm.expanduser().resolve()
    for required in [
        checkpoint / "config.json",
        checkpoint / "config.yml",
        checkpoint / "model.safetensors",
        checkpoint / "tokenizer.json",
        checkpoint / "tokenizer_config.json",
        checkpoint / "normalizer_action.pth",
        checkpoint / "normalizer_propri.pth",
        dataset / "meta/info.json",
        norm,
    ]:
        if not required.is_file():
            parser.error(f"Required input file is missing: {required}")
    if args.wandb_entity and not args.wandb_project:
        parser.error("--wandb-entity requires --wandb-project")
    if not args.instruction.strip():
        parser.error("--instruction must not be empty")
    template = asset_root() / "train_configs/qwen35_posttrain.yml"
    config = yaml.safe_load(template.read_text())
    config["model"].update(
        config_path=str(checkpoint / "config.json"),
        processor_path=str(checkpoint),
        pretrained_path=str(checkpoint / "model.safetensors"),
    )
    config["data"]["lerobot_config"]["sources"] = [{"root": str(dataset)}]
    config["data"]["norm_stats_path"] = str(norm)
    config["data"]["instruction"] = args.instruction
    config["logging"].update(
        use_wandb=bool(args.wandb_project),
        log_project=args.wandb_project or "wall_x",
        log_entity=args.wandb_entity,
        log_name=args.run_name,
    )
    config["checkpoint"]["save_path"] = str(args.save_path.expanduser().resolve())
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("x") as stream:
            yaml.safe_dump(config, stream, sort_keys=False)
    except FileExistsError:
        parser.error(f"Refusing to overwrite an existing config: {output}")
    print(f"Created {output}")
    print("Review camera keys, action/state layout and normalization before training.")


if __name__ == "__main__":
    main()
