"""Prepare once, then start a single node of WALL-OSS-1.0 training workers."""

import argparse
import logging
import os
from pathlib import Path

from wall_x.inference.mot2612.bundle import read_manifest, verify_release
from wall_x.trainer.mot2612.tracking import options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--checkpoint-path",
        help="Override checkpoint_path with a Hub root or model directory",
    )
    parser.add_argument("--resume-from")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    from wall_x.trainer.dual_head.lerobot import read_config
    from wall_x.trainer.dual_head.prepare import prepare

    cfg = read_config(args.config, args.checkpoint_path)
    options(cfg)

    if not cfg.get("checkpoint_path"):
        parser.error("Provide checkpoint_path in YAML or --checkpoint-path")
    if "finetune_step" in read_manifest(Path(cfg["checkpoint_path"])):
        parser.error(
            "Use the original release and --resume-from for training checkpoints"
        )
    if args.prepare_only:
        verify_release(cfg["checkpoint_path"])
    data = prepare(cfg, automatic=not args.prepare_only)
    if args.prepare_only:
        return
    workers = int(os.getenv("NPROC_PER_NODE", "2"))
    if workers <= 0:
        parser.error("NPROC_PER_NODE must be positive")
    # Each eligible anchor needs at least eight future frames.
    for split, ids, option, default in (
        ("train", data.train_ids, "gradient_accumulation_steps", 1),
        ("validation", data.val_ids, "eval_samples_per_rank", 16),
    ):
        available = sum(data.episodes[i]["length"] - 8 for i in ids)
        needed = workers * int(cfg.get(option, default))
        if not 0 < needed <= available:
            parser.error(
                f"{split} has {available} eligible frames, requested {needed}. "
                f"Check {option} and NPROC_PER_NODE."
            )
    cmd = [
        "torchrun",
        "--nproc_per_node",
        str(workers),
        "--master_addr",
        os.getenv("MASTER_ADDR", "127.0.0.1"),
        "--master_port",
        os.getenv("MASTER_PORT", "43899"),
        "-m",
        "wall_x.trainer.mot2612.train",
        "--config",
        args.config,
        "--prepared-cache",
        str(data.root),
        "--expected-fingerprint",
        data.fingerprint,
    ]
    if args.checkpoint_path:
        cmd.extend(["--checkpoint-path", cfg["checkpoint_path"]])
    if args.resume_from:
        cmd.extend(["--resume-from", args.resume_from])
    if args.max_steps is not None:
        cmd.extend(["--max-steps", str(args.max_steps)])
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
