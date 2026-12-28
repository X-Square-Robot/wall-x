"""Launch WALL-OSS-1.0 with NPROC_PER_NODE, NNODES, NODE_RANK, MASTER_ADDR and MASTER_PORT."""

import argparse
import logging
import os
from pathlib import Path

from wall_x.inference.mot2612.bundle import read_manifest, verify_release
from wall_x.trainer.mot2612.tracking import options


def check_capacity(data, cfg, workers):
    # Each eligible anchor needs at least eight future frames.
    for split, ids, option, default in (
        ("train", data.train_ids, "gradient_accumulation_steps", 1),
        ("validation", data.val_ids, "eval_samples_per_rank", 16),
    ):
        available = sum(data.episodes[i]["length"] - 8 for i in ids)
        needed = workers * int(cfg.get(option, default))
        if split == "train":
            needed *= cfg.get("micro_batch_size", 1)
        if not 0 < needed <= available:
            raise ValueError(
                f"{split} has {available} eligible frames, requested {needed}. "
                f"Check {option} and NPROC_PER_NODE."
            )


def prepare_shared(cfg, *, resume_from=None, max_steps=None):
    """Publish one immutable cache path after the global writer has completed."""
    from datetime import timedelta

    import torch.distributed as dist

    from wall_x.trainer.dual_head.prepare import prepare

    # CPU collectives avoid waiting in an NCCL kernel during long video scans.
    group = dist.new_group(backend="gloo", timeout=timedelta(hours=6))
    try:
        from wall_x.trainer.dual_head.data import fingerprint

        digests = [None] * dist.get_world_size()
        # A different stop step would strand peers inside FSDP collectives.
        signature = fingerprint([cfg, resume_from, max_steps])
        dist.all_gather_object(digests, signature, group=group)
        if len(set(digests)) != 1:
            raise ValueError("Training config differs across nodes")
        outputs = [None, None, None]
        if dist.get_rank() == 0:
            try:
                data = prepare(cfg, automatic=True)
                check_capacity(data, cfg, dist.get_world_size())
                outputs[:2] = [str(data.root.resolve()), data.fingerprint]
            except Exception as exc:
                outputs[2] = f"{type(exc).__name__}: {exc}"
        dist.broadcast_object_list(outputs, src=0, group=group)
        if outputs[2]:
            raise RuntimeError(f"Shared preparation failed: {outputs[2]}")
        dist.barrier(group=group)
        return outputs[0], outputs[1]
    finally:
        dist.destroy_process_group(group)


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
        if int(os.getenv("NODE_RANK", "0")) != 0:
            return
        verify_release(cfg["checkpoint_path"])
        prepare(cfg, automatic=False)
        return
    try:
        workers = int(os.getenv("NPROC_PER_NODE", "2"))
        nodes = int(os.getenv("NNODES", "1"))
        node_rank = int(os.getenv("NODE_RANK", "0"))
        port = int(os.getenv("MASTER_PORT", "43899"))
    except ValueError:
        parser.error(
            "NPROC_PER_NODE, NNODES, NODE_RANK and MASTER_PORT must be integers"
        )
    if workers <= 0 or nodes <= 0 or not 0 <= node_rank < nodes or not 0 < port < 65536:
        parser.error("Invalid worker count, node count, node rank or master port")
    if nodes > 1 and (
        not os.getenv("NODE_RANK")
        or os.getenv("MASTER_ADDR") in (None, "", "127.0.0.1", "localhost", "::1")
    ):
        parser.error("Set NODE_RANK and MASTER_ADDR on each node")
    cmd = [
        "torchrun",
        "--nproc_per_node",
        str(workers),
        "--nnodes",
        str(nodes),
        "--node_rank",
        str(node_rank),
        "--master_addr",
        os.getenv("MASTER_ADDR", "127.0.0.1"),
        "--master_port",
        str(port),
        "-m",
        "wall_x.trainer.mot2612.train",
        "--config",
        args.config,
    ]
    if nodes == 1:
        data = prepare(cfg, automatic=True)
        try:
            check_capacity(data, cfg, workers)
        except ValueError as exc:
            parser.error(str(exc))
        cmd.extend(
            [
                "--prepared-cache",
                str(data.root),
                "--expected-fingerprint",
                data.fingerprint,
            ]
        )
    else:
        cmd.append("--shared-prepare")
    if args.checkpoint_path:
        cmd.extend(["--checkpoint-path", cfg["checkpoint_path"]])
    if args.resume_from:
        cmd.extend(["--resume-from", args.resume_from])
    if args.max_steps is not None:
        cmd.extend(["--max-steps", str(args.max_steps)])
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
