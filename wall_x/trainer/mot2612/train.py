"""Cold-start WALL-OSS-1.0 finetuning with FSDP2 and resumable distributed checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

from wall_x.embodiments import get_embodiment
from wall_x.inference.dual_head._dataset.physical_dynamics.fetch import MODEL_DT_SEC
from wall_x.inference.dual_head.bundle import sha256
from wall_x.trainer.dual_head.checkpointing import (
    load_checkpoint,
    save_checkpoint,
    training_config,
)
from wall_x.trainer.dual_head.conditions import load_conditions
from wall_x.trainer.dual_head.data import (
    PreparedEpisodes,
    fingerprint,
)
from wall_x.trainer.dual_head.lerobot import read_config, training_recipe
from wall_x.trainer.dual_head.metrics import LossBreakdown
from wall_x.trainer.dual_head.normalization import (
    load_normalizer,
    same_scales,
    snapshot,
)
from wall_x.trainer.dual_head.samples import CAMERA_VIEWS, move_to_device
from wall_x.trainer.dual_head.validation import evaluate

from .artifacts import after_save, export_final, save_group
from .loader import EpochSampler, LayoutSampler, make_loader
from .samples import CompactDataset, compact_batch, row_pin_delay
from .tracking import log_step, start_run

LOG = logging.getLogger(__name__)


def local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def grad_stats(model):
    sums = torch.zeros(5, device="cuda", dtype=torch.float64)
    finite = torch.ones((), device="cuda", dtype=torch.int)
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = local(p.grad).detach()
        finite.mul_(torch.isfinite(g).all())
        q = g.double().square().sum()
        sums[0] += q
        if "visual." in name:
            sums[1] += q
        elif "language_model." in name and "action" not in name:
            sums[2] += q
        elif "pd_out_R" in name:
            sums[4] += q
        else:
            sums[3] += q
    dist.all_reduce(sums)
    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        raise FloatingPointError("Non-finite gradients")
    return dict(
        zip(
            ["total", "vision", "language", "action", "R_output"],
            sums.sqrt().cpu().tolist(),
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--checkpoint-path",
        help="Override checkpoint_path with a Hub root or model directory",
    )
    parser.add_argument("--resume-from")
    parser.add_argument("--shared-prepare", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--prepared-cache", help=argparse.SUPPRESS)
    parser.add_argument("--expected-fingerprint", help=argparse.SUPPRESS)
    parser.add_argument(
        "--max-steps", type=int, help="Stop early without changing the LR schedule"
    )
    args = parser.parse_args()
    cfg = read_config(args.config, args.checkpoint_path)
    if args.prepared_cache:
        cfg["data_cache"] = args.prepared_cache
    if not cfg.get("checkpoint_path"):
        parser.error("Provide checkpoint_path in YAML or --checkpoint-path")
    if "data_cache" not in cfg and "dataset" not in cfg and not args.shared_prepare:
        parser.error("Provide a dataset or a prepared data_cache")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    rank, local_rank = (
        int(os.environ.get("RANK", 0)),
        int(os.environ.get("LOCAL_RANK", 0)),
    )
    torch.cuda.set_device(local_rank)
    # Plain python -m uses a single process and needs no rendezvous port.
    init = {}
    if "RANK" not in os.environ and "WORLD_SIZE" not in os.environ:
        init = dict(store=dist.HashStore(), rank=0, world_size=1)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank), **init)
    logging.basicConfig(
        level=logging.INFO, format=f"[rank{rank}] %(asctime)s %(message)s"
    )
    try:
        if args.shared_prepare or "data_cache" not in cfg:
            from .launch import prepare_shared

            cfg["data_cache"], args.expected_fingerprint = prepare_shared(
                cfg, resume_from=args.resume_from, max_steps=args.max_steps
            )
        with ExitStack() as stack:
            last_step = run(cfg, args, rank, local_rank, stack)
    except BaseException:
        LOG.exception("Training failed before distributed cleanup")
        # Let torchrun terminate peers instead of hanging in collective cleanup.
        os._exit(1)
    else:
        dist.destroy_process_group()
    if rank == 0 and cfg.get("auto_export_final", True):
        # run() has returned and workers, logging and process groups are closed.
        gc.collect()
        torch.cuda.empty_cache()
        export_final(last_step)


def run(cfg, args, rank, local_rank, stack):
    from wall_x.inference.dual_head.engine import configure_runtime

    configure_runtime()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    data = PreparedEpisodes(cfg["data_cache"])
    signature = data.manifest["signature"]
    seed = int(cfg.get("seed", signature["seed"] if args.resume_from else 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume_from and (
        (output / "metrics.jsonl").exists() or any(output.glob("step_*/_SUCCESS"))
    ):
        raise FileExistsError(
            "Output already contains training progress; use --resume-from or a new output_dir"
        )
    if int(cfg["num_training_steps"]) <= 0 or int(cfg.get("save_interval", 100)) <= 0:
        raise ValueError("num_training_steps and save_interval must be positive")
    if args.expected_fingerprint and data.fingerprint != args.expected_fingerprint:
        raise ValueError("Cache changed after preparation")
    if not cfg.get("dataset_roots") and cfg.get("dataset", {}).get("repo_id"):
        cfg["dataset_roots"] = [s["root"] for s in signature["sources"]]
    source_checkpoint = cfg["checkpoint_path"]
    if data.robot_type == "libero_panda":
        cfg["checkpoint_path"] = str(output / "libero_base")
    _, conditioning = load_conditions(cfg)
    if (
        [str(Path(p).resolve()) for p in cfg["dataset_roots"]]
        != [source["root"] for source in signature["sources"]]
        or signature["seed"] != seed
        or signature["train_fraction"] != cfg.get("train_fraction", 0.95)
        or signature["conditioning"] != conditioning
        or signature["model_dt_sec"]
        != (0.05 if data.robot_type == "libero_panda" else MODEL_DT_SEC)
    ):
        raise ValueError(
            "Prepared data does not match the training config; run prepare"
        )
    stats_path = data.root / "pd_stats.json"
    stats = json.loads(stats_path.read_text())
    profile = get_embodiment(data.robot_type)
    norm = load_normalizer(cfg["checkpoint_path"], profile.name)
    if (
        not same_scales(stats, snapshot(norm))
        or fingerprint(stats) != signature["normalizer_sha256"]
    ):
        raise ValueError("Normalizer/cache fingerprint mismatch")
    from wall_x.inference.dual_head._reference.infer.infer_config import InferConfig
    from wall_x.inference.dual_head._reference.infer.model_wrapper import (
        WallxModelWrapper,
    )
    from wall_x.inference.dual_head.engine import inference_options

    infer_cfg = InferConfig(
        checkpoint_path=cfg["checkpoint_path"],
        model_device="cpu",
        robot_type=data.robot_type,
        norm_key=profile.dataset_family,
        end_effector_type=profile.end_effector,
        # Prompt identity only. Recording metadata drives controller and calibration.
        robot_id=cfg["prompt_robot_id"],
        action_horizon=inference_options(cfg["checkpoint_path"])["action_horizon"],
        robot_action_end_ratio=1.0,
    )
    vision = infer_cfg.data_config
    if "resolution" in cfg and any(
        vision.resolution.get(view) != int(cfg["resolution"])
        for view in CAMERA_VIEWS.values()
    ):
        raise ValueError(
            "Training resolution must match the checkpoint camera long edges"
        )
    sampling = cfg.get("sampling")
    dataset = CompactDataset(data, norm, vision, seed, sampling=sampling)
    if dataset.cfg.H_max > infer_cfg.action_horizon:
        raise ValueError("sampling.horizons exceeds the model action horizon")
    validation = CompactDataset(
        data, norm, vision, seed, split="validation", sampling=sampling
    )
    accumulation = int(cfg.get("gradient_accumulation_steps", 1))
    if accumulation < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    micro = cfg.get("micro_batch_size", 1)
    sampler = (
        EpochSampler(dataset, seed, accumulation)
        if micro == 1
        else LayoutSampler(dataset, seed, accumulation, micro)
    )
    loader = make_loader(dataset, sampler, cfg.get("dataloader", {}))
    wrapper = WallxModelWrapper(infer_cfg, training=True)
    serving_norm = wrapper.pd.hook.normalizer_for(*profile.scope)
    if serving_norm is None or not same_scales(snapshot(serving_norm), stats):
        raise ValueError("Training and serving PD normalizers differ")

    def make_batch(sample):
        return compact_batch(sample, wrapper)

    model = wrapper.model.float()
    model.config.use_cache = False
    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
    else:
        model.gradient_checkpointing_disable()
    model.config.vla_config.enable_lang_grounding_monitor = False
    mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    shard_options = {"mesh": mesh, "mp_policy": mp}
    if cfg.get("cpu_offload", False):
        LOG.info("FSDP2 CPU offload enabled for parameters, gradients and AdamW")
        shard_options["offload_policy"] = CPUOffloadPolicy()
    for block in model.model.visual.blocks:
        fully_shard(block, **shard_options)
    fully_shard(model.model.visual, **shard_options)
    for layer in model.model.language_model.layers:
        fully_shard(layer, **shard_options)
    fully_shard(model, **shard_options)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    lr = float(cfg.get("learning_rate", 1e-5))
    optimizer = torch.optim.AdamW(
        params,
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=float(cfg.get("weight_decay", 1e-8)),
        foreach=cfg.get("foreach", not cfg.get("cpu_offload", False)),
    )
    total = int(cfg["num_training_steps"])
    warmup = int(cfg.get("warmup_steps", 2))

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return max(
            0.1,
            0.5
            * (
                1 + math.cos(math.pi * min(1, (step - warmup) / max(1, total - warmup)))
            ),
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    from wall_x.inference.mot2612.bundle import identity

    cfg["base_manifest_sha256"] = identity(cfg["checkpoint_path"])["manifest_sha256"]
    contract = {
        "config": training_config(cfg),
        "data_fingerprint": data.fingerprint,
        "stats_sha256": sha256(stats_path),
    }
    step = epoch = cursor = 0
    trained_delay = 0
    if args.resume_from:
        step, epoch, cursor = load_checkpoint(
            model, optimizer, scheduler, args.resume_from, contract
        )
        metadata = json.loads((Path(args.resume_from) / "trainer.json").read_text())
        trained_delay = metadata.get("trained_max_inference_delay", 0)
        LOG.info("RESUME_OK step=%s epoch=%s cursor=%s", step, epoch, cursor)
    stop = min(total, args.max_steps) if args.max_steps else total
    if stop <= step:
        raise ValueError("Requested stop step must be greater than checkpoint step")
    tracker, run_info = start_run(
        cfg, args.resume_from, rank, dist.get_world_size(), stack, local_rank=local_rank
    )
    if rank == 0:
        (output / "pd_stats.json").write_text(stats_path.read_text())
        (output / "data_manifest.json").write_text(
            json.dumps(data.manifest, indent=2) + "\n"
        )
        (output / "train_config.yml").write_text(
            yaml.safe_dump(
                training_recipe(dict(cfg, checkpoint_path=source_checkpoint)),
                sort_keys=False,
            )
        )

    LOG.info(
        "TRAIN_READY episodes=%d frames=%d params=%d task=B full_model=True",
        len(data.train_ids),
        len(dataset),
        sum(p.numel() for p in params),
    )
    if step == 0:
        initial = evaluate(model, make_batch, validation, cfg, output, step)
        log_step(tracker, step, validation=initial)
    group = save_group(cfg, stack)
    while step < stop:
        sampler.resume(epoch, cursor)
        source_counts = torch.zeros(
            len(cfg["dataset_roots"]), device="cuda", dtype=torch.int64
        )
        accumulated_loss = torch.zeros((), device="cuda")
        breakdown = LossBreakdown(accumulated_loss.device)
        begin = fetch_start = time.perf_counter()
        timings = []
        data_time = 0.0
        for sample in loader:
            last = (cursor // micro + 1) % accumulation == 0
            model.set_requires_gradient_sync(
                last or cfg.get("sync_each_micro_step", False)
            )
            batch = move_to_device(make_batch(sample), torch.device("cuda", local_rank))
            data_time += time.perf_counter() - fetch_start
            start, middle, end = [
                torch.cuda.Event(enable_timing=True) for _ in range(3)
            ]
            start.record()
            result = model(**batch)
            middle.record()
            if not torch.isfinite(result.loss):
                raise FloatingPointError("Non-finite training loss")
            (result.loss / accumulation).backward()
            end.record()
            timings.append((start, middle, end))
            accumulated_loss += result.loss.detach().float() / accumulation
            breakdown.add(result)
            for item in sample if micro > 1 else [sample]:
                source_counts[int(item["source"])] += 1
                if dataset.cfg.rtc_prob > 0:
                    trained_delay = max(trained_delay, row_pin_delay(item["pd"]))
            if micro > 1:
                sample = sample[-1]
            cursor += micro
            del batch, result
            if not last:
                fetch_start = time.perf_counter()
                continue
            end.synchronize()
            opt_start = time.perf_counter()
            gradients = grad_stats(model)
            if gradients["total"] <= 0 or gradients["R_output"] <= 0:
                raise AssertionError(
                    "Expected finite nonzero gradients, including the R output head"
                )
            clip = float(cfg.get("max_grad_norm", 1.0))
            scale = min(1.0, clip / (gradients["total"] + 1e-6))
            before = {}
            for name, p in model.named_parameters():
                if p.grad is not None:
                    p.grad.mul_(scale)
                if name.endswith(("action_proj_back.weight", "pd_out_R.weight")):
                    before[name] = local(p).detach().clone()
            optimizer.step()
            deltas = torch.zeros(2, device="cuda")
            for name, p in model.named_parameters():
                if name in before:
                    field = 1 if name.endswith("pd_out_R.weight") else 0
                    deltas[field] += (
                        (local(p).detach() - before[name]).float().square().sum()
                    )
            dist.all_reduce(deltas)
            if not torch.isfinite(deltas).all() or (deltas <= 0).any():
                raise AssertionError("Both S and R output heads must update")
            loss = accumulated_loss.clone()
            accumulated_loss.zero_()
            dist.all_reduce(loss)
            loss /= dist.get_world_size()
            dist.all_reduce(source_counts)
            used_lr = optimizer.param_groups[0]["lr"]
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            torch.cuda.synchronize()
            perf = torch.tensor(
                [
                    data_time,
                    sum(a.elapsed_time(b) for a, b, _ in timings) / 1000,
                    sum(b.elapsed_time(c) for _, b, c in timings) / 1000,
                    time.perf_counter() - opt_start,
                    time.perf_counter() - begin,
                    torch.cuda.max_memory_allocated() / 2**30,
                    torch.cuda.max_memory_reserved() / 2**30,
                ],
                device="cuda",
                dtype=torch.float64,
            )
            dist.all_reduce(perf, op=dist.ReduceOp.MAX)
            data_s, fwd_s, bwd_s, step_s, elapsed, allocated, reserved = perf.tolist()
            record = {
                "step": step,
                "loss": loss.item(),
                "loss_breakdown": breakdown.reduce_and_reset(),
                "lr": used_lr,
                "gradient_norms": gradients,
                "S_head_update_l2": deltas[0].sqrt().item(),
                "R_head_update_l2": deltas[1].sqrt().item(),
                "episode": sample["episode"],
                "frame": sample["frame"],
                "seconds": elapsed,
                "t_data": data_s,
                "t_fwd": fwd_s,
                "t_bwd": bwd_s,
                "t_step": step_s,
                "micro_batch_size": micro,
                "samples_per_sec": micro
                * accumulation
                * dist.get_world_size()
                / elapsed,
                "peak_vram_allocated_gib": allocated,
                "peak_vram_reserved_gib": reserved,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "task": "B",
                "master_supervised": True,
                "source_counts": source_counts.cpu().tolist(),
                "source": sample["source"],
                "source_episode": sample["source_episode"],
            }
            source_counts.zero_()
            del before
            held_out = None
            if step % int(cfg.get("eval_interval", 1000)) == 0 or step == stop:
                held_out = evaluate(model, make_batch, validation, cfg, output, step)
            if held_out is not None:
                record["validation"] = held_out
            if rank == 0:
                with (output / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(record) + "\n")
                LOG.info("TRAIN_STEP %s", json.dumps(record))
            log_step(tracker, step, record, held_out)

            if step % int(cfg.get("save_interval", 100)) == 0 or step == stop:
                if dataset.cfg.rtc_prob > 0:
                    delay = torch.tensor(
                        trained_delay, device=torch.device("cuda", local_rank)
                    )
                    dist.all_reduce(delay, op=dist.ReduceOp.MAX)
                    trained_delay = int(delay.item())
                path = save_checkpoint(
                    model,
                    optimizer,
                    scheduler,
                    output,
                    step,
                    epoch,
                    cursor,
                    contract,
                    wandb_run=run_info,
                    trained_max_inference_delay=trained_delay,
                )
                LOG.info("CHECKPOINT_OK %s", path)
                after_save(cfg, path, rank, group)
            data_time = 0.0
            timings.clear()
            begin = fetch_start = time.perf_counter()
            if step >= stop:
                break
        else:
            epoch += 1
            cursor = 0
    LOG.info("TRAIN_COMPLETE step=%d", step)
    return path


if __name__ == "__main__":
    main()
