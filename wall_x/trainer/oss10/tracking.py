"""Optional rank-zero W&B logging for synchronous WALL-OSS-1.0 fine-tuning."""

import json
import logging
import secrets
from pathlib import Path

LOG = logging.getLogger(__name__)


def options(cfg):
    settings = cfg.get("wandb", {})
    if not isinstance(settings, dict) or set(settings) - {
        "enabled",
        "project",
        "entity",
        "name",
    }:
        raise ValueError(
            "Use wandb.enabled/project/entity/name only. Keep credentials outside YAML."
        )
    if not isinstance(settings.get("enabled", False), bool):
        raise ValueError("wandb.enabled must be a boolean")
    if not settings.get("enabled"):
        return None
    for key in ("project", "entity", "name"):
        if not isinstance(settings.get(key), str) or not settings[key].strip():
            raise ValueError(f"Set wandb.{key} when enabling W&B")
    return settings


def start_run(cfg, resume_from, rank, world_size, stack, *, local_rank=None):
    settings = options(cfg)
    if rank != 0 or settings is None:
        return None, None

    # SDK import and startup must preserve the training and restored sampler RNGs.
    import random

    import numpy as np
    import torch

    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        devices = [] if local_rank is None else [local_rank]
        with torch.random.fork_rng(devices=devices):
            return _init_run(cfg, settings, resume_from, world_size, stack)
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


def _init_run(cfg, settings, resume_from, world_size, stack):
    try:
        import wandb
    except ModuleNotFoundError as exc:
        if exc.name != "wandb":
            raise
        raise RuntimeError(
            "W&B tracking requires wandb. Run "
            "'python -m pip install -r requirements-oss10-wandb.txt' "
            "or set wandb.enabled=false."
        ) from exc

    sdk = wandb.setup().settings
    if sdk.mode != "online":
        raise ValueError(
            "Run recovery needs WANDB_MODE=online. Set wandb.enabled=false for local metrics only."
        )
    target = dict(
        project=settings["project"],
        entity=settings["entity"],
        base_url=sdk.base_url.rstrip("/"),
    )
    if resume_from:
        state = json.loads((Path(resume_from) / "trainer.json").read_text())
        previous = state.get("wandb_run") or {}
        if not previous.get("id") or any(
            previous.get(k) != v for k, v in target.items()
        ):
            raise ValueError(
                "Missing W&B run ID or mismatched server, entity or project in checkpoint"
            )
        run_id = previous["id"]
    else:
        run_id = secrets.token_hex(6)

    # Keep private paths, calibration tables and credentials out of the run config.
    params = {
        k: cfg[k]
        for k in (
            "seed",
            "train_fraction",
            "resolution",
            "num_training_steps",
            "warmup_steps",
            "learning_rate",
            "weight_decay",
            "max_grad_norm",
            "gradient_accumulation_steps",
            "micro_batch_size",
            "save_interval",
            "eval_interval",
            "eval_samples_per_rank",
            "cpu_offload",
        )
        if k in cfg
    }
    params.update(
        model="WALL-OSS-1.0",
        task="B",
        world_size=world_size,
        global_batch_size=world_size
        * cfg.get("micro_batch_size", 1)
        * cfg.get("gradient_accumulation_steps", 1),
    )
    run = stack.enter_context(
        wandb.init(
            project=target["project"],
            entity=target["entity"],
            name=settings["name"],
            id=run_id,
            resume="must" if resume_from else "never",
            config=params,
            mode="online",
            save_code=False,
            settings=wandb.Settings(disable_git=True, console="off"),
        )
    )
    if run.id != run_id or (resume_from and not run.resumed):
        raise RuntimeError("W&B did not attach to the requested run")
    identity = dict(target, id=run.id)
    path = Path(cfg["output_dir"]) / "wandb_run.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(identity, indent=2) + "\n")
    tmp.replace(path)
    LOG.info(
        "WANDB_READY id=%s resumed=%s next_step=%s url=%s",
        run.id,
        run.resumed,
        run.step,
        run.url,
    )
    return run, identity


def log_step(run, step, train=None, validation=None):
    # The server can be ahead of the last durable checkpoint after a crash.
    if run is None or step < run.step:
        return
    metrics = {"train/global_step": step}
    if train is not None:
        for key in (
            "loss",
            "lr",
            "seconds",
            "peak_allocated_gib",
            "S_head_update_l2",
            "R_head_update_l2",
        ):
            metrics[f"train/{key}"] = train[key]
        for key in (
            "t_data",
            "t_fwd",
            "t_bwd",
            "t_step",
            "samples_per_sec",
            "peak_vram_allocated_gib",
            "peak_vram_reserved_gib",
        ):
            if key in train:
                metrics[f"train/{key}"] = train[key]
        for key, value in train["gradient_norms"].items():
            metrics[f"gradients/{key}"] = value
        for index, count in enumerate(train["source_counts"]):
            metrics[f"data/source_{index}_count"] = count
    if validation is not None:
        metrics["validation/loss"] = validation["validation_loss"]
        metrics["validation/samples"] = validation["samples"]
    for split, record in (("train", train), ("validation", validation)):
        if record is not None:
            for name, value in record.get("loss_breakdown", {}).items():
                metrics[f"{split}/{name}"] = value
    run.log(metrics, step=step, commit=True)
