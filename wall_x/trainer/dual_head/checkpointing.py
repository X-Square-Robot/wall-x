"""Distributed training checkpoints: model, AdamW, scheduler and per-rank RNG."""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)


def sampler_contract(contract):
    micro = contract["config"].get("micro_batch_size", 1)
    return dict(
        mode="distributed" if micro == 1 else "same_layout",
        version=1,
        micro_batch_size=micro,
        cursor_unit="samples_per_rank",
    )


def training_config(config):
    """Publication and disk retention have no effect on parameter updates."""
    cfg = dict(config)
    for key in ("auto_export_final", "export_every_save", "keep_last_checkpoints"):
        cfg.pop(key, None)
    return cfg


def _resume_contract(contract):
    cfg = training_config(contract["config"])
    cfg.pop("dataloader", None)
    if "dataset" in cfg:
        # A new cache root is safe only with the same fingerprint and stats
        # (both remain mandatory fields in the outer resume contract).
        cfg.pop("data_cache", None)
    cfg.setdefault("micro_batch_size", 1)
    return dict(contract, config=cfg)


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    output,
    step,
    epoch,
    cursor,
    contract,
    *,
    wandb_run=None,
    trained_max_inference_delay=0,
):
    rank = dist.get_rank()
    folder = output / f"step_{step:06d}"
    if (folder / "_SUCCESS").exists():
        raise FileExistsError(f"Refusing to overwrite completed checkpoint: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    ms, opt = get_state_dict(model, optimizer)
    dcp.save({"model": ms, "optimizer": opt}, checkpoint_id=str(folder / "distributed"))
    torch.save(
        {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
        folder / f"rng_rank_{rank}.pt",
    )
    if rank == 0:
        torch.save(scheduler.state_dict(), folder / "scheduler.pt")
        (folder / "trainer.json").write_text(
            json.dumps(
                {
                    "step": step,
                    "epoch": epoch,
                    "cursor": cursor,
                    "trained_max_inference_delay": trained_max_inference_delay,
                    "sampler": sampler_contract(contract),
                    "contract": contract,
                    **({"wandb_run": wandb_run} if wandb_run else {}),
                    "world_size": dist.get_world_size(),
                },
                indent=2,
            )
        )
    dist.barrier()
    if rank == 0:
        (folder / "_SUCCESS").write_text("complete\n")
    dist.barrier()
    return folder


def load_checkpoint(model, optimizer, scheduler, path, contract):
    path = Path(path)
    if not (path / "_SUCCESS").exists():
        raise ValueError("Checkpoint is incomplete")
    state = json.loads((path / "trainer.json").read_text())
    legacy = sampler_contract({"config": {}})
    if state.get("sampler", legacy) != sampler_contract(contract):
        raise ValueError("Checkpoint sampler does not match")
    if (
        _resume_contract(state["contract"]) != _resume_contract(contract)
        or state["world_size"] != dist.get_world_size()
    ):
        raise ValueError(
            "Resume requires the same model, dataset, optimizer, sampler and world size"
        )
    ms, opt = get_state_dict(model, optimizer)
    reader = dcp.FileSystemReader(str(path / "distributed"))
    metadata = reader.read_metadata()
    # AdamW creates moments lazily. get_state_dict on a fresh optimizer creates
    # placeholders for all parameters, including parameters unused by the current objective.
    # Request only the optimizer states that were actually saved; model loading
    # remains strict and never permits missing model tensors.
    saved_states = {
        parts[2]
        for parts in metadata.planner_data.values()
        if len(parts) > 2 and parts[:2] == ("optimizer", "state")
    }
    if not saved_states or not saved_states.issubset(opt["state"]):
        raise ValueError("Saved optimizer parameter names do not match this model")
    opt["state"] = {name: opt["state"][name] for name in sorted(saved_states)}
    loaded = {"model": ms, "optimizer": opt}
    dcp.load(loaded, storage_reader=reader)
    set_state_dict(
        model,
        optimizer,
        model_state_dict=loaded["model"],
        optim_state_dict=loaded["optimizer"],
        options=StateDictOptions(strict=True),
    )
    scheduler.load_state_dict(torch.load(path / "scheduler.pt", weights_only=True))
    rng = torch.load(path / f"rng_rank_{dist.get_rank()}.pt", weights_only=False)
    torch.set_rng_state(rng["torch"])
    torch.cuda.set_rng_state(rng["cuda"])
    np.random.set_state(rng["numpy"])
    random.setstate(rng["python"])
    return state["step"], state["epoch"], state["cursor"]
