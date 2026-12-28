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
    if state["contract"] != contract or state["world_size"] != dist.get_world_size():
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
