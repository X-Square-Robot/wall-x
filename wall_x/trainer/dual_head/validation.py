"""Deterministic held-out PD loss; independent of training sampler/RNG state."""

import json
import logging

import numpy as np
import torch
import torch.distributed as dist

from .metrics import LossBreakdown
from .samples import move_to_device

LOG = logging.getLogger(__name__)


@torch.no_grad()
def evaluate(model, make_batch, dataset, config, output, step):
    """Measure fixed-noise Task-B loss, not closed-loop robot task success."""
    per_rank = int(config.get("eval_samples_per_rank", 16))
    if per_rank <= 0 or not len(dataset):
        raise ValueError("Validation needs positive sample count and held-out data")
    rank, world = dist.get_rank(), dist.get_world_size()
    count = per_rank * world
    if count > len(dataset):
        raise ValueError("Validation sample count exceeds held-out anchors")
    indices = np.linspace(0, len(dataset) - 1, count, dtype=np.int64)[rank::world]
    was_training = model.training
    device = torch.cuda.current_device()
    losses = torch.zeros(2, device="cuda", dtype=torch.float64)
    breakdown = LossBreakdown(losses.device)
    try:
        model.eval()
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(
                int(config.get("seed", getattr(dataset, "seed", 42))) + rank
            )
            for index in indices:
                sample = dataset[int(index)]
                batch = move_to_device(make_batch(sample), torch.device("cuda", device))
                result = model(**batch)
                if not torch.isfinite(result.loss):
                    raise FloatingPointError("Non-finite held-out loss")
                losses[0] += result.loss.double()
                losses[1] += 1
                breakdown.add(result)
        dist.all_reduce(losses)
        record = {
            "step": step,
            "validation_loss": (losses[0] / losses[1]).item(),
            "loss_breakdown": breakdown.reduce_and_reset(),
            "samples": int(losses[1].item()),
            "task": "B",
            "metric": "native_weighted_PD_x_prediction_loss",
            "noise_seed": int(config.get("seed", getattr(dataset, "seed", 42))),
        }
        if rank == 0:
            with (output / "validation.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            LOG.info("VALIDATION %s", json.dumps(record))
        return record
    finally:
        model.train(was_training)
