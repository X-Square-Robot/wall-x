"""Rank-zero publication and retention of completed training artifacts."""

import logging
import re
import shutil
from datetime import timedelta

import torch.distributed as dist

from .export import export

LOG = logging.getLogger(__name__)


def save_group(cfg, stack):
    """Wait on CPU while rank zero copies and verifies large packages."""
    if not cfg.get("export_every_save") and cfg.get("keep_last_checkpoints") is None:
        return None
    group = dist.new_group(backend="gloo", timeout=timedelta(hours=6))
    stack.callback(dist.destroy_process_group, group)
    return group


def _prune(current, keep):
    steps = sorted(
        (
            path
            for path in current.parent.iterdir()
            if re.fullmatch(r"step_[0-9]{6,}", path.name)
            and not path.is_symlink()
            and path.is_dir()
        ),
        key=lambda path: (int(path.name[5:]), path.name),
    )
    for path in steps[:-keep]:
        if path != current and not path.is_symlink():
            shutil.rmtree(path)
            LOG.info("PRUNE_CHECKPOINT %s", path)


def _export(step, out):
    if out.is_symlink() or out.parent.is_symlink():
        raise ValueError(f"Refusing to publish through a symbolic link: {out}")
    if out.exists() and not (out / "mot.json").is_file():
        raise FileExistsError(f"Refusing to replace a non-package directory: {out}")
    export(step=step, out=out, overwrite=True)


def after_save(cfg, step, rank, group):
    """Called on every rank after save_checkpoint's final success barrier."""
    if group is None:
        return
    failure = [None]
    if rank == 0:
        try:
            if not (step / "_SUCCESS").is_file():
                raise ValueError(f"Incomplete checkpoint: {step}")
            if cfg.get("export_every_save"):
                out = step.parent / "inference" / step.name
                _export(step, out)
                LOG.info("EXPORT_OK %s", out)
            keep = cfg.get("keep_last_checkpoints")
            if keep is not None:
                _prune(step, keep)
        except Exception as exc:
            LOG.exception("Checkpoint publication failed")
            failure[0] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(failure, src=0, group=group)
    if failure[0]:
        raise RuntimeError(f"Post-save operation failed for {step}: {failure[0]}")
    dist.barrier(group=group)


def export_final(step):
    out = step.parent / "final"
    _export(step, out)
    LOG.info("FINAL_EXPORT_OK %s", out)
