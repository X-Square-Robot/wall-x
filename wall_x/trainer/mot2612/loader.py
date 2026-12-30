"""Resume from consumed samples, independent of DataLoader read-ahead."""

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler


class EpochSampler(DistributedSampler):
    def __init__(self, dataset, seed, accumulation, **kwargs):
        super().__init__(dataset, shuffle=True, seed=seed, drop_last=True, **kwargs)
        self.cut = self.num_samples - self.num_samples % accumulation
        self.accumulation = accumulation
        if not self.cut:
            raise ValueError("Too few examples for accumulation and world size")
        self.cursor = 0

    def resume(self, epoch, cursor):
        if not 0 <= cursor <= self.cut or cursor % self.accumulation:
            raise ValueError("Invalid per-rank checkpoint cursor")
        self.set_epoch(epoch)
        self.cursor = cursor

    def __iter__(self):
        from itertools import islice

        for index in islice(super().__iter__(), self.cursor, self.cut):
            yield self.epoch, index

    def __len__(self):
        return self.cut - self.cursor


class LayoutSampler(EpochSampler):
    """Shuffle global batches before sharding, so every rank runs the same layout.

    One dataset fixes the embodiment, mask and synchronous Task B recipe.
    Only the effective future and history lengths vary between anchors.
    """

    def __init__(self, dataset, seed, accumulation, batch_size, **kwargs):
        super().__init__(dataset, seed, accumulation * batch_size, **kwargs)
        self.batch_size = batch_size
        self.plan = None

    def _plan(self, epoch):
        from wall_x.inference.dual_head._dataset.physical_dynamics.fetch import (
            MODEL_DT_SEC,
        )

        ds = self.dataset
        cfg = ds.cfg
        rng = np.random.default_rng([self.seed, epoch, 1])
        anchors = np.arange(len(ds))
        episodes = np.searchsorted(ds.ends, anchors, side="right")
        frame = anchors - np.r_[0, ds.ends[:-1]][episodes]
        remaining = ds.ends[episodes] - anchors + min(cfg.horizons) - 1
        dt = 1.0 if getattr(ds, "panda", False) else MODEL_DT_SEC * ds.data.fps
        h = np.asarray(cfg.horizons)
        cdf = np.cumsum(cfg.horizon_probs)
        allowed = np.searchsorted(h * dt, remaining, side="right")
        if not allowed.all():
            raise ValueError("Insufficient future frames for the shortest horizon")
        future = h[np.searchsorted(cdf, rng.random(len(ds)) * cdf[allowed - 1])]
        history = rng.choice(cfg.hist_lens, len(ds), p=cfg.hist_probs)
        history = np.minimum(
            history,
            np.searchsorted(np.arange(1, cfg.L_max + 1) * dt, frame, side="right"),
        )
        layout = future * (cfg.L_max + 1) + history
        size = self.num_replicas * self.batch_size
        groups = []
        for key in np.unique(layout):
            idx = np.flatnonzero(layout == key)
            rng.shuffle(idx)
            # No repeated examples. Drop incomplete global batches before sharding.
            full = idx[: len(idx) // size * size].reshape(
                -1, self.num_replicas, self.batch_size
            )
            groups.append(full[:, self.rank])
        batches = np.concatenate(groups)
        rng.shuffle(batches)
        indices = batches.ravel()
        cut = len(indices) // self.accumulation * self.accumulation
        if not cut:
            raise ValueError(
                "Too few equal-layout examples for the global batch; reduce micro_batch_size"
            )
        idx = indices[:cut]
        return np.column_stack((idx, future[idx], history[idx]))

    def resume(self, epoch, cursor):
        if self.plan is None or self.epoch != epoch:
            self.plan = self._plan(epoch)
            self.cut = len(self.plan)
        super().resume(epoch, cursor)

    def __iter__(self):
        if self.plan is None:
            self.resume(self.epoch, 0)
        for pos, (index, h, l_hist) in enumerate(self.plan[self.cursor :], self.cursor):
            key = (self.epoch, int(index), int(h), int(l_hist))
            if getattr(self.dataset.cfg, "rtc_prob", 0) > 0:
                key += (int(self.plan[pos - pos % self.batch_size, 0]),)
            yield key


def _keep_samples(samples):
    return samples


def make_loader(dataset, sampler, options):
    options = dict(options)
    if options.keys() - {
        "num_workers",
        "persistent_workers",
        "prefetch_factor",
        "pin_memory",
    }:
        raise ValueError("Unknown dataloader option")
    workers = options.get("num_workers", 0)
    for key in ("persistent_workers", "pin_memory"):
        if not isinstance(options.get(key, False), bool):
            raise ValueError(f"{key} must be a boolean")
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    if workers:
        factor = options.get("prefetch_factor", 2)
        if not isinstance(factor, int) or isinstance(factor, bool) or factor < 1:
            raise ValueError("prefetch_factor must be positive")
    else:
        options.pop("prefetch_factor", None)
        options.pop("persistent_workers", None)
    return DataLoader(
        dataset,
        batch_size=getattr(sampler, "batch_size", None),
        collate_fn=_keep_samples if isinstance(sampler, LayoutSampler) else None,
        sampler=sampler,
        generator=torch.Generator().manual_seed(sampler.seed),
        **options,
    )
