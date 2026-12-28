"""Resume from consumed samples, independent of DataLoader read-ahead."""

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
        batch_size=None,
        sampler=sampler,
        generator=torch.Generator().manual_seed(sampler.seed),
        **options,
    )
