"""Training sample identity must not depend on prefetch depth or iterator restarts."""

import numpy as np
import pytest
from torch.utils.data import DistributedSampler

from wall_x.trainer.mot2612.loader import EpochSampler, make_loader


class Anchors:
    def __len__(self):
        return 67

    def __getitem__(self, key):
        epoch, index = key
        return [
            epoch,
            index,
            int(np.random.default_rng(epoch * len(self) + index).integers(10000)),
        ]


@pytest.mark.parametrize("workers", [0, 2, 4])
def test_consumed_cursor_and_persistent_epochs(workers):
    dataset = Anchors()
    options = dict(
        num_workers=workers,
        persistent_workers=True,
        prefetch_factor=3,
        pin_memory=False,
    )
    kwargs = dict(num_replicas=2, rank=1, seed=55)
    original = DistributedSampler(dataset, drop_last=True, **kwargs)
    sampler = EpochSampler(dataset, accumulation=4, **kwargs)
    loader = make_loader(dataset, sampler, options)
    for epoch in [0, 1]:
        original.set_epoch(epoch)
        expected = [dataset[epoch, i] for i in list(original)[:32]]
        sampler.resume(epoch, 0)
        it = iter(loader)
        assert [next(it) for _ in range(8)] == expected[:8]
        # Work already queued beyond the last completed optimizer step is discarded.
        sampler.resume(epoch, 8)
        assert list(loader) == expected[8:]
        sampler.resume(epoch, 32)
        assert list(loader) == []
    for cursor in (2, 36, -4):
        with pytest.raises(ValueError, match="cursor"):
            sampler.resume(1, cursor)


@pytest.mark.parametrize(
    "config",
    [
        dict(num_workers=-1),
        dict(num_workers=1, prefetch_factor=0),
        dict(pin_memory="yes"),
        dict(unknown=True),
    ],
)
def test_invalid_loader(config):
    dataset = Anchors()
    sampler = EpochSampler(dataset, seed=2, accumulation=1, rank=0, num_replicas=1)
    with pytest.raises(ValueError):
        make_loader(dataset, sampler, config)
