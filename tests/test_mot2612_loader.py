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


class LayoutAnchors:
    from types import SimpleNamespace

    ends = np.cumsum([150, 210, 100, 500])
    data = SimpleNamespace(fps=20)
    cfg = SimpleNamespace(
        horizons=(8, 16, 32),
        horizon_probs=(1 / 3,) * 3,
        hist_lens=(0, 2, 4),
        hist_probs=(0.35, 0.25, 0.4),
        L_max=4,
    )

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, key):
        return key


@pytest.mark.parametrize("micro", [2, 4, 8])
def test_layout_global_shards(micro):
    from wall_x.trainer.mot2612.loader import LayoutSampler

    ds = LayoutAnchors()
    ranks = []
    for rank, workers in enumerate([0, 2, 4]):
        sampler = LayoutSampler(ds, 13, 2, micro, num_replicas=3, rank=rank)
        loader = make_loader(
            ds, sampler, {"num_workers": workers, "persistent_workers": True}
        )
        sampler.resume(0, 0)
        batches = list(loader)
        sampler.resume(0, 2 * micro)
        assert list(loader) == batches[2:]
        sampler.resume(1, 0)
        assert list(loader) != batches
        assert len(batches) % 2 == 0
        ranks.append(batches)
    seen = set()
    for batches in zip(*ranks, strict=True):
        assert len({item[2:] for batch in batches for item in batch}) == 1
        for batch in batches:
            assert len(batch) == micro
            for epoch, idx, h, history in batch:
                ep = np.searchsorted(ds.ends, idx, side="right")
                assert epoch == 0 and idx not in seen
                assert idx - (ds.ends[ep - 1] if ep else 0) >= history * 0.674
                assert ds.ends[ep] + 7 - idx >= h * 0.674
                seen.add(idx)


def test_tip_sample_mean_gradient():
    import torch

    from wall_x.model.physical_dynamics.loss import mean_valid_samples

    x = torch.tensor([1.0, 3.0, 5.0], requires_grad=True)
    counts = torch.tensor([2.0, 8.0, 0.0])
    result = mean_valid_samples(x.square() * counts, counts)
    assert result.item() == 5.0
    assert torch.equal(torch.autograd.grad(result, x)[0], torch.tensor([1.0, 3.0, 0.0]))
    assert mean_valid_samples(x, torch.zeros_like(counts)).item() == 0.0


def test_legacy_resume_only_allows_loader_changes():
    from wall_x.trainer.dual_head.checkpointing import (
        _resume_contract,
        sampler_contract,
    )

    old = {"config": {"gradient_accumulation_steps": 4}, "data_fingerprint": "abc"}
    new = {
        "config": {
            **old["config"],
            "micro_batch_size": 1,
            "dataloader": {"num_workers": 4},
        },
        "data_fingerprint": "abc",
    }
    assert _resume_contract(old) == _resume_contract(new)
    assert sampler_contract(old) == sampler_contract(new)
    new["config"]["micro_batch_size"] = 4
    assert _resume_contract(old) != _resume_contract(new)
    assert sampler_contract(old) != sampler_contract(new)
