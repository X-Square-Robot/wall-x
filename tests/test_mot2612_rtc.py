"""Committed trajectories are physical, bounded and private to one session."""

from types import SimpleNamespace

import numpy as np
import pytest

from wall_x.inference.mot2612 import form2, rtc
from wall_x.inference.mot2612.protocol import RequestError


def plan(shift=0):
    commands = np.arange(32 * 14, dtype=np.float32).reshape(32, 14) / 1e3 + shift
    follow = np.arange(32 * 26, dtype=float).reshape(32, 26)
    return rtc.Plan(0.0, ("arms",), commands, follow, {})


def test_anchor_and_alignment():
    prev = plan()
    rows = prev.commands[6:11].copy()
    p = prev.resolve(rows, 4)
    assert p.delay == 4
    np.testing.assert_array_equal(p.commands, prev.commands[5:10])
    np.testing.assert_array_equal(p.follow, prev.follow[5:10])
    p.follow[:] = 0
    assert prev.follow[6].any()
    rows[-1, 1] += 0.01
    with pytest.raises(RequestError, match="unique"):
        prev.resolve(rows, 4)
    with pytest.raises(RequestError):
        prev.resolve(rows[:2], 4)
    rows[0, 0] = np.nan
    with pytest.raises(RequestError):
        prev.resolve(rows, 4)
    prev.commands[:] = 0
    with pytest.raises(RequestError):
        prev.resolve(prev.commands[1:4], 2)


def test_returned_fields_and_padding():
    prev = plan()
    rows = np.vstack((prev.commands[1:], prev.commands[-1]))
    actions = {}
    for i, k in enumerate(form2.ARMS):
        a = rows[:, i * 7 : (i + 1) * 7]
        actions[k] = dict(position=a[:, :3], rotation_rpy=a[:, 3:6], gripper=a[:, 6])
    prev.body["lift"] = np.arange(31)
    actions["lift"] = [*range(31), 30]
    prefix = prev.resolve(actions, 2)
    np.testing.assert_array_equal(prefix.body["lift"], [0, 1])
    actions["lift"][1] = 9
    with pytest.raises(RequestError):
        prev.resolve(actions, 2)


def test_ttl_isolation_and_recovery(monkeypatch):
    cache = rtc.Plans(4, ttl=3)
    cache.entries.update(a=plan(), b=plan(1))
    monkeypatch.setattr(rtc.time, "monotonic", lambda: 2.0)
    request = dict(
        session_id="a",
        use_rtc=True,
        inference_delay=2,
        executed_trajectory=cache.entries["a"].commands[2:10],
    )
    for sid in ("b", "unknown"):
        with pytest.raises(RequestError) as error:
            cache.begin(dict(request, session_id=sid), ("arms",))
        assert error.value.code == "rtc_prefix_mismatch"
    for d in (True, 1.5, 0, 5):
        with pytest.raises(RequestError):
            cache.begin(dict(request, inference_delay=d), ("arms",))
    with pytest.raises(RequestError):
        cache.begin(request.copy(), ("full",))
    assert cache.begin(request.copy(), ("arms",)).delay == 2
    monkeypatch.setattr(rtc.time, "monotonic", lambda: 3.0)
    with pytest.raises(RequestError):
        cache.begin(request, ("arms",))
    assert not cache.entries


def test_delay_cap_and_unverified_finetunes():
    cfg = SimpleNamespace(rtc_max_delay=7, rtc_prob=0.5, row_pin_prob=1)
    assert rtc.trained_limit({}, cfg, 32) == 6
    assert rtc.trained_limit(dict(finetune_step=1), cfg, 32) == 0
    assert (
        rtc.trained_limit(dict(finetune_step=1, trained_max_inference_delay=2), cfg, 32)
        == 2
    )
    cfg.row_pin_prob = 0
    assert rtc.trained_limit({}, cfg, 32) == 0
