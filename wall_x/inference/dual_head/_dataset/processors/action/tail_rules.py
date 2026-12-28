"""Chassis-velocity glitch rule for tail cleaning (pure numpy, no dataset imports).

2609 data (09-30 / 10-01): EX001 wheel odometry emits isolated 1-3 frame spikes where one wheel's
reading jumps (vx / wz = 0.2075, half the wheel base; up to 66 m/s / 318 rad/s), while real driving
reaches 0.5-0.8 m/s for seconds.  A per-frame magnitude limit cannot tell the two apart: at 0.5 m/s
it interpolates real driving away.  A spike is instead a short run of frames that leaves the local
running median and comes back:

* ``running_median``: centred median over 2 * half + 1 frames, NaN-padded at the edges (an edge
  frame is never its own neighbourhood);
* ``spike_frames``: frames deviating from that median by more than ``jump`` in any component, in
  runs of at most ``max_len`` frames (a run longer than ``half`` frames moves the median itself, so
  sustained motion never qualifies), plus every non-finite frame and every frame beyond the
  physical ``hard`` limits whatever its run length.
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np


def running_median(a: np.ndarray, half: int) -> np.ndarray:
    """Centred NaN-aware running median of a [T, d] array over 2 * half + 1 frames."""
    a = np.asarray(a, dtype=np.float64)
    T = len(a)
    if T == 0 or half <= 0:
        return a.copy()
    pad = np.full((half,) + a.shape[1:], np.nan)
    w = np.lib.stride_tricks.sliding_window_view(
        np.concatenate([pad, a, pad]), 2 * half + 1, axis=0
    )
    with warnings.catch_warnings():  # a window of only missing frames -> NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(w, axis=-1)


def _runs(mask: np.ndarray):
    """(start, length) of the runs of True in a 1-D bool array."""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    d = np.diff(m.astype(np.int8))
    st = np.flatnonzero(d == 1)
    return st, np.flatnonzero(d == -1) - st


def spike_frames(
    v: np.ndarray,
    jump: Sequence[float],
    half: int = 4,
    max_len: int = 3,
    hard: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Bool [T]: glitch frames of a [T, d] velocity stream (see the module docstring)."""
    v = np.asarray(v, dtype=np.float64).reshape(len(v), -1)
    finite = np.isfinite(v).all(-1)
    bad = ~finite
    if hard is not None:
        bad |= (np.abs(np.nan_to_num(v)) > np.asarray(hard, dtype=np.float64)).any(-1)
    vv = np.where(finite[:, None], v, np.nan)
    med = running_median(vv, half)
    dev = np.abs(vv - med)
    with np.errstate(invalid="ignore"):
        far = (np.nan_to_num(dev) > np.asarray(jump, dtype=np.float64)).any(-1) & finite
    st, ln = _runs(far)
    for s, n in zip(st, ln):
        if n <= max_len:
            bad[s : s + n] = True
    return bad
