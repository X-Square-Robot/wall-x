"""Portable RNG snapshots for both trainers, with restricted legacy reads."""

import random

import numpy as np
import torch


def capture_rng():
    name, keys, index, has_gauss, cached = np.random.get_state()
    state = {
        "torch": torch.get_rng_state(),
        "numpy": (name, keys.tolist(), index, has_gauss, cached),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def restore_rng(path):
    # Older snapshots serialized NumPy's uint32 MT19937 array. Never fall
    # back to unrestricted pickle, even for pre-migration snapshots.
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:
        from numpy.core.multiarray import _reconstruct

    legacy = [np.ndarray, np.dtype, type(np.dtype("uint32"))]
    for module in ("numpy.core.multiarray", "numpy._core.multiarray"):
        legacy.append((_reconstruct, module + "._reconstruct"))
    with torch.serialization.safe_globals(legacy):
        state = torch.load(path, map_location="cpu", weights_only=True)
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "python" in state:
        random.setstate(state["python"])
