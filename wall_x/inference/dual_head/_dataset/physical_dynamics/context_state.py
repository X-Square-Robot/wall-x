"""Optional per-dataset masking of the model-facing absolute G context.

This does not change S/R targets, relative motion history, or raw anchors used
to reconstruct predictions. Absent configuration preserves the release behavior.
"""

from collections.abc import Mapping

import numpy as np

from wall_x.inference.dual_head._dataset.physical_dynamics.fetch import G_DIM


def normalize_g_keep_dims_by_dataset(value):
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("g_keep_dims_by_dataset must be a mapping")
    result = {}
    for dataset, dims in value.items():
        if not isinstance(dataset, str) or not dataset:
            raise ValueError(
                "g_keep_dims_by_dataset keys must be nonempty dataset names"
            )
        if not isinstance(dims, (list, tuple)):
            raise ValueError("g_keep_dims_by_dataset values must be dimension lists")
        if any(
            not isinstance(dim, int) or isinstance(dim, bool) or not 0 <= dim < G_DIM
            for dim in dims
        ):
            raise ValueError(
                f"g_keep_dims_by_dataset dimensions must be integers in [0, {G_DIM})"
            )
        if len(set(dims)) != len(dims):
            raise ValueError(
                "g_keep_dims_by_dataset must not contain duplicate dimensions"
            )
        result[dataset] = tuple(dims)
    return result


def mask_g_context(payload, keep_dims):
    """Intersect validity and zero hidden values; raw G/anchor remain diagnostic.

    Both values and mask must be changed: pd_g / cb_g embeds their concatenation directly.
    G slots 9/19 are grippers and slot 38 is model_dt, not a pose state.
    """
    if keep_dims is None:
        return
    keep = np.zeros(G_DIM, dtype=bool)
    keep[list(keep_dims)] = True
    payload["G_mask"] = np.asarray(payload["G_mask"], dtype=bool) & keep
    payload["G_n"] = np.where(payload["G_mask"], payload["G_n"], 0.0)
