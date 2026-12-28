"""Load the dual-arm desktop PD normalizer from the portable inference bundle."""

from __future__ import annotations

import numpy as np

from wall_x.inference.dual_head._dataset.physical_dynamics.normalizer import (
    MasterStatsNormalizer,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.processor_hook import (
    PhysicalDynamicsSampler,
)
from wall_x.inference.dual_head.bundle import sha256

from .data import EMBODIMENT, END_EFFECTOR

# The portable names omit the recipe version. In particular, the older
# propri table without the umi152 suffix is not interchangeable.
V24_2 = {
    "master_stats.json": "58af90a600732caa2b141b75668f7fdd94a80aff15c7e8e2b3045e8009e4fc2f",
    "physical_dynamics_stats.json": "51a7c2372da7b4d38606de29612a9d2c39e0bbda48f7afa4688e5202c376dbf7",
    "propri_stats.json": "135cde1ada5bec2e13d3c08d87259988949882f384fab19a3053e17f3e2cf125",
    "tail_stats.json": "49e432b0b48c2b814ea61573f52809d311e8d061ce22332d9893f3d756f10e2a",
}


# Canonical desktop subset of the same tables, without pretraining metadata.
DESKTOP_V24_2 = {
    "master_stats.json": "85a160728d2947c8c9637636f6b5811ae8272b03df0785969f3e47e125898013",
    "physical_dynamics_stats.json": "3b89dfd697a2d01d5546a71071cd19a26d8eabcf8779354f9f866b1619b4b02f",
    "propri_stats.json": "445827ac2cdda3cf9881b1a0eee28e62e9e91f4005d010a65943cc1ae4cee750",
    "tail_stats.json": "d630c3446e0aaf1c165959b8403c844e3b9db82b08eaa2e68717597450a63430",
}


def load_normalizer(checkpoint_path):
    from wall_x.inference.mot2612.bundle import model_directory, read_manifest

    checkpoint = model_directory(checkpoint_path)

    manifest = read_manifest(checkpoint)
    return _desktop_normalizer(
        checkpoint / "stats",
        DESKTOP_V24_2 if manifest["format"] == 2 else V24_2,
        {
            "physical_dynamics_stats.json": "state.json",
            "master_stats.json": "master.json",
            "propri_stats.json": "history.json",
            "tail_stats.json": "tail.json",
        },
    )


def _desktop_normalizer(root, hashes, names):
    for name, expected in hashes.items():
        if sha256(root / names[name]) != expected:
            raise ValueError(f"WALL-OSS-1.0 v24_2 statistics mismatch: {name}")

    sampler = PhysicalDynamicsSampler(
        {
            "stats_file": str(root / names["physical_dynamics_stats.json"]),
            "propri_stats_path": str(root / names["propri_stats.json"]),
            "propri_by_end_effector": True,
            "norm_floor": {"pos": 0.005, "rot": 0.1, "grip": 0.001},
            "history_stats": "independent",
            "grip_repr": "s_abs_r_abs",
            "r_repr": "master",
            "zero_center_smooth": True,
            "smooth_passes": 8,
            "master_stats": {
                "enabled": True,
                "path": str(root / names["master_stats.json"]),
                "mode": "floor_max",
                "pose_only": True,
            },
            "tail": {
                "enabled": True,
                "stats_path": str(root / names["tail_stats.json"]),
                "floor": {"velocity": 0.05, "height": 0.01, "head": 0.02},
            },
        }
    )
    norm = sampler.normalizer_for(EMBODIMENT, END_EFFECTOR)
    if not isinstance(norm, MasterStatsNormalizer) or not np.array_equal(
        norm.full, np.arange(-4, 33)
    ):
        raise ValueError(
            "WALL-OSS-1.0 needs dedicated master statistics for offsets -4..32"
        )
    for key in ("S", "M", "G"):
        lo = getattr(norm, key + "_lo")[..., [9, 19]]
        span = getattr(norm, key + "_span")[..., [9, 19]]
        if not (np.all(lo == 0) and np.allclose(span, 1.52, atol=1e-7, rtol=0)):
            raise ValueError(f"Invalid {key} gripper-G normalization")
    return norm


def snapshot(norm):
    """Record scales and their original recipe identity, shared by both layouts.

    The public subset has separate on-disk checksums. Its scales and original
    v24_2 provenance must stay identical for existing cache fingerprints.
    """
    return {
        "version": "v24_2",
        "sha256": V24_2,
        "embodiment": EMBODIMENT,
        "end_effector": END_EFFECTOR,
        "state": {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in norm.state_dict().items()
        },
    }
