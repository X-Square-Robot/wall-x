"""Load the dual-arm desktop PD normalizer from the portable inference bundle."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from wall_x.embodiments import get_embodiment
from wall_x.inference.dual_head._dataset.physical_dynamics.normalizer import (
    MasterStatsNormalizer,
)
from wall_x.inference.dual_head._dataset.physical_dynamics.processor_hook import (
    PhysicalDynamicsSampler,
)
from wall_x.inference.dual_head.bundle import sha256
from wall_x.robot_types import TELETWIN


def load_normalizer(checkpoint_path, embodiment=TELETWIN):
    from wall_x.inference.mot2612.bundle import model_directory, read_manifest

    checkpoint = model_directory(checkpoint_path)
    files = read_manifest(checkpoint)["files"]
    config = yaml.safe_load((checkpoint / "data_config.yml").read_text())
    settings = config["dataset"]["processors"]["action"]["params"]["cerebellum"]
    defaults = {
        "stats_file": "stats/state.json",
        "propri_stats_path": "stats/history.json",
        "propri_by_end_effector": True,
        "norm_floor": {"pos": 0.005, "rot": 0.1, "grip": 0.001},
        "history_stats": "independent",
        "grip_repr": "s_abs_r_abs",
        "r_repr": "master",
        "zero_center_smooth": True,
        "smooth_passes": 8,
        "master_stats": {
            "enabled": True,
            "path": "stats/master.json",
            "mode": "floor_max",
            "pose_only": True,
        },
        "tail": {
            "enabled": True,
            "stats_path": "stats/tail.json",
            "floor": {"velocity": 0.05, "height": 0.01, "head": 0.02},
        },
    }
    for section in ("master_stats", "tail"):
        if any(key in settings.get(section, {}) for key in ("paths", "stats_files")):
            raise ValueError("Expected one packaged statistics file per source")
    for key, value in settings.items():
        if isinstance(defaults.get(key), dict):
            defaults[key].update(value)
        elif key in defaults:
            defaults[key] = value
    hashes = {}
    for section, key in (
        (defaults, "stats_file"),
        (defaults, "propri_stats_path"),
        (defaults["master_stats"], "path"),
        (defaults["tail"], "stats_path"),
    ):
        name = section[key]
        if name not in files or Path(name).parts[0] != "stats":
            raise ValueError(f"Expected a packaged statistics file: {name}")
        path = checkpoint / name
        hashes[name] = sha256(path)
        if hashes[name] != files[name]:
            raise ValueError(f"Statistics checksum mismatch: {name}")
        section[key] = str(path)
    sampler = PhysicalDynamicsSampler(defaults)
    profile = get_embodiment(embodiment)
    norm = sampler.normalizer_for(*profile.scope)
    if not isinstance(norm, MasterStatsNormalizer) or not np.array_equal(
        norm.full, np.arange(-4, 33)
    ):
        raise ValueError(
            "WALL-OSS-1.0 needs dedicated master statistics for offsets -4..32"
        )
    for key in ("S", "M", "G"):
        span = getattr(norm, key + "_span")
        if not (
            np.isfinite(getattr(norm, key + "_lo")).all()
            and np.isfinite(span).all()
            and (span > 0).all()
        ):
            raise ValueError(f"Invalid {key} normalization span")
    norm.asset_hashes = hashes
    norm.asset_scope = profile.scope
    return norm


def same_scales(left, right):
    """Permit repackaged statistics only when every numerical scale matches."""
    return all(
        k in left and k in right and left[k] == right[k]
        for k in ("state", "embodiment", "end_effector")
    )


def snapshot(norm):
    family, tool = getattr(norm, "asset_scope", get_embodiment(TELETWIN).scope)
    return {
        "sha256": getattr(norm, "asset_hashes", {}),
        "embodiment": family,
        "end_effector": tool,
        "state": {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in norm.state_dict().items()
        },
    }
