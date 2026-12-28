"""Logical identity of an episode for table lookups, deterministic seeds, and camera remapping.

A catalog may relocate an episode's assets to an isolated copy (``Episode.path``, e.g. the UMI
extrinsic-repair shadow tree) while keeping the original directory in ``Episode.identity_path``.
I/O must use ``path``; every lookup keyed by the episode (per-episode tables, robot id / date
parsed from the directory, crc32 seeds) must use :func:`logical_path` so a relocated copy behaves
like the original.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, Optional


def logical_path(episode: Any) -> Optional[str]:
    """``identity_path`` when set, else ``path`` (``None`` for an object with neither)."""
    return getattr(episode, "identity_path", None) or getattr(episode, "path", None)


def apply_cam_mapping_override(
    cam_mapping: Optional[Mapping[str, str]],
    episode_type: Optional[str],
    overrides: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, str]]:
    """Apply optional per-``episode_type`` camera stem / logical-view overrides.

    Supports two configuration forms under ``overrides[episode_type]``:
    - Structured form: ``{"file_remap": {"camera_top": "camera_front"}, "view_remap": {"camera_top": "top_view"}}``
    - Shorthand view-remap form: ``{"camera_top": "top_view"}`` (remaps the logical
      view for matching camera file stem or existing logical view).
    """
    if cam_mapping is None or not overrides or not episode_type:
        return dict(cam_mapping) if isinstance(cam_mapping, Mapping) else cam_mapping
    spec = overrides.get(str(episode_type))
    if not isinstance(spec, Mapping) or not spec:
        return dict(cam_mapping)
    has_structured = isinstance(spec.get("file_remap"), Mapping) or isinstance(
        spec.get("view_remap"), Mapping
    )
    file_remap = dict(spec.get("file_remap") or {}) if has_structured else {}
    view_remap = dict(spec.get("view_remap") or {}) if has_structured else dict(spec)
    out: Dict[str, str] = {}
    for raw_stem, raw_view in cam_mapping.items():
        new_stem = str(file_remap.get(raw_stem, raw_stem))
        if raw_stem in view_remap:
            new_view = str(view_remap[raw_stem])
        elif new_stem in view_remap:
            new_view = str(view_remap[new_stem])
        elif raw_view in view_remap:
            new_view = str(view_remap[raw_view])
        else:
            new_view = str(raw_view)
        out[new_stem] = new_view
    return out


__all__ = ["logical_path", "apply_cam_mapping_override"]
