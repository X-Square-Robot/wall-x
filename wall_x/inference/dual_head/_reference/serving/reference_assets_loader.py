"""Resolve WALL-OSS-1.0 processor and dynamics files from the selected package."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

CACHE_SCHEMA_TAG = "desktop-v1"
PD_BLOCK_KEYS = ("physical_dynamics", "cerebellum")


def _cache_root() -> Path:
    explicit = os.environ.get("HARRIX_REFERENCE_CACHE_DIR", "").strip()
    if explicit:
        root = Path(explicit).expanduser()
    else:
        uid = getattr(os, "getuid", lambda: 0)()
        root = (
            Path(tempfile.gettempdir())
            / f"wall_x.inference.dual_head._reference_ref_cache_{uid}_{CACHE_SCHEMA_TAG}"
        )
    root.mkdir(parents=True, exist_ok=True)
    return root


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.chmod(tmp, 0o644)
    tmp.replace(dst)


def _atomic_write_text(dst: Path, text: str) -> None:
    _atomic_write_bytes(dst, text.encode("utf-8"))


def _resolve_existing_path(
    cur_val: Any,
    *,
    src_dir: Optional[Path] = None,
    ckpt_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve ``cur_val`` if it exists on disk, checking ``src_dir`` and ``ckpt_dir`` first for relative paths."""
    if not isinstance(cur_val, str) or not cur_val.strip():
        return None
    p = Path(cur_val).expanduser()
    if p.is_absolute():
        return p.resolve() if p.is_file() else None
    search_bases: List[Path] = []
    if src_dir is not None:
        search_bases.append(src_dir)
    if ckpt_dir is not None:
        search_bases.extend(
            [
                ckpt_dir,
                ckpt_dir / "assets",
                ckpt_dir.parent,
                ckpt_dir.parent / "assets",
                *sorted(ckpt_dir.parent.glob("assets-*")),
                ckpt_dir.parent.parent,
                ckpt_dir.parent.parent / "assets",
            ]
        )
    for base in search_bases:
        cand = base / p
        if cand.is_file():
            return cand.resolve()
    if p.is_file():
        return p.resolve()
    return None


def _collect_master_stats_paths(ms_obj: Any) -> List[Any]:
    if isinstance(ms_obj, str):
        return [ms_obj]
    if isinstance(ms_obj, dict) and ms_obj.get("enabled", True):
        out: List[Any] = [ms_obj.get("path")]
        if isinstance(ms_obj.get("paths"), list):
            out.extend(ms_obj["paths"])
        return out
    return []


def _collect_pd_block_paths(
    act_params: Dict[str, Any], glob_stats: Any = None
) -> List[Any]:
    required_paths: List[Any] = []
    for k in PD_BLOCK_KEYS:
        blk = act_params.get(k)
        if not isinstance(blk, dict):
            continue
        required_paths.extend(
            [
                blk.get("stats_file"),
                blk.get("propri_stats_path") or glob_stats,
                (
                    (blk.get("tail") or {}).get("stats_path")
                    if isinstance(blk.get("tail"), dict)
                    else None
                ),
                (
                    (blk.get("ctrl_params") or {}).get("table")
                    if isinstance(blk.get("ctrl_params"), dict)
                    and (blk.get("ctrl_params") or {}).get("enabled", True)
                    else None
                ),
                blk.get("residual_exclusions"),
                blk.get("embodiment_dof_spec_path"),
            ]
        )
        eds = blk.get("embodiment_dof_spec")
        if isinstance(eds, str):
            required_paths.append(eds)
        elif isinstance(eds, dict):
            required_paths.append(eds.get("path"))
        for list_k in ("stats_files", "propri_stats_files"):
            if isinstance(blk.get(list_k), list):
                required_paths.extend(blk[list_k])
        tail = blk.get("tail")
        if isinstance(tail, dict) and isinstance(tail.get("stats_files"), list):
            required_paths.extend(tail["stats_files"])
        required_paths.extend(_collect_master_stats_paths(blk.get("master_stats")))
        norm_blk = blk.get("normalizer")
        if isinstance(norm_blk, dict):
            required_paths.append(norm_blk.get("stats_file"))
            required_paths.append(norm_blk.get("propri_stats_path"))
            for list_k in ("stats_files", "propri_stats_files"):
                if isinstance(norm_blk.get(list_k), list):
                    required_paths.extend(norm_blk[list_k])
            required_paths.extend(
                _collect_master_stats_paths(norm_blk.get("master_stats"))
            )
    return required_paths


def _collect_all_data_config_paths(ds: Dict[str, Any]) -> List[Any]:
    procs = ds.get("processors") or {}
    act_params = (procs.get("action") or {}).get("params") or {}
    glob_stats = ((ds.get("globals") or {}).get("normalizer_config") or {}).get(
        "stats_file"
    )
    paths = _collect_pd_block_paths(act_params, glob_stats=glob_stats)
    for key in PD_BLOCK_KEYS:
        exclusions = (act_params.get(key) or {}).get("residual_exclusions")
        if isinstance(exclusions, str):
            paths.append(exclusions)
    if glob_stats:
        paths.append(glob_stats)
    # The desktop runtime uses processor settings, never the pretraining
    # repair, recording synchronization or per-robot gripper lookup tables.
    return paths


def resolve_portable_data_config_path(
    data_config_path: Optional[str],
    checkpoint_path: Optional[str] = None,
) -> str:
    """Resolve runtime files relative to the data YAML without modifying it."""
    checkpoint = Path(checkpoint_path).resolve() if checkpoint_path else None
    src = _resolve_existing_path(data_config_path, ckpt_dir=checkpoint)
    if src is None:
        raise FileNotFoundError(f"Missing WALL-OSS-1.0 data config: {data_config_path}")
    raw = src.read_text(encoding="utf-8")
    cfg = yaml.safe_load(raw)
    ds = cfg["dataset"]
    resolved = {}
    for path in _collect_all_data_config_paths(ds):
        if not isinstance(path, str) or not path:
            continue
        target = _resolve_existing_path(path, src_dir=src.parent, ckpt_dir=checkpoint)
        if target is None:
            raise FileNotFoundError(f"Missing runtime asset for {src}: {path}")
        resolved[path] = str(target)

    def relocate(value):
        if isinstance(value, dict):
            return {k: relocate(v) for k, v in value.items()}
        if isinstance(value, list):
            return [relocate(v) for v in value]
        if isinstance(value, str):
            return resolved.get(value, value)
        return value

    params = ds["processors"]["action"]["params"]
    for k in PD_BLOCK_KEYS:
        if k not in params:
            continue
        params[k] = relocate(params[k])
        guard = params[k].get("guard") or {}
        if guard.get("events_path"):
            folder = _cache_root() / "runtime_guard"
            folder.mkdir(exist_ok=True)
            guard["events_path"] = str(folder / "pd_guard")
    if "globals" in ds:
        ds["globals"] = relocate(ds["globals"])
    text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    if text == raw:
        return str(src)
    digest = hashlib.sha256(text.encode()).hexdigest()
    dst = _cache_root() / f"data_config_{digest}.yml"
    if not dst.exists() or dst.read_text() != text:
        _atomic_write_text(dst, text)
    return str(dst)


def heal_missing_infer_config_paths(
    train_config: Dict[str, Any],
    typed_cfg: Any = None,
    checkpoint_path: Optional[str] = None,
) -> None:
    """Resolve the release processor and stats, without other model fallbacks."""
    checkpoint = Path(checkpoint_path).resolve() if checkpoint_path else None
    model = train_config.setdefault("model", {})
    data = train_config.setdefault("data", {})
    value = train_config.get("processor_path") or model.get("processor_path")
    if not value:
        raise FileNotFoundError("Missing WALL-OSS-1.0 processor_path")
    proc = Path(value).expanduser()
    if checkpoint and not proc.is_absolute():
        proc = checkpoint / proc
    if not (proc / "processor_config.json").is_file():
        raise FileNotFoundError(f"Missing WALL-OSS-1.0 processor config in {proc}")
    train_config["processor_path"] = model["processor_path"] = str(proc.resolve())
    if typed_cfg is not None:
        typed_cfg.model.processor_path = model["processor_path"]
    path = data.get("dataset_config_path") or train_config.get("dataset_config_path")
    data["dataset_config_path"] = train_config["dataset_config_path"] = (
        resolve_portable_data_config_path(path, checkpoint_path)
    )
