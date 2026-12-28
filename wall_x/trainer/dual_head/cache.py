"""Publish complete cache generations once on a shared Linux filesystem."""

import fcntl
import json
import logging
import tempfile
from pathlib import Path

from wall_x.inference.dual_head.bundle import sha256

from .data import PreparedEpisodes

LOG = logging.getLogger(__name__)


def verify(path, digest, stats):
    if not (path / "_SUCCESS").is_file():
        raise ValueError("missing completion marker")
    data = PreparedEpisodes(path)
    if data.fingerprint != digest:
        raise ValueError("different dataset or preparation settings")
    if json.loads((path / "pd_stats.json").read_text()) != stats:
        raise ValueError("normalizer mismatch")
    for ep in data.episodes:
        array = path / ep["array_file"]
        if not array.is_file() or (
            "array_sha256" in ep and sha256(array) != ep["array_sha256"]
        ):
            raise ValueError(f"Missing or damaged episode {array}")
        for camera in ep["videos"].values():
            if not Path(camera["path"]).is_file():
                raise FileNotFoundError(camera["path"])
    return data


def resolve_cache(cfg, digest, stats, build, *, automatic):
    """Keep explicit legacy directories usable and never replace an occupied path."""
    external = "dataset" in cfg
    if external:
        settings = cfg["dataset"].get("cache", {})
        root = Path(
            settings.get("directory", Path(cfg["output_dir"]).parent / ".wallx-cache")
        )
        target = root / digest
        build_allowed = not automatic or settings.get("auto_prepare", True)
    else:
        target = Path(cfg["data_cache"])
        build_allowed = True
    # Completed generations are immutable. A reader may have a read-only mount.
    if (target / "_SUCCESS").is_file():
        try:
            data = verify(target, digest, stats)
        except (OSError, KeyError, ValueError, TypeError):
            pass  # Recheck under the lock before choosing a replacement.
        else:
            LOG.info("CACHE_REUSE %s", target)
            return data
    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent / f".{target.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = target
        generation = 0
        while path.exists() and (not path.is_dir() or any(path.iterdir())):
            try:
                data = verify(path, digest, stats)
            except (OSError, KeyError, ValueError, TypeError) as exc:
                if not external and not automatic:
                    raise ValueError(
                        f"Cache contract changed or incomplete: {path}"
                    ) from exc
                LOG.warning("CACHE_SKIP %s (%s)", path, exc)
                generation += 1
                path = target.with_name(f"{target.name}.{digest[:12]}.{generation}")
            else:
                LOG.info("CACHE_REUSE %s", path)
                return data
        if not build_allowed:
            raise ValueError(
                "No verified cache and auto_prepare is false. Run with --prepare-only first"
            )
        LOG.info("CACHE_BUILD %s", path)
        with tempfile.TemporaryDirectory(
            dir=path.parent, prefix=f".{path.name}.tmp-"
        ) as tmp:
            staging = Path(tmp)
            build(staging)
            staging.rename(path)
        return PreparedEpisodes(path)
