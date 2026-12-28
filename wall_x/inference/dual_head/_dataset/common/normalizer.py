"""Action normalizers -- pluggable per-DOF normalization strategies.

This module lives in ``common/`` because normalizers are shared across
multiple subsystems (action processing, static-frame filtering, etc.).

All normalizers share the same interface (normalize / unnormalize) and are
instantiated via :func:`build_action_normalizer` which dispatches on the
``type`` field of ``normalizer_config``.

Supported types
---------------
``min_max`` (default)
    Maps each DOF to ``[-1, 1]`` using pre-computed min / delta statistics::

        normalized = (x - min) / delta * 2 - 1

``z_score``
    Standardizes each DOF to zero mean and unit variance using pre-computed
    mean / std statistics::

        normalized = (x - mean) / std

``none``
    Identity passthrough -- data is returned unchanged.  Useful when
    normalization is handled upstream or for debugging.

YAML example
------------
.. code-block:: yaml

    normalizer_config:
      type: min_max          # optional -- "min_max" is the default
      stats_file: /path/to/stats.json
      min_key: "q001"
      delta_key: "delta_001"
      strict_stats: false    # optional; raise on missing real-data stats when true

    normalizer_config:
      type: z_score
      stats_file: /path/to/stats.json
      mean_key: "mean"
      std_key: "std"

    normalizer_config:
      type: none
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ActionNormalizerBase(ABC):
    """Abstract base for all action normalizers.

    Subclasses must implement :meth:`normalize` and :meth:`unnormalize`.
    """

    def to_torch(self, action_keys, scopes, key_dims=None):
        """Compile resolved statistics into a portable Torch runtime.

        ``scopes`` maps consumer names to (dataset_type, end_effector_type).
        Torch is imported lazily so NumPy data workers do not require it.
        """
        from .torch_normalizer import TorchActionNormalizer

        return TorchActionNormalizer.from_normalizer(
            self, action_keys, scopes, key_dims
        )

    @abstractmethod
    def normalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        """Map raw action data to a normalized representation.

        Parameters
        ----------
        key_present_mask :
            Optional per-key boolean flags from
            :func:`x2robot_dataset_v2.common.action_keys.build_present_mask`.
            When provided, stats-based subclasses use it to validate that
            keys carrying real data have entries in the stats file.  Keys
            marked ``False`` are NaN-padded by the caller and may safely
            miss stats.
        end_effector_type :
            Optional second-level key for stats lookup
            (``stats[dataset_type][end_effector_type][action_key]``).
            When ``None`` or not present in the stats, falls back to the
            flat ``stats[dataset_type][action_key]`` format for backward
            compatibility with existing stats files.
        """
        ...

    @abstractmethod
    def unnormalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        """Inverse of :meth:`normalize`."""
        ...


def _merge_stats_mapping(dst: Dict[str, Any], src: Mapping[str, Any]) -> None:
    """Recursively merge a stats mapping into ``dst`` without mutating ``src``."""
    for k, v in src.items():
        if k == "_metadata":
            continue
        if isinstance(v, Mapping) and isinstance(dst.get(k), Mapping):
            sub = dict(dst[k])
            _merge_stats_mapping(sub, v)
            dst[k] = sub
        else:
            dst[k] = copy.deepcopy(v)


def _load_merged_stats(
    stats_file: Optional[str] = None,
    stats_files: Optional[Sequence[str]] = None,
    stats_overrides_by_dataset_type: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, Any], Tuple[str, ...]]:
    """Load and merge ``stats_file``, ``stats_files``, and ``stats_overrides_by_dataset_type``."""
    paths: List[str] = []
    if stats_file:
        paths.append(os.fspath(stats_file))
    if stats_files:
        if isinstance(stats_files, (str, os.PathLike)):
            paths.append(os.fspath(stats_files))
        else:
            for p in stats_files:
                if p:
                    paths.append(os.fspath(p))
    if not paths and (not stats_overrides_by_dataset_type):
        raise ValueError(
            "Normalizer requires at least one of stats_file, stats_files, or stats_overrides_by_dataset_type"
        )
    merged: Dict[str, Any] = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            loaded = json.load(f)
        if not isinstance(loaded, Mapping):
            raise ValueError(
                f"Expected JSON object in stats file {p!r}, got {type(loaded).__name__}"
            )
        _merge_stats_mapping(merged, loaded)
    if stats_overrides_by_dataset_type:
        if not isinstance(stats_overrides_by_dataset_type, Mapping):
            raise TypeError(
                f"stats_overrides_by_dataset_type must be a mapping, got {type(stats_overrides_by_dataset_type).__name__}"
            )
        for dt, spec in stats_overrides_by_dataset_type.items():
            if spec is None:
                continue
            if isinstance(spec, (str, os.PathLike)):
                with open(spec, encoding="utf-8") as f:
                    loaded_ov = json.load(f)
                if not isinstance(loaded_ov, Mapping):
                    raise ValueError(
                        f"Expected JSON object in override file {spec!r} for {dt!r}"
                    )
                ov_dict = (
                    loaded_ov[dt]
                    if dt in loaded_ov and isinstance(loaded_ov[dt], Mapping)
                    else loaded_ov
                )
            elif isinstance(spec, Mapping):
                ov_dict = spec
            else:
                raise TypeError(
                    f"stats_overrides_by_dataset_type[{dt!r}] must be a mapping or file path, got {type(spec).__name__}"
                )
            cur = (
                dict(merged.get(str(dt), {}))
                if isinstance(merged.get(str(dt)), Mapping)
                else {}
            )
            _merge_stats_mapping(cur, ov_dict)
            merged[str(dt)] = cur
    return (merged, tuple(paths))


class _StatsFileNormalizerBase(ActionNormalizerBase):
    """Mixin: loads one or more JSON stats files and caches per-dataset-type vectors.

    Stats coverage validation
    -------------------------
    When :meth:`normalize` is called with a ``key_present_mask`` (typically
    produced by :func:`x2robot_dataset_v2.common.action_keys.build_present_mask`),
    each key's coverage is checked once per ``(dataset_type, action_keys, mask)``
    tuple.  Missing stats on **real data** keys (mask True) trigger:

    * ``strict_stats=True``  -- raise :class:`KeyError`
    * ``strict_stats=False`` -- log a warning (default)

    Keys marked ``False`` (NaN-padded by the caller) silently use the fallback
    vectors; their normalized values are overwritten by NaN downstream so the
    fallback content never reaches the loss.
    """

    def __init__(
        self,
        stats_file: Optional[str] = None,
        skip_dataset_types: Optional[List[str]] = None,
        key_dims: Optional[Dict[str, int]] = None,
        strict_stats: bool = False,
        *,
        stats_files: Optional[Sequence[str]] = None,
        stats_overrides_by_dataset_type: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.skip_dataset_types = set(skip_dataset_types or [])
        self.strict_stats = strict_stats
        (self._stats, self.stats_files) = _load_merged_stats(
            stats_file=stats_file,
            stats_files=stats_files,
            stats_overrides_by_dataset_type=stats_overrides_by_dataset_type,
        )
        self.stats_file = (
            stats_file
            if stats_file is not None
            else self.stats_files[0] if self.stats_files else None
        )
        self._cache: Dict[str, Dict[str, np.ndarray]] = {}
        self._key_dims: Dict[str, int] = key_dims or {}
        self._validation_cache: Set[Tuple] = set()
        self._missing_dataset_type_seen: Set[str] = set()

    def _stat_keys_required(self) -> Tuple[str, str]:
        """Subclass declares the two stat-file keys it consumes.

        e.g. ``MinMaxNormalizer`` returns ``(self.min_key, self.delta_key)``.
        """
        raise NotImplementedError

    def _resolve_ds_stats(
        self, dataset_type: str, end_effector_type: Optional[str]
    ) -> Dict[str, Dict[str, list]]:
        """Return the action-key → stat dict for (dataset_type, end_effector_type).

        Supports two formats in the same JSON file:
        - New: ``stats[dataset_type][end_effector_type][action_key]``
        - Legacy: ``stats[dataset_type][action_key]``

        If *end_effector_type* is provided and exists as a key under
        ``stats[dataset_type]``, the new two-level path is used.  Otherwise
        falls back to the flat legacy path (backward compatible).
        """
        dt_stats = self._stats.get(dataset_type, {})
        if end_effector_type is not None:
            eet_stats = dt_stats.get(end_effector_type)
            if eet_stats is not None:
                return eet_stats
        return dt_stats

    def _validate_coverage(
        self,
        action_keys: Sequence[str],
        dataset_type: str,
        key_present_mask: Sequence[bool],
        end_effector_type: Optional[str] = None,
    ) -> None:
        """Check stats coverage; raise (strict) or warn for missing real-data keys."""
        if dataset_type in self.skip_dataset_types:
            return
        token = (
            dataset_type,
            end_effector_type or "",
            tuple(action_keys),
            tuple(key_present_mask),
        )
        if token in self._validation_cache:
            return
        self._validation_cache.add(token)
        ds_stats = self._resolve_ds_stats(dataset_type, end_effector_type)
        (sa, sb) = self._stat_keys_required()
        missing: List[str] = []
        for k, present in zip(action_keys, key_present_mask):
            if not present:
                continue
            ks = self._resolve_stats_entry(ds_stats, k, sa, sb)
            if sa not in ks or sb not in ks:
                missing.append(k)
        if not missing:
            return
        msg = f"Normalizer stats missing on REAL (non-padding) data: dataset_type={dataset_type!r}, keys={missing}, required_stat_keys=({sa!r}, {sb!r}). Add entries to the stats file, list the dataset_type in normalizer_config.skip_dataset_types, or remove the keys from your action config."
        if self.strict_stats:
            raise KeyError(msg)
        logger.warning(msg)

    def _warn_or_raise_missing_dataset_type(self, dataset_type: str) -> None:
        """Whole ``dataset_type`` absent from the stats file.

        Distinct from a single missing key (intentional for e.g. rotation_6D):
        a missing dataset_type means EVERY key falls back to ``default_range``,
        i.e. values pass through un-normalized + clipped, silently corrupting
        the model's proprio/action space. This fires even with no
        ``key_present_mask`` (the serving path never passes one), so it catches
        a wrong ``norm_key``/``dataset_type`` that ``_validate_coverage`` misses.
        Warn once per dataset_type (or raise under ``strict_stats``).
        """
        if dataset_type in self._missing_dataset_type_seen:
            return
        self._missing_dataset_type_seen.add(dataset_type)
        msg = f"Normalizer stats file has NO entry for dataset_type={dataset_type!r} (available: {sorted(self._stats)}). EVERY action/proprio key will fall back to default_range — values pass through UN-normalized and clipped, which silently corrupts the model's proprio/action space. This is almost always a wrong norm_key/dataset_type. Fix the norm_key, add the dataset_type to the stats file, or list it in skip_dataset_types."
        if self.strict_stats:
            raise KeyError(msg)
        logger.warning(msg)

    @staticmethod
    def _infer_dim(key_stats: Dict[str, list]) -> int:
        """Infer DOF dimension from any list-valued stat entry."""
        for v in key_stats.values():
            if isinstance(v, list):
                return np.asarray(v).shape[-1]
        return 1

    @staticmethod
    def _resolve_stats_entry(
        ds_stats: Dict[str, Dict[str, list]], key: str, key_a: str, key_b: str
    ) -> Dict[str, list]:
        """Return the stats dict for *key*, with silent ``master_`` → ``follow_`` fallback.

        ``action_key_mapping`` commonly routes ``master_*_relative`` keys back
        to the same raw JSON field as their ``follow_*`` counterpart, so stats
        files frequently carry only the ``follow_*`` entry.  Returning the
        ``follow_*`` stats keeps normalization anchored to real statistics
        rather than collapsing to the default ``(-1, 1)`` range.
        """
        ks = ds_stats.get(key, {})
        if key_a in ks and key_b in ks:
            return ks
        if key.startswith("master_"):
            alt = "follow_" + key[len("master_") :]
            alt_ks = ds_stats.get(alt, {})
            if key_a in alt_ks and key_b in alt_ks:
                return alt_ks
        return ks

    def _get_two_vecs(
        self,
        action_keys: List[str],
        dataset_type: str,
        key_a: str,
        key_b: str,
        default_a: float,
        default_b: float,
        cache_name: str,
        end_effector_type: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build or retrieve cached (vec_a, vec_b) for the given keys."""
        cache_key = f"{cache_name}:{dataset_type}:{end_effector_type or ''}:{','.join(action_keys)}"
        if cache_key in self._cache:
            c = self._cache[cache_key]
            return (c["a"], c["b"])
        if dataset_type not in self._stats:
            self._warn_or_raise_missing_dataset_type(dataset_type)
        ds_stats = self._resolve_ds_stats(dataset_type, end_effector_type)
        parts_a: List[np.ndarray] = []
        parts_b: List[np.ndarray] = []
        for k in action_keys:
            ks = self._resolve_stats_entry(ds_stats, k, key_a, key_b)
            if key_a in ks and key_b in ks:
                va = np.array(ks[key_a], dtype=np.float64)
                vb = np.array(ks[key_b], dtype=np.float64)
                if (
                    va.ndim not in (1, 2)
                    or va.shape != vb.shape
                    or (va.ndim == 2 and va.shape[0] == 0)
                ):
                    raise ValueError(
                        f"Invalid normalizer statistic shapes for {k!r}: {va.shape}, {vb.shape}"
                    )
                if not np.isfinite(va).all() or not np.isfinite(vb).all():
                    raise ValueError(f"Non-finite normalizer statistics for {k!r}")
                declared = self._key_dims.get(k)
                if declared is not None and va.shape[-1] > declared:
                    va = va[..., :declared]
                    vb = vb[..., :declared]
            else:
                dim = self._key_dims.get(k) or self._infer_dim(ks)
                va = np.full(dim, default_a, dtype=np.float64)
                vb = np.full(dim, default_b, dtype=np.float64)
            parts_a.append(va)
            parts_b.append(np.maximum(vb, 1e-06))
        if any((p.ndim == 2 for p in parts_a)):
            t_steps = {p.shape[0] for p in parts_a if p.ndim == 2}
            if len(t_steps) != 1:
                raise ValueError(
                    f"Inconsistent per-step T across keys {list(action_keys)}: {sorted(t_steps)}"
                )
            t = t_steps.pop()

            def _to_per_step(p: np.ndarray) -> np.ndarray:
                return (
                    p if p.ndim == 2 else np.broadcast_to(p[None, :], (t, p.shape[0]))
                )

            vec_a = np.concatenate([_to_per_step(p) for p in parts_a], axis=-1)
            vec_b = np.concatenate([_to_per_step(p) for p in parts_b], axis=-1)
        else:
            vec_a = np.concatenate(parts_a)
            vec_b = np.concatenate(parts_b)
        self._cache[cache_key] = {"a": vec_a, "b": vec_b}
        return (vec_a, vec_b)


def _check_stat_time(data, stats):
    if stats.ndim == 2 and (np.ndim(data) < 2 or np.shape(data)[-2] != stats.shape[0]):
        raise ValueError(
            f"Per-step normalizer requires T={stats.shape[0]}, got {np.shape(data)}"
        )


def _join_stat_columns(parts):
    steps = {p.shape[0] for p in parts if p.ndim == 2}
    if len(steps) > 1:
        raise ValueError(f"Inconsistent per-step T: {sorted(steps)}")
    if steps:
        t = steps.pop()
        parts = [
            np.broadcast_to(p, (t, p.shape[-1])) if p.ndim == 1 else p for p in parts
        ]
    return np.concatenate(parts, axis=-1)


class MinMaxNormalizer(_StatsFileNormalizerBase):
    """Per-DOF min-max normalizer → ``[-1, 1]``.

    Parameters
    ----------
    stats_file :
        Path to JSON: ``{dataset_type: {action_key: {stat_key: [...], ...}}}``.
    min_key :
        Statistic to use as lower bound (e.g. ``"q001"`` for 1st percentile).
    delta_key :
        Statistic to use as range (e.g. ``"delta_001"`` for 99th–1st percentile).
    skip_dataset_types :
        Dataset types to pass through without normalization.
    default_range :
        ``(min, max)`` fallback when a key is missing from the stats file.
    """

    def __init__(
        self,
        stats_file: Optional[str] = None,
        min_key: str = "q001",
        delta_key: str = "delta_001",
        skip_dataset_types: Optional[List[str]] = None,
        default_range: Tuple[float, float] = (-1.0, 1.0),
        key_dims: Optional[Dict[str, int]] = None,
        strict_stats: bool = False,
        clip: bool = True,
        *,
        stats_files: Optional[Sequence[str]] = None,
        stats_overrides_by_dataset_type: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(
            stats_file,
            skip_dataset_types,
            key_dims,
            strict_stats,
            stats_files=stats_files,
            stats_overrides_by_dataset_type=stats_overrides_by_dataset_type,
        )
        self.min_key = min_key
        self.delta_key = delta_key
        self.default_range = default_range
        self.clip = clip

    def _stat_keys_required(self) -> Tuple[str, str]:
        return (self.min_key, self.delta_key)

    def _get_params(
        self,
        action_keys: List[str],
        dataset_type: str,
        end_effector_type: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self._get_two_vecs(
            action_keys,
            dataset_type,
            self.min_key,
            self.delta_key,
            self.default_range[0],
            self.default_range[1] - self.default_range[0],
            cache_name="minmax",
            end_effector_type=end_effector_type,
        )

    def normalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        """Normalize to ``[-1, 1]``."""
        if dataset_type in self.skip_dataset_types:
            return data
        if key_present_mask is not None:
            self._validate_coverage(
                action_keys,
                dataset_type,
                key_present_mask,
                end_effector_type=end_effector_type,
            )
        (min_vec, delta_vec) = self._get_params(
            action_keys, dataset_type, end_effector_type=end_effector_type
        )
        _check_stat_time(data, min_vec)
        normalized = (data - min_vec) / delta_vec * 2.0 - 1.0
        if self.clip:
            normalized = np.clip(normalized, -1.0, 1.0)
        return normalized

    def unnormalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        """Inverse of :meth:`normalize`."""
        if dataset_type in self.skip_dataset_types:
            return data
        if key_present_mask is not None:
            self._validate_coverage(
                action_keys,
                dataset_type,
                key_present_mask,
                end_effector_type=end_effector_type,
            )
        (min_vec, delta_vec) = self._get_params(
            action_keys, dataset_type, end_effector_type=end_effector_type
        )
        _check_stat_time(data, min_vec)
        return (data + 1.0) / 2.0 * delta_vec + min_vec


class ZScoreNormalizer(_StatsFileNormalizerBase):
    """Per-DOF z-score normalizer → zero mean, unit variance.

    Parameters
    ----------
    stats_file :
        Path to JSON: ``{dataset_type: {action_key: {stat_key: [...], ...}}}``.
    mean_key :
        Statistic to use as mean (e.g. ``"mean"``).
    std_key :
        Statistic to use as standard deviation (e.g. ``"std"``).
    skip_dataset_types :
        Dataset types to pass through without normalization.
    default_mean :
        Fallback mean when a key is missing from the stats file.
    default_std :
        Fallback std when a key is missing from the stats file.
    """

    def __init__(
        self,
        stats_file: Optional[str] = None,
        mean_key: str = "mean",
        std_key: str = "std",
        skip_dataset_types: Optional[List[str]] = None,
        default_mean: float = 0.0,
        default_std: float = 1.0,
        key_dims: Optional[Dict[str, int]] = None,
        strict_stats: bool = False,
        *,
        stats_files: Optional[Sequence[str]] = None,
        stats_overrides_by_dataset_type: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(
            stats_file,
            skip_dataset_types,
            key_dims,
            strict_stats,
            stats_files=stats_files,
            stats_overrides_by_dataset_type=stats_overrides_by_dataset_type,
        )
        self.mean_key = mean_key
        self.std_key = std_key
        self.default_mean = default_mean
        self.default_std = default_std

    def _stat_keys_required(self) -> Tuple[str, str]:
        return (self.mean_key, self.std_key)

    def _get_params(
        self,
        action_keys: List[str],
        dataset_type: str,
        end_effector_type: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self._get_two_vecs(
            action_keys,
            dataset_type,
            self.mean_key,
            self.std_key,
            self.default_mean,
            self.default_std,
            cache_name="zscore",
            end_effector_type=end_effector_type,
        )

    def normalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        """Standardize: ``(x - mean) / std``."""
        if dataset_type in self.skip_dataset_types:
            return data
        if key_present_mask is not None:
            self._validate_coverage(
                action_keys,
                dataset_type,
                key_present_mask,
                end_effector_type=end_effector_type,
            )
        (mean_vec, std_vec) = self._get_params(
            action_keys, dataset_type, end_effector_type=end_effector_type
        )
        _check_stat_time(data, mean_vec)
        return (data - mean_vec) / std_vec

    def unnormalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        """Inverse of :meth:`normalize`."""
        if dataset_type in self.skip_dataset_types:
            return data
        if key_present_mask is not None:
            self._validate_coverage(
                action_keys,
                dataset_type,
                key_present_mask,
                end_effector_type=end_effector_type,
            )
        (mean_vec, std_vec) = self._get_params(
            action_keys, dataset_type, end_effector_type=end_effector_type
        )
        _check_stat_time(data, mean_vec)
        return data * std_vec + mean_vec


_ASINH_FLOOR_SEMANTICS = ("cartesian", "rotation_6d", "velocity")
_ASINH_EPS = 1e-08


def asinh_key_semantic(key: str) -> Optional[str]:
    """Return the asinh semantic for this action key, or None for minmax."""
    if "velocity_decomposed" in key:
        return "velocity"
    if key.endswith("_ee_cartesian_pos_relative"):
        return "cartesian"
    if key.endswith("_ee_rotation_6D_relative"):
        return "rotation_6d"
    return None


def _asinh_center(semantic: str, shape: Tuple[int, ...]) -> np.ndarray:
    center = np.zeros(shape, dtype=np.float64)
    if semantic == "rotation_6d":
        if center.shape[-1] <= 4:
            raise ValueError(
                f"rotation_6d asinh center needs dim > 4, got {center.shape[-1]}"
            )
        center[..., 0] = 1.0
        center[..., 4] = 1.0
    return center


def _normalize_asinh(x, center, scale, k: float):
    """Map physical values into [-1, 1].

    ``u`` is always clipped to [-1, 1].  That clip is the asinh definition
    shared with the tokenizer, not :attr:`MinMaxNormalizer.clip`.  The
    output is already inside [-1, 1].  The inverse clips ``y`` the same way
    so the pair is a bijection on the ruler; values outside the ruler saturate.
    """
    scale = np.maximum(np.asarray(scale, dtype=np.float64), _ASINH_EPS)
    u = np.clip((x - center) / scale, -1.0, 1.0)
    return np.arcsinh(k * u) / math.asinh(k)


def _unnormalize_asinh(y, center, scale, k: float):
    y = np.clip(y, -1.0, 1.0)
    return center + scale * np.sinh(y * math.asinh(k)) / k


class KeyedAsinhNormalizer(MinMaxNormalizer):
    """Per-key minmax or asinh. ``type: keyed_asinh``.

    Relative EE position / rotation and ``velocity_decomposed`` use asinh.
    Every other key stays minmax. ``normalize`` and ``unnormalize`` are inverses
    inside the ruler.

    Asinh keys that are actually present must have ``q001`` / ``delta`` stats.
    There is no ``default_range`` fallback for them: a missing stat is a
    config error, not a silent identity.  Keys marked absent by
    ``key_present_mask`` are padding; they are copied through and do not
    require stats when ``key_dims`` gives their width.
    """

    def __init__(
        self,
        stats_file: Optional[str] = None,
        asinh: Optional[Dict[str, Any]] = None,
        min_key: str = "q001",
        delta_key: str = "delta_001",
        skip_dataset_types: Optional[List[str]] = None,
        default_range: Tuple[float, float] = (-1.0, 1.0),
        key_dims: Optional[Dict[str, int]] = None,
        strict_stats: bool = False,
        clip: bool = True,
        *,
        stats_files: Optional[Sequence[str]] = None,
        stats_overrides_by_dataset_type: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(
            stats_file,
            min_key=min_key,
            delta_key=delta_key,
            skip_dataset_types=skip_dataset_types,
            default_range=default_range,
            key_dims=key_dims,
            strict_stats=strict_stats,
            clip=clip,
            stats_files=stats_files,
            stats_overrides_by_dataset_type=stats_overrides_by_dataset_type,
        )
        if asinh is None:
            raise TypeError(
                "KeyedAsinhNormalizer.__init__() missing required argument: 'asinh'"
            )
        if (
            not isinstance(asinh, dict)
            or "k" not in asinh
            or "minimum_scale" not in asinh
        ):
            raise KeyError("keyed_asinh requires asinh.k and asinh.minimum_scale")
        self.k = float(asinh["k"])
        if not math.isfinite(self.k) or not self.k > 0.0:
            raise ValueError(f"keyed_asinh asinh.k must be > 0, got {self.k}")
        floors = asinh["minimum_scale"]
        if not isinstance(floors, dict):
            raise TypeError(
                f"keyed_asinh asinh.minimum_scale must be a dict, got {type(floors).__name__}"
            )
        missing = [name for name in _ASINH_FLOOR_SEMANTICS if name not in floors]
        if missing:
            raise KeyError(
                f"keyed_asinh asinh.minimum_scale missing {missing}; got {sorted(floors)}"
            )
        bad = [
            name
            for name in _ASINH_FLOOR_SEMANTICS
            if not math.isfinite(float(floors[name])) or not float(floors[name]) > 0.0
        ]
        if bad:
            raise ValueError(f"keyed_asinh asinh.minimum_scale must be > 0, bad={bad}")
        self._floors = {name: float(floors[name]) for name in _ASINH_FLOOR_SEMANTICS}

    def _raw_q001_delta(
        self, key: str, dataset_type: str, end_effector_type: Optional[str]
    ) -> Tuple[np.ndarray, np.ndarray]:
        if dataset_type not in self._stats:
            self._warn_or_raise_missing_dataset_type(dataset_type)
            raise KeyError(
                f"keyed_asinh stats missing dataset_type={dataset_type!r} for asinh key {key!r}"
            )
        ds_stats = self._resolve_ds_stats(dataset_type, end_effector_type)
        ks = self._resolve_stats_entry(ds_stats, key, self.min_key, self.delta_key)
        if self.min_key not in ks or self.delta_key not in ks:
            raise KeyError(
                f"keyed_asinh stats missing {self.min_key!r}/{self.delta_key!r} for {dataset_type!r}/{key!r}"
            )
        q001 = np.asarray(ks[self.min_key], dtype=np.float64)
        delta = np.asarray(ks[self.delta_key], dtype=np.float64)
        declared = self._key_dims.get(key)
        if declared is not None and q001.shape[-1] > declared:
            q001 = q001[..., :declared]
            delta = delta[..., :declared]
        if q001.shape != delta.shape:
            raise ValueError(
                f"keyed_asinh {key!r} q001 shape {q001.shape} != delta shape {delta.shape}"
            )
        if q001.ndim not in (1, 2) or (q001.ndim == 2 and q001.shape[0] == 0):
            raise ValueError(
                f"keyed_asinh expects [D] or [T,D] stats for {key!r}, got shape {q001.shape}"
            )
        if not np.isfinite(q001).all() or not np.isfinite(delta).all():
            raise ValueError(f"Non-finite keyed_asinh statistics for {key!r}")
        return (q001, delta)

    def _asinh_center_scale(
        self,
        key: str,
        semantic: str,
        dataset_type: str,
        end_effector_type: Optional[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        cache_key = f"asinh:{dataset_type}:{end_effector_type or ''}:{key}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return (cached["center"], cached["scale"])
        (q001, delta) = self._raw_q001_delta(key, dataset_type, end_effector_type)
        center = _asinh_center(semantic, q001.shape)
        scale = np.maximum(center - q001, q001 + delta - center)
        scale = np.maximum(scale, self._floors[semantic])
        self._cache[cache_key] = {"center": center, "scale": scale}
        return (center, scale)

    def _absent_width(
        self, key: str, dataset_type: str, end_effector_type: Optional[str]
    ) -> int:
        """Width of a padding key. Stats are optional when ``key_dims`` is set."""
        declared = self._key_dims.get(key)
        if declared is not None:
            return int(declared)
        semantic = asinh_key_semantic(key)
        if semantic is None:
            (min_vec, _delta) = self._minmax_vecs(key, dataset_type, end_effector_type)
            return int(min_vec.shape[-1])
        (center, _scale) = self._asinh_center_scale(
            key, semantic, dataset_type, end_effector_type
        )
        return int(center.shape[-1])

    def _minmax_vecs(
        self, key: str, dataset_type: str, end_effector_type: Optional[str]
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self._get_two_vecs(
            [key],
            dataset_type,
            self.min_key,
            self.delta_key,
            self.default_range[0],
            self.default_range[1] - self.default_range[0],
            cache_name="minmax",
            end_effector_type=end_effector_type,
        )

    def _transform(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        end_effector_type: Optional[str],
        inverse: bool,
        key_present_mask: Optional[Sequence[bool]] = None,
    ) -> np.ndarray:
        data = np.asarray(data, dtype=np.float64)
        parts: List[np.ndarray] = []
        offset = 0
        for i, key in enumerate(action_keys):
            present = True if key_present_mask is None else bool(key_present_mask[i])
            if not present:
                width = self._absent_width(key, dataset_type, end_effector_type)
                parts.append(data[..., offset : offset + width])
                offset += width
                continue
            semantic = asinh_key_semantic(key)
            if semantic is None:
                (min_vec, delta_vec) = self._minmax_vecs(
                    key, dataset_type, end_effector_type
                )
                if min_vec.ndim not in (1, 2):
                    raise ValueError(
                        f"keyed_asinh expects [D] or [T,D] stats for {key!r}, got shape {min_vec.shape}"
                    )
                _check_stat_time(data, min_vec)
                width = int(min_vec.shape[-1])
                piece = data[..., offset : offset + width]
                if inverse:
                    out = (piece + 1.0) / 2.0 * delta_vec + min_vec
                else:
                    out = (piece - min_vec) / delta_vec * 2.0 - 1.0
                    if self.clip:
                        out = np.clip(out, -1.0, 1.0)
            else:
                (center, scale) = self._asinh_center_scale(
                    key, semantic, dataset_type, end_effector_type
                )
                _check_stat_time(data, center)
                width = int(center.shape[-1])
                piece = data[..., offset : offset + width]
                if inverse:
                    out = _unnormalize_asinh(piece, center, scale, self.k)
                else:
                    out = _normalize_asinh(piece, center, scale, self.k)
            parts.append(out)
            offset += width
        if offset != data.shape[-1]:
            raise ValueError(
                f"keyed_asinh width {offset} != data last dim {data.shape[-1]} for keys {action_keys}"
            )
        return np.concatenate(parts, axis=-1)

    def normalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        if dataset_type in self.skip_dataset_types:
            return data
        if key_present_mask is not None:
            self._validate_coverage(
                action_keys,
                dataset_type,
                key_present_mask,
                end_effector_type=end_effector_type,
            )
        return self._transform(
            data,
            action_keys,
            dataset_type,
            end_effector_type,
            inverse=False,
            key_present_mask=key_present_mask,
        )

    def unnormalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        if dataset_type in self.skip_dataset_types:
            return data
        if key_present_mask is not None:
            self._validate_coverage(
                action_keys,
                dataset_type,
                key_present_mask,
                end_effector_type=end_effector_type,
            )
        return self._transform(
            data,
            action_keys,
            dataset_type,
            end_effector_type,
            inverse=True,
            key_present_mask=key_present_mask,
        )

    def export_dof_columns(
        self,
        action_keys: List[str],
        dataset_type: str,
        end_effector_type: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """Per-dof columns in ``action_keys`` order, for the wall-x normalizer."""
        methods: List[np.ndarray] = []
        centers: List[np.ndarray] = []
        scales: List[np.ndarray] = []
        mins: List[np.ndarray] = []
        deltas: List[np.ndarray] = []
        for key in action_keys:
            semantic = asinh_key_semantic(key)
            if semantic is None:
                (min_vec, delta_vec) = self._minmax_vecs(
                    key, dataset_type, end_effector_type
                )
                if min_vec.ndim not in (1, 2):
                    raise ValueError(
                        f"keyed_asinh expects [D] or [T,D] stats for {key!r}, got shape {min_vec.shape}"
                    )
                methods.append(np.zeros_like(min_vec))
                centers.append(np.zeros_like(min_vec))
                scales.append(np.ones_like(min_vec))
                mins.append(min_vec)
                deltas.append(delta_vec)
            else:
                (center, scale) = self._asinh_center_scale(
                    key, semantic, dataset_type, end_effector_type
                )
                (q001, _delta) = self._raw_q001_delta(
                    key, dataset_type, end_effector_type
                )
                methods.append(np.ones_like(center))
                centers.append(center)
                scales.append(scale)
                mins.append(q001)
                deltas.append(np.maximum(scale, 1e-06))
        return {
            "method": _join_stat_columns(methods),
            "center": _join_stat_columns(centers),
            "scale": _join_stat_columns(scales),
            "min": _join_stat_columns(mins),
            "delta": _join_stat_columns(deltas),
            "k": np.float64(self.k),
        }


class NoneNormalizer(ActionNormalizerBase):
    """Identity normalizer -- passes data through unchanged.

    Useful when normalization is handled upstream or during debugging.
    Accepts (and ignores) any extra keyword arguments so it can be
    constructed uniformly via :func:`build_action_normalizer`.
    """

    def __init__(self, **kwargs: Any) -> None:
        pass

    def normalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        return data

    def unnormalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        return data


_NORMALIZER_REGISTRY: Dict[str, type] = {
    "min_max": MinMaxNormalizer,
    "z_score": ZScoreNormalizer,
    "none": NoneNormalizer,
    "keyed_asinh": KeyedAsinhNormalizer,
}


def build_action_normalizer(
    config: Dict[str, Any], key_dims: Optional[Dict[str, int]] = None
) -> ActionNormalizerBase:
    """Construct an :class:`ActionNormalizerBase` from a config dict.

    The ``type`` key selects the normalizer class; all remaining keys are
    forwarded as constructor arguments.  ``type`` defaults to ``"min_max"``
    for backward compatibility.

    Parameters
    ----------
    config :
        Dict with at least ``stats_file`` (for stats-based normalizers) and
        optional ``type`` (``"min_max"`` | ``"z_score"`` | ``"none"``).
    key_dims :
        Optional ``{action_key: dim}`` mapping supplied by the caller
        (e.g. from ``predict_action_keys`` dict in YAML).  Passed to
        stats-based normalizers so the fallback dimension is authoritative
        rather than guessed from the stats file.

    Raises
    ------
    KeyError
        If ``type`` names an unregistered normalizer.

    Examples
    --------
    .. code-block:: python

        cfg = {"type": "min_max", "stats_file": "/path/to/stats.json",
               "min_key": "q001", "delta_key": "delta_001"}
        normalizer = build_action_normalizer(cfg, key_dims={"my_key": 3})

        cfg = {"type": "z_score", "stats_file": "/path/to/stats.json"}
        normalizer = build_action_normalizer(cfg)

        cfg = {"type": "none"}
        normalizer = build_action_normalizer(cfg)
    """
    norm_type = config.get("type", "min_max")
    if norm_type not in _NORMALIZER_REGISTRY:
        raise KeyError(
            f"Unknown normalizer type '{norm_type}'. Available: {list(_NORMALIZER_REGISTRY.keys())}"
        )
    cls = _NORMALIZER_REGISTRY[norm_type]
    _robot_sot_meta = {
        "sot_source",
        "checkpoint_path",
        "action_tokenizer_checkpoint_path",
    }
    kwargs = {
        k: v
        for (k, v) in config.items()
        if k != "type" and (not (norm_type == "robot_sot" and k in _robot_sot_meta))
    }
    if key_dims is not None and issubclass(cls, _StatsFileNormalizerBase):
        kwargs.setdefault("key_dims", key_dims)
    return cls(**kwargs)


def register_normalizer(name: str, cls: type) -> None:
    """Register a custom normalizer class under *name*.

    Call this before :func:`build_action_normalizer` is invoked.

    Example::

        from wall_x.inference.dual_head._dataset.common.normalizer import (
            ActionNormalizerBase, register_normalizer,
        )

        class MyNormalizer(ActionNormalizerBase):
            ...

        register_normalizer("my_norm", MyNormalizer)
    """
    _NORMALIZER_REGISTRY[name] = cls


_ActionNormalizer = MinMaxNormalizer
__all__ = [
    "ActionNormalizerBase",
    "MinMaxNormalizer",
    "ZScoreNormalizer",
    "NoneNormalizer",
    "build_action_normalizer",
    "register_normalizer",
    "_ActionNormalizer",
]
