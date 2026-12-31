"""Portable Torch execution of dataset-owned action normalization.

The state dictionary includes a tensor-encoded schema and resolved parameters;
restoring it never opens the original statistics file. ``min``/``delta`` retain
consumer-compatible names (mean/std for z-score, dummy 0/1 for identity).
"""

import json
import math

import numpy as np
import torch
from torch import nn

_METADATA = "_normalizer_metadata"
_FIELDS = ("min", "delta", "method", "center", "scale")
_TYPES = {"min_max", "keyed_asinh", "z_score", "none"}


class TorchActionNormalizer(nn.Module):
    def __init__(self, metadata, columns):
        super().__init__()
        if metadata.get("version") not in (1, 2) or metadata.get("type") not in _TYPES:
            raise ValueError("Unsupported normalizer type or state version")
        k = float(metadata.get("k", 1.0))
        if not math.isfinite(k) or k <= 0:
            raise ValueError("asinh k must be finite and positive")
        self.kind = metadata["type"]
        self.clip = bool(metadata["clip"])
        self.k = k
        self.skipped = frozenset(metadata["skipped"])
        if set(columns) != set(metadata["scopes"]):
            raise ValueError("Normalizer columns do not match recorded scopes")
        self.register_buffer(
            _METADATA,
            torch.tensor(list(json.dumps(metadata).encode()), dtype=torch.uint8),
        )
        for field in _FIELDS:
            setattr(self, field, nn.ParameterDict())
        for name, cols in columns.items():
            if set(cols) != set(_FIELDS):
                raise ValueError(f"Incomplete normalizer columns for {name!r}")
            width = None
            for field in _FIELDS:
                value = (
                    torch.as_tensor(cols[field], dtype=torch.float32).detach().clone()
                )
                if (
                    value.ndim not in (1, 2)
                    or not torch.isfinite(value).all()
                    or (value.ndim == 2 and value.shape[0] == 0)
                ):
                    raise ValueError(
                        f"{field}[{name}] must be a finite [D] or [T,D] tensor"
                    )
                if width is not None and value.shape != width:
                    raise ValueError(f"Inconsistent normalizer widths for {name!r}")
                width = value.shape
                if field in ("delta", "scale") and (value <= 0).any():
                    raise ValueError(f"{field}[{name}] must be positive")
                if field == "method" and not ((value == 0) | (value == 1)).all():
                    raise ValueError(f"Unknown per-DOF method for {name!r}")
                getattr(self, field)[name] = nn.Parameter(value, requires_grad=False)
        if metadata["version"] == 1 and any(v.ndim != 1 for v in self.min.values()):
            raise ValueError("Per-step statistics require normalizer state version 2")
        expected_width = sum(
            int(metadata["key_dims"][k]) for k in metadata["action_keys"]
        )
        if any(v.shape[-1] != expected_width for v in self.min.values()):
            raise ValueError("Normalizer width does not match recorded action layout")
        self.min_key, self.delta_key = "min", "delta"

    @classmethod
    def from_normalizer(cls, normalizer, action_keys, scopes, key_dims=None):
        from .normalizer import (
            KeyedAsinhNormalizer,
            MinMaxNormalizer,
            NoneNormalizer,
            ZScoreNormalizer,
        )

        types = {
            KeyedAsinhNormalizer: "keyed_asinh",
            MinMaxNormalizer: "min_max",
            ZScoreNormalizer: "z_score",
            NoneNormalizer: "none",
        }
        if type(normalizer) not in types:
            raise TypeError(f"No Torch implementation for {type(normalizer).__name__}")
        kind = types[type(normalizer)]
        dims = key_dims or getattr(normalizer, "_key_dims", {})
        columns, skipped = {}, []
        for name, (dataset_type, eet) in scopes.items():
            skip = dataset_type in getattr(normalizer, "skip_dataset_types", ())
            if skip or kind == "none" or not action_keys:
                width = sum(int(dims[key]) for key in action_keys)
                low, delta = np.zeros(width), np.ones(width)
                if skip:
                    skipped.append(name)
            elif kind == "keyed_asinh":
                cols = normalizer.export_dof_columns(action_keys, dataset_type, eet)
                columns[name] = {f: cols[f] for f in _FIELDS}
                continue
            else:
                low, delta = normalizer._get_params(action_keys, dataset_type, eet)
            columns[name] = dict(
                min=low,
                delta=delta,
                method=np.zeros_like(low),
                center=np.zeros_like(low),
                scale=np.ones_like(low),
            )
        metadata = dict(
            version=2 if any(np.ndim(c["min"]) == 2 for c in columns.values()) else 1,
            type=kind,
            clip=getattr(normalizer, "clip", False),
            k=getattr(normalizer, "k", 1.0),
            skipped=skipped,
            action_keys=list(action_keys),
            key_dims=dict(dims),
            scopes=dict(scopes),
        )
        return cls(metadata, columns)

    @classmethod
    def from_state_dict(cls, state):
        if _METADATA not in state:
            raise ValueError("Missing normalizer metadata")
        metadata = json.loads(bytes(state[_METADATA].detach().cpu().tolist()))
        columns = {name: {} for name in metadata["scopes"]}
        expected = {_METADATA}
        for name in columns:
            for field in _FIELDS:
                key = f"{field}.{name}"
                expected.add(key)
                if key not in state:
                    raise ValueError(f"Missing normalizer parameter {key}")
                columns[name][field] = state[key]
        if set(state) != expected:
            raise ValueError("Unexpected normalizer parameters")
        return cls(metadata, columns)

    def _transform(self, x, name, mask=None, inverse=False):
        values = {f: getattr(self, f)[name] for f in _FIELDS}
        if mask is not None:
            mask = mask.bool()
            if mask.ndim > 1:
                rows = mask.reshape(-1, mask.shape[-1])
                if not torch.equal(rows, rows[:1].expand_as(rows)):
                    raise ValueError("DOF selection must be identical across time")
                mask = rows[0]
            values = {f: v[..., mask] for f, v in values.items()}
        if x.shape[-1] != values["min"].shape[-1]:
            raise ValueError(f"Action width does not match normalizer {name!r}")
        if self.kind == "none" or name in self.skipped:
            return x
        low, delta = values["min"], values["delta"]
        if low.ndim == 2 and (x.ndim < 2 or x.shape[-2] != low.shape[0]):
            raise ValueError(
                f"Per-step normalizer requires T={low.shape[0]}, got {tuple(x.shape)}"
            )
        if self.kind == "z_score":
            return x * delta + low if inverse else (x - low) / delta
        out = (x + 1) / 2 * delta + low if inverse else (x - low) / delta * 2 - 1
        if not inverse and self.clip:
            out = out.clamp(-1, 1)
        if self.kind == "keyed_asinh":
            center, scale = values["center"], values["scale"]
            if inverse:
                curved = (
                    center
                    + scale * torch.sinh(x.clamp(-1, 1) * math.asinh(self.k)) / self.k
                )
            else:
                u = ((x - center) / scale.clamp(min=1e-8)).clamp(-1, 1)
                curved = torch.asinh(self.k * u) / math.asinh(self.k)
            out = torch.where(values["method"] == 1, curved, out)
        return out

    def select_keys(self, action_keys):
        """Create an ordered subset without reopening statistics (e.g. AR heads)."""
        metadata = json.loads(bytes(self._normalizer_metadata.detach().cpu().tolist()))
        slices, start = {}, 0
        for key in metadata["action_keys"]:
            width = int(metadata["key_dims"][key])
            slices[key] = list(range(start, start + width))
            start += width
        indices = [i for key in action_keys for i in slices[key]]
        metadata["action_keys"] = list(action_keys)
        columns = {
            name: {f: getattr(self, f)[name][..., indices] for f in _FIELDS}
            for name in self.min
        }
        return type(self)(metadata, columns)

    def select_steps(self, start, stop):
        """Explicitly select a chunk-relative time window; flat stats are unchanged."""
        if (
            not isinstance(start, int)
            or not isinstance(stop, int)
            or start < 0
            or stop <= start
        ):
            raise ValueError("Expected a nonempty nonnegative time window")
        metadata = json.loads(bytes(self._normalizer_metadata.detach().cpu().tolist()))
        columns = {}
        for name in self.min:
            columns[name] = {}
            for field in _FIELDS:
                value = getattr(self, field)[name]
                if value.ndim == 2:
                    if stop > value.shape[0]:
                        raise ValueError(
                            f"Requested time window [{start}:{stop}] exceeds T={value.shape[0]}"
                        )
                    value = value[start:stop]
                columns[name][field] = value
        return type(self)(metadata, columns)

    def normalize(self, data, scope):
        return self._transform(data, scope)

    def unnormalize(self, data, scope, dof_mask=None):
        return self._transform(data, scope, dof_mask, inverse=True)

    def normalize_data(self, xs, dataset_names):
        return self._batch(xs, dataset_names)

    def unnormalize_data(self, xs, dataset_names, dof_mask=None):
        return self._batch(xs, dataset_names, dof_mask, inverse=True)

    def _batch(self, xs, names, masks=None, inverse=False):
        names = [name for name in names if name != "x2_multimodal"]
        if len(names) != len(xs) or (masks is not None and len(masks) != len(xs)):
            raise ValueError("Normalizer batch, dataset names and masks must align")
        masks = [None] * len(xs) if masks is None else masks
        return torch.stack(
            [
                self._transform(x, name, mask, inverse)
                for x, name, mask in zip(xs, names, masks)
            ]
        )
