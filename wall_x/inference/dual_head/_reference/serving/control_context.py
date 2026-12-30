"""Control context of the deployed robot in Physical Dynamics G[20:34] (WALL-OSS-1.0 serving; off by default).

WALL-OSS-1.0 training (``physical_dynamics.ctrl_params`` / ``cerebellum.ctrl_params``) exposes seven master-follow
tracking parameters per arm in G[20:27] (left) and G[27:34] (right), in this order:

    eff_delay_ms, lpf_T_ms, grip_delay_ms, grip_gain, grip_offset, z_offset_mm, rot_offset_deg

encoded per embodiment as ``clip((v - center) / scale, -3, 3) / 3`` with the table's frozen ``norm``; a null value is
masked per slot (value 0, mask False).  The S3 table keeps eff_delay_ms, grip_delay_ms and z_offset_mm only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

ENV_FILE = "SERVE_CONTROL_CONTEXT_FILE"
ENV_SHA256 = "SERVE_CONTROL_CONTEXT_SHA256"
ENV_CLIENT = "SERVE_CONTROL_CONTEXT_CLIENT"
ENV_KEPT = "SERVE_CONTROL_CONTEXT_KEPT_PARAMS"
ENV_RECORD_DIR = "SERVE_RECORD_DIR"
REQUEST_KEY = "control_context"
SCHEMA = "harrix.control_context.v1"
PARAMS = (
    "eff_delay_ms",
    "lpf_T_ms",
    "grip_delay_ms",
    "grip_gain",
    "grip_offset",
    "z_offset_mm",
    "rot_offset_deg",
)
N_PARAMS = len(PARAMS)
G_CTRL_START = 20
G_CTRL_SLICE = slice(
    G_CTRL_START, G_CTRL_START + 2 * N_PARAMS
)  # G[20:34], same as the reader
SIDES = ("left", "right")
DEFAULT_KEPT = (
    "eff_delay_ms",
    "grip_delay_ms",
    "z_offset_mm",
)  # ctrl_param_table_v3_S3 (WALL-OSS-1.0)


class ControlContextError(ValueError):
    code = "control_context_invalid"


@dataclass(frozen=True)
class ControlContext:
    z: Tuple[
        Tuple[Optional[float], ...], Tuple[Optional[float], ...]
    ]  # (left, right) codes, None = masked
    source: str  # "file" | "request"
    kept_params: Tuple[str, ...] = DEFAULT_KEPT
    path: Optional[str] = None
    sha256: Optional[str] = None
    robot_id: Optional[str] = None
    embodiment: Optional[str] = None
    table_sha256: Optional[str] = None
    variant: Optional[str] = None
    created_utc: Optional[str] = None
    date_range: Optional[Sequence[str]] = None

    def arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """(values [14] float64, mask [14] bool) for G[20:34]: left then right, 0 where masked (reader _lookup)."""
        z = np.array(
            [np.nan if x is None else float(x) for side in self.z for x in side],
            dtype=np.float64,
        )
        ok = np.isfinite(z)
        return np.where(ok, z, 0.0), ok

    def info(self) -> Dict[str, Any]:
        _, mask = self.arrays()
        return {
            "version": 1,
            "source": self.source,
            "file": self.path,
            "sha256": self.sha256,
            "robot_id": self.robot_id,
            "embodiment": self.embodiment,
            "table_sha256": self.table_sha256,
            "variant": self.variant,
            "created_utc": self.created_utc,
            "date_range": None if self.date_range is None else list(self.date_range),
            "left": list(self.z[0]),
            "right": list(self.z[1]),
            "slots_set": int(mask.sum()),
            "g_slice": [G_CTRL_SLICE.start, G_CTRL_SLICE.stop],
        }


def encode(value: float, center: float, scale: float) -> float:
    """The training table's code (make_ctrl_v2.py): robust z per embodiment, clipped to +-3, divided by 3."""
    return float(np.clip((value - center) / scale, -3, 3) / 3)


def _codes(v: Any, where: str, kept: Sequence[str]) -> Tuple[Optional[float], ...]:
    if v is None:
        return (None,) * N_PARAMS
    if not isinstance(v, (list, tuple)) or len(v) != N_PARAMS:
        raise ControlContextError(
            f"{where} must be a list of {N_PARAMS} codes (null = masked), got {v!r}"
        )
    out = []
    for j, x in enumerate(v):
        if x is None:
            out.append(None)
            continue
        if isinstance(x, bool):
            raise ControlContextError(
                f"{where}[{j}] ({PARAMS[j]}) must be a number or null, got {x!r}"
            )
        try:
            f = float(x)
        except (TypeError, ValueError) as e:
            raise ControlContextError(
                f"{where}[{j}] ({PARAMS[j]}) must be a number or null, got {x!r}"
            ) from e
        if not np.isfinite(f) or abs(f) > 1.0:
            raise ControlContextError(
                f"{where}[{j}] ({PARAMS[j]}) = {f} outside the trained code range [-1, 1]"
            )
        if PARAMS[j] not in kept:
            raise ControlContextError(
                f"{where}[{j}]: {PARAMS[j]} is not a trained parameter (kept: {list(kept)})"
            )
        out.append(f)
    return tuple(out)


def _check_against_physical(
    ctx: Mapping[str, Any], side: str, z: Sequence[Optional[float]], where: str
) -> None:
    """Every code must re-encode bit for bit from the file's physical value and norm (catches hand edits)."""
    s = ctx["sides"][side]
    phys, norm = s.get("physical"), ctx.get("norm")
    if any(x is not None for x in z) and (
        not isinstance(phys, list)
        or len(phys) != N_PARAMS
        or not isinstance(norm, Mapping)
    ):
        raise ControlContextError(
            f"{where}: codes need sides.{side}.physical [{N_PARAMS}] and norm to be checked"
        )
    for j, x in enumerate(z):
        if x is None:
            continue
        c, sc = norm[PARAMS[j]]
        if phys[j] is None:
            raise ControlContextError(
                f"{where}: {side} {PARAMS[j]} has a code but no physical value"
            )
        e = encode(float(phys[j]), float(c), float(sc))
        if e != x:
            raise ControlContextError(
                f"{where}: {side} {PARAMS[j]} code {x!r} != encode(physical {phys[j]!r}, "
                f"norm {[c, sc]}) = {e!r}"
            )


def parse_context(ctx: Mapping[str, Any], where: str) -> Dict[str, Any]:
    if not isinstance(ctx, Mapping) or ctx.get("schema") != SCHEMA:
        raise ControlContextError(f"{where}: schema must be {SCHEMA!r}")
    if tuple(ctx.get("params") or ()) != PARAMS:
        raise ControlContextError(
            f"{where}: params {ctx.get('params')} != {list(PARAMS)}"
        )
    kept = tuple(ctx.get("kept_params") or ())
    if not kept or any(p not in PARAMS for p in kept):
        raise ControlContextError(
            f"{where}: kept_params {list(kept)} must be a non-empty subset of {list(PARAMS)}"
        )
    if not ctx.get("embodiment") or not ctx.get("robot_id"):
        raise ControlContextError(f"{where}: embodiment and robot_id are required")
    sides = ctx.get("sides")
    if not isinstance(sides, Mapping) or set(sides) != set(SIDES):
        raise ControlContextError(
            f"{where}: sides must hold exactly {list(SIDES)} (null = a masked hand)"
        )
    z = []
    for side in SIDES:
        s = sides[side]
        if s is None:
            z.append((None,) * N_PARAMS)
            continue
        if not isinstance(s, Mapping):
            raise ControlContextError(
                f"{where}: sides.{side} must be an object or null"
            )
        codes = _codes(s.get("z"), f"{where}: sides.{side}.z", kept)
        _check_against_physical(ctx, side, codes, where)
        z.append(codes)
    table = ctx.get("table") or {}
    return {
        "z": (z[0], z[1]),
        "kept_params": kept,
        "robot_id": str(ctx["robot_id"]),
        "embodiment": str(ctx["embodiment"]),
        "table_sha256": table.get("sha256"),
        "variant": table.get("variant"),
        "created_utc": ctx.get("created_utc"),
        "date_range": ctx.get("date_range"),
    }


def load_file(
    path: str,
    embodiment: Optional[str],
    robot_id: Optional[str] = None,
    expected_sha256: Optional[str] = None,
) -> ControlContext:
    """The context of this server's embodiment from a calibration file (fails loudly on any inconsistency)."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as e:
        raise ControlContextError(f"{ENV_FILE}={path}: {e}") from e
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 and sha != expected_sha256.strip().lower():
        raise ControlContextError(
            f"{path}: sha256 {sha} != {ENV_SHA256} {expected_sha256}"
        )
    try:
        doc = json.loads(raw.decode("utf-8"))
    except ValueError as e:
        raise ControlContextError(f"{path}: not JSON ({e})") from e
    items = (
        doc.get("contexts") if isinstance(doc, Mapping) and "contexts" in doc else [doc]
    )
    if not isinstance(items, list) or not items:
        raise ControlContextError(f"{path}: contexts must be a non-empty list")
    parsed = [parse_context(c, f"{path} context {i}") for i, c in enumerate(items)]
    if embodiment is None:
        raise ControlContextError(
            f"{path}: the server has no dataset-v2 embodiment (robot_type / norm_key), "
            "a control context cannot be matched"
        )
    hit = [p for p in parsed if p["embodiment"] == str(embodiment)]
    if len(hit) != 1:
        raise ControlContextError(
            f"{path}: {len(hit)} contexts for the server embodiment {embodiment!r} "
            f"(file has {[p['embodiment'] for p in parsed]})"
        )
    p = hit[0]
    if robot_id is not None and str(robot_id) != p["robot_id"]:
        raise ControlContextError(
            f"{path}: calibrated on robot {p['robot_id']} but the server runs robot_id={robot_id} "
            "(--model-config.robot-id must be the physical robot)"
        )
    return ControlContext(
        z=p["z"],
        source="file",
        kept_params=p["kept_params"],
        path=os.path.abspath(path),
        sha256=sha,
        robot_id=p["robot_id"],
        embodiment=p["embodiment"],
        table_sha256=p["table_sha256"],
        variant=p["variant"],
        created_utc=p["created_utc"],
        date_range=p["date_range"],
    )


def check_training_table(
    ctx: Optional[ControlContext], train_ctrl_cfg: Optional[Mapping[str, Any]]
) -> str:
    """The context must be encoded with the table the model was trained with: the serving data config's
    ``physical_dynamics.ctrl_params`` / ``cerebellum.ctrl_params`` (enabled, ``table_sha256``) against the context's
    table sha256.  Returns a short status for the log / record; raises on a mismatch or a model trained without
    control parameters."""
    if ctx is None:
        return "no file context"
    if train_ctrl_cfg is None:
        return "unchecked (no training data config at hand)"
    if not isinstance(train_ctrl_cfg, Mapping) or not train_ctrl_cfg.get(
        "enabled", True
    ):
        raise ControlContextError(
            "the model's data config has no enabled physical_dynamics.ctrl_params (cerebellum.ctrl_params): "
            "it was never trained with G[20:34] control parameters (unset SERVE_CONTROL_CONTEXT_FILE)"
        )
    want = train_ctrl_cfg.get("table_sha256")
    if not want:
        return "unchecked (the training ctrl_params config pins no table_sha256)"
    if ctx.table_sha256 != want:
        raise ControlContextError(
            f"control context encoded with table {ctx.table_sha256} but the model was trained "
            f"with table {want} (physical_dynamics.ctrl_params.table_sha256 / cerebellum.ctrl_params.table_sha256)"
        )
    return f"table {want} = training table"


def _effective_settings(settings: Any = None) -> Any:
    if settings is not None:
        return settings
    try:
        from wall_x.inference.dual_head._reference.serving.settings import (
            current_serving_settings,
        )

        return current_serving_settings()
    except ImportError:
        return None


def client_override_enabled(settings: Any = None) -> bool:
    settings = _effective_settings(settings)
    if ENV_CLIENT in os.environ:
        return os.environ.get(ENV_CLIENT, "0") == "1"
    if (
        settings is not None
        and getattr(settings, "control_context_client", None) is not None
    ):
        return bool(settings.control_context_client)
    return False


def configured_path(settings: Any = None) -> Optional[str]:
    settings = _effective_settings(settings)
    if settings is not None:
        st_val = getattr(settings, "control_context_file", None)
        if st_val == "":
            return None
        if st_val and str(st_val).strip():
            return str(st_val).strip()
    env_val = os.environ.get(ENV_FILE, "").strip()
    return env_val or None


def file_configured(settings: Any = None) -> bool:
    return configured_path(settings=settings) is not None


def enabled(settings: Any = None) -> bool:
    return file_configured(settings=settings) or client_override_enabled(
        settings=settings
    )


def from_env(
    embodiment: Optional[str], robot_id: Optional[str], settings: Any = None
) -> Optional[ControlContext]:
    settings = _effective_settings(settings)
    if settings is not None:
        st_val = getattr(settings, "control_context_file", None)
        if st_val == "":
            return None
        if st_val and str(st_val).strip():
            sha_st = (
                getattr(settings, "control_context_sha256", None)
                or os.environ.get(ENV_SHA256)
                or None
            )
            if sha_st == "":
                sha_st = None
            return load_file(str(st_val).strip(), embodiment, robot_id, sha_st)
    path = os.environ.get(ENV_FILE, "").strip()
    sha = os.environ.get(ENV_SHA256) or None
    if not path:
        return None
    return load_file(path, embodiment, robot_id, sha)


def _client_kept(
    default: Optional[ControlContext], settings: Any = None
) -> Tuple[str, ...]:
    settings = _effective_settings(settings)
    if default is not None:
        return tuple(default.kept_params)
    raw = os.environ.get(ENV_KEPT, "").strip()
    if (
        not raw
        and settings is not None
        and getattr(settings, "control_context_kept_params", None)
    ):
        raw = str(settings.control_context_kept_params).strip()
    kept = (
        tuple(x.strip() for x in raw.split(",") if x.strip()) if raw else DEFAULT_KEPT
    )
    if any(p not in PARAMS for p in kept):
        raise ControlContextError(
            f"{ENV_KEPT}={raw!r}: unknown parameter (allowed {list(PARAMS)})"
        )
    return kept


_ROBOT_ID_CTX_CACHE: Dict[Tuple[str, str, str], Optional[ControlContext]] = {}


def _resolve_by_robot_id(
    obs_robot_id: str, default: ControlContext
) -> Optional[ControlContext]:
    rid = obs_robot_id.strip()
    if not rid or rid == str(default.robot_id or ""):
        return default
    base_dir = os.path.dirname(default.path) if default.path else ""
    emb = str(default.embodiment or "")
    key = (base_dir, emb, rid)
    if key in _ROBOT_ID_CTX_CACHE:
        return _ROBOT_ID_CTX_CACHE[key]
    ctx: Optional[ControlContext] = None
    if base_dir and emb and rid.isalnum():
        cand = os.path.join(base_dir, f"{rid}.{emb}.deploy.ctx.json")
        if os.path.isfile(cand):
            try:
                loaded = load_file(cand, emb, rid)
                if (
                    not default.table_sha256
                    or loaded.table_sha256 == default.table_sha256
                ):
                    ctx = loaded
            except Exception as exc:
                logger.warning(
                    "[ControlContext] failed loading peer robot_id=%s ctx %s: %s",
                    rid,
                    cand,
                    exc,
                )
    _ROBOT_ID_CTX_CACHE[key] = ctx
    logger.info(
        "[ControlContext] request robot_id=%r != default robot_id=%r -> %s",
        rid,
        default.robot_id,
        f"loaded {ctx.path}" if ctx is not None else "masked (slots_set=0)",
    )
    return ctx


def resolve(
    obs: Mapping[str, Any], default: Optional[ControlContext], settings: Any = None
) -> Optional[ControlContext]:
    """The context of this request (None = slots stay masked).  default = the startup file context."""
    req = obs.get(REQUEST_KEY) if isinstance(obs, Mapping) else None
    if req is None:
        if default is not None and isinstance(obs, Mapping):
            obs_rid = obs.get("robot_id")
            if isinstance(obs_rid, (str, int)) and str(obs_rid).strip():
                return _resolve_by_robot_id(str(obs_rid), default)
        return default
    if not client_override_enabled(settings=settings):
        raise ControlContextError(
            f"obs['{REQUEST_KEY}'] sent but the server does not accept it ({ENV_CLIENT} is not 1)"
        )
    if (
        not isinstance(req, Mapping)
        or set(req) - {"left", "right"}
        or "left" not in req
        or "right" not in req
    ):
        raise ControlContextError(
            f"obs['{REQUEST_KEY}'] must be {{'left': [7 codes | null] | null, 'right': ...}}"
        )
    kept = _client_kept(default, settings=settings)
    z = (
        _codes(req["left"], f"obs['{REQUEST_KEY}']['left']", kept),
        _codes(req["right"], f"obs['{REQUEST_KEY}']['right']", kept),
    )
    canon = json.dumps(
        {"left": list(z[0]), "right": list(z[1])}, sort_keys=True
    ).encode()
    return ControlContext(
        z=z,
        source="request",
        kept_params=kept,
        sha256=hashlib.sha256(canon).hexdigest(),
        robot_id=None if default is None else default.robot_id,
        embodiment=None if default is None else default.embodiment,
        table_sha256=None if default is None else default.table_sha256,
        variant=None if default is None else default.variant,
    )


def apply_to_payload(
    payload: Dict[str, Any], ctx: Optional[ControlContext]
) -> Dict[str, Any]:
    """Write the context into one Physical Dynamics sample payload in place, matching the training reader's
    CtrlParams.apply in ``always`` mode without jitter."""
    if ctx is None:
        return payload
    vals, mask = ctx.arrays()
    if not mask.any():
        return payload  # reader: n_missing, payload untouched
    for k in ("G", "G_n"):
        g = np.array(payload[k], dtype=np.float64, copy=True)
        g[G_CTRL_SLICE] = np.where(mask, vals, 0.0)
        payload[k] = g
    gm = np.array(payload["G_mask"], dtype=bool, copy=True)
    gm[G_CTRL_SLICE] = mask
    payload["G_mask"] = gm
    return payload


def metadata(ctx: Optional[ControlContext], settings: Any = None) -> Dict[str, Any]:
    md = {
        "version": 1,
        "schema": SCHEMA,
        "params": list(PARAMS),
        "g_slice": [G_CTRL_SLICE.start, G_CTRL_SLICE.stop],
        "encoding": "clip((v - center) / scale, -3, 3) / 3 per embodiment; null = masked; G[20:27] left, G[27:34] right",
        "client_override": client_override_enabled(settings=settings),
        "request_key": REQUEST_KEY,
    }
    md["context"] = None if ctx is None else ctx.info()
    return md


def _try_write_record_doc(target_dir: str, doc: Dict[str, Any]) -> str:
    os.makedirs(target_dir, exist_ok=True)
    out = os.path.join(
        target_dir,
        f"control_context_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.json",
    )
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    os.replace(tmp, out)
    return out


def write_startup_record(
    ctx: Optional[ControlContext],
    record_dir: Optional[str] = None,
    settings: Any = None,
) -> Optional[str]:
    """Copy of the context next to the request records (SERVE_RECORD_DIR): file path, sha256, codes and the file
    itself, so every recorded session can be traced back to the calibration it ran with.
    Falls back to ``/tmp/wall_x.inference.dual_head._reference_serving/<pid>/records`` if ``record_dir`` is on a read-only mount. Never raises.
    """
    settings = _effective_settings(settings)
    record_dir = (
        record_dir
        if record_dir is not None
        else (os.environ.get(ENV_RECORD_DIR) or getattr(settings, "record_dir", None))
    )
    if not record_dir or (
        ctx is None and not client_override_enabled(settings=settings)
    ):
        return None
    try:
        doc = {
            "loaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pid": os.getpid(),
            "env": {
                k: os.environ.get(k)
                for k in (ENV_FILE, ENV_SHA256, ENV_CLIENT, ENV_KEPT)
            },
            "metadata": metadata(ctx, settings=settings),
        }
        if ctx is not None and ctx.path:
            with open(ctx.path, encoding="utf-8") as f:
                doc["file_content"] = json.load(f)
    except Exception as e:
        logger.warning("[ControlContext] startup record preparation failed: %s", e)
        return None

    try:
        return _try_write_record_doc(record_dir, doc)
    except OSError as primary_err:
        fallback_dir = os.path.join(
            tempfile.gettempdir(),
            "wall_x.inference.dual_head._reference_serving",
            str(os.getpid()),
            "records",
        )
        try:
            written = _try_write_record_doc(fallback_dir, doc)
            logger.warning(
                "[ControlContext] primary record_dir %s unwritable (%s); wrote startup record to fallback %s",
                record_dir,
                primary_err,
                written,
            )
            return written
        except Exception as fallback_err:
            logger.warning(
                "[ControlContext] startup record in %s (and fallback %s) failed: %s / %s",
                record_dir,
                fallback_dir,
                primary_err,
                fallback_err,
            )
            return None
    except Exception as e:  # recording must never stop serving
        logger.warning(
            "[ControlContext] startup record in %s failed: %s", record_dir, e
        )
        return None
