"""Transport-safe WALL-OSS-1.0 request errors and synchronous extensions."""

import logging
import re
from contextlib import contextmanager

LOG = logging.getLogger(__name__)


class RequestError(ValueError):
    """Only controlled public messages may be sent to the caller."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@contextmanager
def validate(code, message):
    """Translate conversion errors without reflecting any client data."""
    try:
        yield
    except RequestError:
        raise
    except (ValueError, TypeError, OverflowError, KeyError, IndexError) as exc:
        raise RequestError(code, message) from exc


def public_request(payload):
    return isinstance(payload, dict) and (
        "observation" in payload
        or "embodiment" in payload
        or payload.get("api_schema") == "public_v2"
    )


def correlation_id(payload):
    value = payload.get("request_id")
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", value):
        return value
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 2**63:
        return value
    return None


def normalize(payload, *, horizon=32, nfe=10):
    """Consume sync client sidecars before strict model field validation."""
    if not isinstance(payload, dict) or len(payload) > 48:
        raise RequestError("invalid_request", "Expected a bounded Form 2 map")
    data = payload.copy()
    if "request_id" in data and correlation_id(data) is None:
        raise RequestError("invalid_request", "Invalid request_id")
    data.pop("request_id", None)
    if data.get("normalization", "provided") != "provided" or "normalizer" in data:
        raise RequestError(
            "normalization_conflict", "Use provided normalization without overrides"
        )
    if data.get("api_schema", "public_v2") != "public_v2":
        raise RequestError("unsupported_capability", "Expected public_v2 Form 2")
    if (
        data.pop("policy_mode", "pi05") not in ("pi05", "sync")
        or data.get("infer_type", "sync") != "sync"
    ):
        raise RequestError(
            "unsupported_capability",
            "Only synchronous base policy inference is supported",
        )
    if data.pop("use_rtc", False) is not False or any(
        k in data
        for k in (
            "rtc",
            "rtc_mode",
            "prev_action_chunk",
            "pd_rtc",
            "cb_rtc",
            "control_context",
            "control_mode",
            "dof_mask",
        )
    ):
        raise RequestError(
            "unsupported_capability",
            "RTC and request-level control overrides are unavailable",
        )
    for key, expected in (
        ("action_horizon", horizon),
        ("inference_delay", 0),
        ("num_flow_steps", nfe),
    ):
        value = data.pop(key, expected)
        if not isinstance(value, int) or isinstance(value, bool) or value != expected:
            raise RequestError("unsupported_capability", f"Expected {key}={expected}")
    for name in (
        "kick_state",
        "flow_state",
        "induction_recovery",
        "executed_trajectory",
    ):
        data.pop(name, None)
    # Only explicit telemetry namespaces are forward-compatible. Unknown
    # control fields still go through the strict schema below.
    for name in tuple(data):
        if isinstance(name, str) and (
            name in ("metadata", "telemetry")
            or re.fullmatch(r"(?:meta|telemetry|debug)_[a-zA-Z0-9_]{1,48}", name)
        ):
            LOG.debug("Ignoring client metadata field %s", name)
            data.pop(name)
    obs = data.get("observation")
    if isinstance(obs, dict) and "extra_state" in obs:
        data["observation"] = obs.copy()
        data["observation"].pop("extra_state")
    return data
