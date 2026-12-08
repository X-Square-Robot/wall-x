"""Conditional activation checkpointing helper (``maybe_checkpoint``).

Thin wrapper around ``torch.utils.checkpoint.checkpoint`` that lets callers
toggle ckpt per-call via an ``enabled`` kwarg instead of writing if/else at
every call site. Selection policy (which layers ckpt, every-Nth, etc.)
stays with the caller — this helper only does the conditional dispatch.

Defaults follow the wall-x convention:
- use_reentrant=False preserves the source model's FSDP2 checkpointing
  convention. Reentrant checkpointing is not supported by this port.
- ``preserve_rng_state=False`` — our recomputed forward has no RNG ops
  (dropout=0, no stochastic depth), so the RNG state save/restore is just
  overhead.
"""

from __future__ import annotations

from typing import Any, Callable

import torch.utils.checkpoint as _ckpt


def maybe_checkpoint(
    func: Callable[..., Any],
    *args: Any,
    enabled: bool = True,
    use_reentrant: bool = False,
    preserve_rng_state: bool = False,
    **kwargs: Any,
) -> Any:
    """Call ``func`` via ``torch.utils.checkpoint`` when ``enabled``, else direct.

    Args:
        func: The function to run (and recompute on backward when enabled).
        *args, **kwargs: Forwarded to ``func``.
        enabled: When False, calls ``func(*args, **kwargs)`` directly with no
            checkpointing — the activation stays in memory.
        use_reentrant: Forwarded to ``torch.utils.checkpoint``. Default False;
            True is outside the supported FSDP2 execution path.
        preserve_rng_state: Forwarded to ``torch.utils.checkpoint``. Default
            False — our forward paths have no RNG ops.

    Returns:
        Whatever ``func`` returns.
    """
    if not enabled:
        return func(*args, **kwargs)
    return _ckpt.checkpoint(
        func,
        *args,
        use_reentrant=use_reentrant,
        preserve_rng_state=preserve_rng_state,
        **kwargs,
    )
