"""Explicit opt-in for custom processor code in action-tokenizer loading.

Hugging Face processors can ship Python modules (``auto_map``) that are only
imported when ``trust_remote_code=True``. The action-tokenizer path can come
from checkpoint-local files, so Wall-X never enables this on its own: the
opt-in comes from the caller or from the ``WALLX_TRUST_REMOTE_CODE``
environment variable, never from checkpoint or training config files.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from transformers import AutoProcessor

logger = logging.getLogger(__name__)

TRUST_REMOTE_CODE_ENV = "WALLX_TRUST_REMOTE_CODE"
_TRUE_VALUES = {"1", "true", "yes", "on"}


def resolve_trust_remote_code(trust_remote_code: Optional[bool] = None) -> bool:
    """Return whether custom processor code may be imported.

    Args:
        trust_remote_code: Explicit setting from the calling code. When ``None``,
            the ``WALLX_TRUST_REMOTE_CODE`` environment variable decides
            (``1``/``true``/``yes``/``on``); otherwise it is off.

    Returns:
        ``True`` only when the user opted in.
    """
    if trust_remote_code is not None:
        return bool(trust_remote_code)
    value = os.environ.get(TRUST_REMOTE_CODE_ENV, "")
    return value.strip().lower() in _TRUE_VALUES


def load_action_tokenizer_processor(
    path: str, trust_remote_code: Optional[bool] = None
) -> Any:
    """Load an action-tokenizer processor with an explicit remote-code setting.

    Args:
        path: Local directory or Hugging Face repo id of the action tokenizer.
        trust_remote_code: Explicit setting; see :func:`resolve_trust_remote_code`.

    Returns:
        The loaded processor.

    Raises:
        ValueError: If the processor needs custom code and the user has not
            opted in.
    """
    trust = resolve_trust_remote_code(trust_remote_code)
    if trust:
        logger.warning(
            "Loading action tokenizer from %s with trust_remote_code=True; "
            "custom processor code it references will be imported. Only enable "
            "%s for checkpoints and tokenizers you trust.",
            path,
            TRUST_REMOTE_CODE_ENV,
        )
    try:
        return AutoProcessor.from_pretrained(path, trust_remote_code=trust)
    except ValueError as exc:
        if trust or "trust_remote_code" not in str(exc):
            raise
        raise ValueError(
            f"The action tokenizer at {path} requires custom processor code "
            "(for example the FAST tokenizer's processing module). Wall-X does "
            "not import it by default. If you trust this tokenizer, set "
            f"{TRUST_REMOTE_CODE_ENV}=1 in the environment and run again."
        ) from exc
