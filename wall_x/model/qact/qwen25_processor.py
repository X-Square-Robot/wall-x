"""Load Wall-OSS-0.5 processors across Transformers serialization formats."""

import json
import os
from pathlib import Path

from transformers import AutoProcessor, __version__


def trust_action_tokenizer_code():
    """Only the invoking environment may authorize custom FAST processor code."""
    return os.environ.get("WALLX_TRUST_REMOTE_CODE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def load_action_tokenizer(path):
    return AutoProcessor.from_pretrained(
        path, trust_remote_code=trust_action_tokenizer_code()
    )


def load_processor(path):
    kwargs = {}
    config = Path(path) / "tokenizer_config.json"
    if __version__.startswith("4.") and config.is_file():
        # Transformers 5 stores additional tokens as a list under a key that
        # Transformers 4 reserves for named tokens. Keep the original token IDs.
        extra = json.loads(config.read_text(encoding="utf-8")).get(
            "extra_special_tokens"
        )
        if isinstance(extra, list):
            kwargs.update(extra_special_tokens={}, additional_special_tokens=extra)
    return AutoProcessor.from_pretrained(path, use_fast=True, **kwargs)
