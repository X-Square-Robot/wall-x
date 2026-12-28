"""Load Wall-OSS-0.5 processors across Transformers serialization formats."""

import json
from pathlib import Path

from transformers import AutoProcessor, __version__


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
