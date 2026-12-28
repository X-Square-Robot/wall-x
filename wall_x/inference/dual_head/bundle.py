"""Shared weight layout and streaming checksums."""

import hashlib

SCOPES = ("ex_normal", "ex_normal/gripper-G")
WEIGHTS = "model.safetensors"
PROCESSOR = (
    "tokenizer.json",
    "processor_config.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)
NORMALIZERS = ("normalizer_action", "normalizer_propri")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
