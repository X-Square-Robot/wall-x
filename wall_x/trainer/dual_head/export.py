"""Verify distributed training snapshots and project shared runtime tensors."""

import json

import torch
import torch.distributed.checkpoint as dcp
import yaml
from safetensors.torch import save_file

from wall_x.inference.dual_head._dataset.physical_dynamics.fetch import MODEL_DT_SEC
from wall_x.inference.dual_head.bundle import NORMALIZERS, SCOPES, WEIGHTS, sha256

from .data import fingerprint

EMBED = "model.language_model.embed_tokens.weight"
HEAD = "lm_head.weight"
PREFIX = "model.action_processor."


def write_config(path, data):
    text = yaml.safe_dump(data, sort_keys=False)
    if "/mnt/" in text or "../" in text:
        raise ValueError(f"Non-portable paths in {path}")
    path.write_text(text)


def verified_training_step(step, norm):
    if not (step / "_SUCCESS").is_file():
        raise ValueError("Incomplete training checkpoint")
    trainer = json.loads((step / "trainer.json").read_text())
    contract = trainer["contract"]
    manifest = json.loads((step.parent / "data_manifest.json").read_text())
    sig = manifest["signature"]
    episodes = manifest["episodes"]
    if (
        fingerprint(sig) != manifest["fingerprint"]
        or manifest["fingerprint"] != contract["data_fingerprint"]
        or fingerprint(episodes) != manifest["episodes_sha256"]
        or not episodes
    ):
        raise ValueError("Training data manifest mismatch")
    from .normalization import same_scales

    stats = step.parent / "pd_stats.json"
    saved = json.loads(stats.read_text())
    if (
        sha256(stats) != contract["stats_sha256"]
        or not same_scales(saved, norm)
        or fingerprint(saved) != sig["normalizer_sha256"]
        or sig["model_dt_sec"]
        != (0.05 if norm.get("embodiment") == "libero_panda" else MODEL_DT_SEC)
    ):
        raise ValueError("Training normalizer or timing mismatch")
    return trainer, episodes, sig


def read_model(step, shapes):
    reader = dcp.FileSystemReader(str(step / "distributed"))
    meta = reader.read_metadata().state_dict_metadata
    saved = {
        k.removeprefix("model."): v for k, v in meta.items() if k.startswith("model.")
    }
    expected = (
        set(shapes)
        | {HEAD}
        | {PREFIX + n + "._normalizer_metadata" for n in NORMALIZERS}
    )
    if set(saved) != expected:
        raise ValueError(
            f"DCP model key mismatch: {sorted(set(saved) ^ expected)[:10]}"
        )
    for k, v in saved.items():
        dtype = torch.uint8 if k.endswith("._normalizer_metadata") else torch.float32
        if v.properties.dtype != dtype or (k in shapes and tuple(v.size) != shapes[k]):
            raise ValueError(f"DCP shape or dtype mismatch: {k}")
    state = {
        k: torch.empty(v.size, dtype=v.properties.dtype, device="cpu")
        for k, v in saved.items()
    }
    dcp.load({"model": state}, storage_reader=reader, no_dist=True)
    return state


def canonicalize(state, base):
    if not torch.equal(state.pop(HEAD), state[EMBED]):
        raise ValueError("lm_head differs from tied embeddings")
    for name in NORMALIZERS:
        ref = torch.load(base / (name + ".pth"), map_location="cpu", weights_only=True)
        prefix = PREFIX + name + "."
        if {k[len(prefix) :] for k in state if k.startswith(prefix)} != set(ref):
            raise ValueError(f"Invalid {name} keys")
        for key, value in ref.items():
            actual = state[prefix + key]
            if actual.dtype != value.dtype or not torch.equal(actual, value):
                raise ValueError(f"Normalizer mismatch: {name}.{key}")
        del state[prefix + "_normalizer_metadata"]
    return state


def desktop_shapes(shapes):
    prefixes = tuple(PREFIX + name + "." for name in NORMALIZERS)
    return {
        k: shape
        for k, shape in shapes.items()
        if not k.startswith(prefixes) or k.rsplit(".", 1)[-1] in SCOPES
    }


def desktop_normalizer(ref):
    """Rebuild metadata and storage so omitted scopes leave no serialized bytes."""
    key = "_normalizer_metadata"
    meta = json.loads(bytes(ref[key].tolist()))
    meta["scopes"] = {s: meta["scopes"][s] for s in SCOPES}
    meta["skipped"] = [s for s in meta["skipped"] if s in SCOPES]
    result = {key: torch.tensor(list(json.dumps(meta).encode()), dtype=torch.uint8)}
    for name, value in ref.items():
        if name.rsplit(".", 1)[-1] in SCOPES:
            result[name] = value.clone()
    return result


def write_desktop_weights(state, root, shapes):
    for name in NORMALIZERS:
        ref = torch.load(root / (name + ".pth"), map_location="cpu", weights_only=True)
        for key, value in ref.items():
            if key != "_normalizer_metadata" and not torch.equal(
                value, state[PREFIX + name + "." + key]
            ):
                raise ValueError(f"Inconsistent {name} tensor: {key}")
    save_file({k: state[k] for k in shapes}, root / WEIGHTS)
