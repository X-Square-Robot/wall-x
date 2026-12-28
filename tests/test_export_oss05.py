import json

import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file

from wall_x.trainer.export_oss05 import export


@pytest.fixture
def checkpoint(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    layout = {"z": 2, "a": 1, "action_padding": 1}
    config = {
        "model_type": "qwen2_5",
        "model": {"config_path": "/private/model"},
        "task": {"dof_config": layout, "agent_pos_config": layout},
        "data": {
            "dataset_type": "lerobot",
            "data_path": "/private/train",
            "state_bins": 512,
        },
        "_raw_data": {"host": "private"},
    }
    (root / "config.yml").write_text(yaml.safe_dump(config, sort_keys=False))
    stats = {"q01": [-1] * 3, "q99": [1] * 3}
    for name, value in {
        "config": {"model_type": "qwen2_5_vl", "_name_or_path": "/private/model"},
        "tokenizer_config": {"tokenizer_file": "/private/tokenizer.json"},
        "tokenizer": {"model": {"vocab": {"/": 0}}},
        "preprocessor_config": {},
        "vocab": {"/": 0},
        "norm_stats": {"norm_stats": {"action": stats, "observation.state": stats}},
    }.items():
        (root / f"{name}.json").write_text(json.dumps(value))
    (root / "optimizer.pth").write_bytes(b"private")
    save_file(
        {
            "action_preprocessor.action_proj_back.weight": torch.arange(8)
            .reshape(4, 2)
            .float(),
            "model.embed_tokens.weight": torch.ones(2, 2, dtype=torch.bfloat16),
            "visual.patch_embed.proj.weight": torch.zeros(2),
            "action_preprocessor.normalizer_action.min./private/train": torch.zeros(4),
        },
        root / "model.safetensors",
        metadata={"experiment": "private"},
    )
    return root


def test_export_rejects_boolean_dimension(checkpoint, tmp_path):
    path = checkpoint / "config.yml"
    cfg = yaml.safe_load(path.read_text())
    cfg["task"]["dof_config"]["a"] = True
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="Invalid dof_config"):
        export(checkpoint, tmp_path / "out")


def test_portable_export(checkpoint, tmp_path):
    out = tmp_path / "package"
    before = {p.name: p.read_bytes() for p in checkpoint.iterdir()}
    assert export(checkpoint, out) == (3, 1)
    assert {p.name: p.read_bytes() for p in checkpoint.iterdir()} == before
    assert {p.name for p in out.iterdir()} == set(before) - {"optimizer.pth"}
    assert all(b"private" not in p.read_bytes() for p in out.iterdir())
    cfg = yaml.safe_load((out / "config.yml").read_text())
    assert list(cfg["task"]["dof_config"]) == ["z", "a", "action_padding"]
    assert cfg["data"]["state_bins"] == 512
    assert cfg["model"]["processor_path"] == "."
    original = load_file(checkpoint / "model.safetensors")
    for name, value in load_file(out / "model.safetensors").items():
        torch.testing.assert_close(value, original[name], atol=0, rtol=0)
    with pytest.raises(FileExistsError):
        export(checkpoint, out)
    with pytest.raises(ValueError, match="outside"):
        export(checkpoint, checkpoint / "new")


@pytest.mark.parametrize(
    "bad", ["stats", "nan", "model", "path", "missing", "head", "buffer", "shards"]
)
def test_export_rejects_incompatible_inputs(checkpoint, tmp_path, bad):
    out = tmp_path / "package"
    if bad in ("stats", "nan"):
        path = checkpoint / "norm_stats.json"
        data = json.loads(path.read_text())
        data["norm_stats"]["action"]["q01"] = (
            [] if bad == "stats" else [float("nan")] * 3
        )
        path.write_text(json.dumps(data))
    elif bad in ("model", "path"):
        path = checkpoint / "config.yml"
        cfg = yaml.safe_load(path.read_text())
        if bad == "model":
            cfg["model_type"] = "mot2612"
        else:
            cfg["data"]["key_mappings"] = {"state": "/private/path"}
        path.write_text(yaml.safe_dump(cfg))
    elif bad == "missing":
        (checkpoint / "tokenizer.json").unlink()
    elif bad == "shards":
        (checkpoint / "model.safetensors.index.json").write_text("{}")
    else:
        path = checkpoint / "model.safetensors"
        state = load_file(path)
        if bad == "head":
            state["action_preprocessor.action_proj_back.weight"] = torch.ones(3, 2)
        else:
            state["action_preprocessor.normalizer_action.extra"] = torch.ones(1)
        save_file(state, path)
    with pytest.raises((ValueError, FileNotFoundError)):
        export(checkpoint, out)
    assert not out.exists()
    assert not list(tmp_path.glob(".oss05-*"))


def test_legacy_encoding_survives_cleanup(checkpoint, tmp_path):
    path = checkpoint / "config.yml"
    cfg = yaml.safe_load(path.read_text())
    cfg["data"].pop("state_bins")
    cfg["_raw_data"].update(state_bins=512, max_length=4096)
    cfg["data"]["use_state_string_representation"] = True
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "portable"
    export(checkpoint, out)
    result = yaml.safe_load((out / "config.yml").read_text())
    assert result["task"]["use_state_string_representation"]
    assert result["data"]["state_bins"] == 512
    assert result["data"]["max_length"] == 4096
    assert "_raw_data" not in result
