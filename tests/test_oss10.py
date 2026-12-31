"""Offline checks for the WALL-OSS-1.0 desktop inference path."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from wall_x.inference.dual_head._dataset.physical_dynamics.blocks import (
    PhysicalDynamicsBlockConfig,
)
from wall_x.inference.dual_head._reference.infer.physical_dynamics.serving import (
    PdServing,
)
from wall_x.inference.oss10 import bundle
from wall_x.inference.oss10.engine import run_selfcheck
from wall_x.model.physical_dynamics.config import PhysicalDynamicsConfig
from wall_x.model.physical_dynamics.forward import layout_args
from wall_x.model.physical_dynamics.rows import output_heads


def test_verify_files_and_detect_modified_asset(tmp_path, monkeypatch):
    asset = tmp_path / "model.safetensors"
    from safetensors.torch import save_file

    save_file({"a": torch.zeros(2)}, asset)
    manifest = {
        "format": 2,
        "model_id": bundle.MODEL_ID,
        "step": 24,
        "files": {asset.name: hashlib.sha256(asset.read_bytes()).hexdigest()},
    }
    raw = json.dumps(manifest).encode()
    (tmp_path / "mot.json").write_bytes(raw)
    bundle.verify_release(tmp_path)
    # Rebranding a release must not invalidate a parent recorded in an older DCP.
    manifest["model_id"] = "legacy-model-id"
    (tmp_path / "mot.json").write_text(json.dumps(manifest))
    assert bundle.identity(tmp_path)["model_id"] == "legacy-model-id"
    asset.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        bundle.verify_release(tmp_path)
    asset.unlink()
    with pytest.raises(ValueError, match="Missing"):
        bundle.verify_release(tmp_path)


def test_wrong_golden_rejected_before_inference(tmp_path):
    manifest = {
        "model": bundle.MODEL_ID,
        "reference_backend": "pytorch",
        "bundle_sha256": "wrong",
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="different checkpoint"):
        from types import SimpleNamespace

        run_selfcheck(
            SimpleNamespace(
                model_id=bundle.MODEL_ID, package_identity={"manifest_sha256": "a" * 64}
            ),
            tmp_path,
        )


@pytest.mark.parametrize(
    "history,paired,state_only", [(0, 65, 65), (2, 69, 67), (4, 73, 69)]
)
def test_compact_prompt(history, paired, state_only):
    serving = PdServing.__new__(PdServing)
    serving.H = 32
    serving.cfg = PhysicalDynamicsBlockConfig(use_g_row=False, compact_sr_tokens=True)
    assert serving.action_tokens(history) == paired
    assert serving.action_tokens(history, has_hist_cmd=False) == state_only


def test_compact_layout_and_output_scatter():
    # History S only, current S/R, terminal S only, then one padding token.
    pd = {
        "pd_role": torch.tensor([[[1, 0], [1, 2], [2, 0]]]),
        "pd_tok_row": torch.tensor([[0, 1, 1, 2, -1]]),
        "pd_tok_field": torch.tensor([[0, 0, 1, 0, 0]]),
        "pd_tok_valid": torch.tensor([[True, True, True, True, False]]),
        "pd_row_valid": torch.ones(1, 3, dtype=torch.bool),
        "pd_block_id": torch.zeros(1, 3, dtype=torch.long),
        "pd_block_tau": torch.ones(1, 1),
        "pd_known": torch.tensor([[True, False, False]]),
        "pd_pos": torch.tensor([[3, 4, 5]]),
        "pd_key_hidden": torch.zeros(1, 3, dtype=torch.bool),
    }
    layout = layout_args(pd)
    assert layout["pos"].tolist() == [[3, 4, 4, 5, 0]]
    assert layout["block_id"].tolist() == [[0, 0, 0, 0, -1]]
    assert layout["known"].tolist() == [[True, False, False, False, False]]
    proj = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.ones_(proj.weight)
    ap = SimpleNamespace(
        pd_compact_sr_tokens=True,
        action_hidden_size=1,
        action_proj_back=proj,
        pd_out_R=proj,
    )
    state, command = output_heads(ap, torch.arange(1.0, 6.0).view(1, 5, 1), pd=pd)
    assert state.flatten().tolist() == [1, 2, 4]
    assert command.flatten().tolist() == [0, 3, 0]


def test_compact_requires_matching_model_flags():
    with pytest.raises(ValueError, match="PD Clean"):
        PhysicalDynamicsConfig(compact_sr_tokens=True)
    PhysicalDynamicsConfig(
        compact_sr_tokens=True, drop_g_and_ctrl=True, masked_token_compaction=False
    )
