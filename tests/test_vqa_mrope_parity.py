"""Parity tests for Qwen3.5 VQA 3D M-RoPE position_ids during generation."""

from __future__ import annotations

import torch

from wall_x.model.qact.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from wall_x.model.qact.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
)


def _tiny_model(image_token_id: int = 151655, video_token_id: int = 151656):
    cfg = Qwen3_5Config(
        text_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 152000,
            "layer_types": ["full_attention"],
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [2, 1, 1],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 2,
            "in_channels": 3,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 64,
            "num_position_embeddings": 256,
        },
        vla_config={"dim_inputs": [64, 64]},
        image_token_id=image_token_id,
        video_token_id=video_token_id,
        _skip_validation=True,
    )
    return Qwen3_5ForConditionalGeneration(cfg).eval()


def _build_synthetic_vqa_batch(
    image_counts: list[int],
    *,
    grid_h: int = 16,
    grid_w: int = 16,
    merge: int = 2,
    image_token_id: int = 151655,
    pad_token_id: int = 0,
):
    tokens_per_img = (grid_h // merge) * (grid_w // merge)
    seqs = []
    grids = []
    for n_img in image_counts:
        seq = [10, 11, 12]
        for idx in range(n_img):
            seq.extend([20 + idx, 151652])
            seq.extend([image_token_id] * tokens_per_img)
            seq.append(151653)
            grids.append([1, grid_h, grid_w])
        seq.extend([30, 31, 32, 33])
        seqs.append(seq)
    max_len = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for row, seq in enumerate(seqs):
        pad = max_len - len(seq)
        input_ids[row, pad:] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row, pad:] = 1
    image_grid_thw = torch.tensor(grids, dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "image_grid_thw": image_grid_thw,
    }


def test_prepare_position_ids_auto_derives_mm_token_type_ids_single_and_batch():
    model = _tiny_model()
    for counts in ([9], [9, 8]):
        enc = _build_synthetic_vqa_batch(counts)
        assert "mm_token_type_ids" not in enc
        bsz, seq_len = enc["input_ids"].shape

        model.model.rope_deltas = None
        pos_ref = model.model.compute_3d_position_ids(
            input_ids=enc["input_ids"],
            image_grid_thw=enc["image_grid_thw"],
            inputs_embeds=torch.zeros((bsz, seq_len, 64)),
            attention_mask=enc["attention_mask"],
        )
        ref_deltas = model.model.rope_deltas.clone()

        model.model.rope_deltas = None
        pos_gen = model._prepare_position_ids_for_generation(
            enc["input_ids"], dict(enc)
        )
        gen_deltas = model.model.rope_deltas.clone()

        assert pos_gen.shape == (4, bsz, seq_len)
        assert torch.equal(pos_gen[1:], pos_ref)
        assert torch.equal(gen_deltas, ref_deltas)
        assert (gen_deltas < 0).all()

        # Verify decode step-1 increment used by batched FSM decode.
        step1 = pos_gen[..., -1:] + 1
        next_mask = torch.cat(
            [enc["attention_mask"], torch.ones((bsz, 1), dtype=torch.long)], dim=1
        )
        text_pos_1 = next_mask.long().cumsum(-1)[:, -1:] - 1
        assert torch.equal(step1[0], text_pos_1)
        assert torch.equal(
            step1[1:], (text_pos_1 + gen_deltas).unsqueeze(0).expand(3, -1, -1)
        )
