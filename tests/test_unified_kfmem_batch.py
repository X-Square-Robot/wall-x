"""Comprehensive unit tests for zero-task_id unified VQA, sparse ring, and batched serving."""

from __future__ import annotations

import asyncio
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wall_x.serving.keyframe_memory.boxes import crop_to_box
from wall_x.serving.keyframe_memory.config import KeyframeMemoryConfig
from wall_x.serving.keyframe_memory.grammar import (
    SelectionGrammar,
    SelectionTokens,
    parse_selection,
)
from wall_x.serving.keyframe_memory.prompts import (
    SELECTION_QUESTION_UNIFIED,
    inject_memory,
    selection_prompt,
)
from wall_x.serving.keyframe_memory.state import (
    FULL_FRAME_BOX,
    Frame,
    KeyframeBank,
    MemoryState,
    Selection,
    needed_ring_frames,
)
from wall_x.serving.robodojo.memory_protocol import (
    initial_state,
    parse_request,
    response_state,
)
from wall_x.serving.robodojo.protocol.messages import MessageType
from wall_x.serving.robodojo.protocol.schemas import Frame as WsFrame
from wall_x.serving.robodojo.server import PolicyServer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_client_module():
    candidates = []
    if env_root := os.environ.get("XPOLICYLAB_ROOT"):
        candidates.append(Path(env_root) / "policy" / "WallX" / "memory_client.py")
    candidates.append(
        REPO_ROOT.parent / "XPolicyLab" / "policy" / "WallX" / "memory_client.py"
    )
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        pytest.skip("XPolicyLab policy/WallX/memory_client.py not present as sibling")
    spec = importlib.util.spec_from_file_location("wallx_memory_client", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dummy_tokens() -> SelectionTokens:
    return SelectionTokens(
        write=100,
        skip=101,
        end=102,
        slots=tuple(range(200, 216)),
        box_open=300,
        comma=301,
        middle=302,
        box_close=303,
        digits=tuple(range(400, 410)),
        view_current=500,
        view_recent=501,
    )


def test_zero_task_id_branching_in_serving_and_adapter():
    forbidden = (
        "match_and_pick_from_conveyor",
        "imitate_sorting_sequence",
        "BOX_TASK",
        "uses_memory(",
        "uses_boxes(",
        "short_term_taps(",
    )
    roots = [REPO_ROOT / "wall_x" / "serving"]
    sibling_xpl = REPO_ROOT.parent / "XPolicyLab" / "policy" / "WallX"
    if sibling_xpl.is_dir():
        roots.append(sibling_xpl)
    hits = []
    for root in roots:
        for path in root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for pat in forbidden:
                if pat in text:
                    hits.append(f"{path}: {pat}")
    assert hits == [], f"Found forbidden task_id branching: {hits}"


def test_unified_vqa_grammar_and_parsing():
    tok = _dummy_tokens()
    g = SelectionGrammar(tok, prompt_length=5, max_writes=4, boxes=True, unified_vqa=True)

    # Step 0: only write or skip
    assert g.allowed([]) == ([tok.write, tok.skip], [])
    # After skip: only view tokens
    assert g.allowed([tok.skip]) == ([tok.view_current, tok.view_recent], [])
    # After write: must pick >=1 slot (end forbidden)
    allowed_first, _ = g.allowed([tok.write])
    assert tok.end not in allowed_first
    assert len(allowed_first) == 16
    # After <|R_4|>: mandatory box_open
    assert g.allowed([tok.write, tok.slots[4]]) == ([tok.box_open], [])
    # Leading zero rule: '0' must immediately close with comma
    assert g.allowed([tok.write, tok.slots[4], tok.box_open, tok.digits[0]]) == (
        [tok.comma],
        [],
    )
    # 100 can take '0' (for 1000) or separator
    assert g.allowed(
        [
            tok.write,
            tok.slots[4],
            tok.box_open,
            tok.digits[1],
            tok.digits[0],
            tok.digits[0],
        ]
    ) == ([tok.digits[0], tok.comma], [])
    # 250 cannot take a 4th digit
    assert g.allowed(
        [
            tok.write,
            tok.slots[4],
            tok.box_open,
            tok.digits[2],
            tok.digits[5],
            tok.digits[0],
        ]
    ) == ([tok.comma], [])

    # Full tight box write + current
    gen_write = [
        tok.write,
        tok.slots[4],
        tok.box_open,
        tok.digits[5],
        tok.digits[3],
        tok.digits[4],
        tok.comma,
        tok.digits[2],
        tok.digits[3],
        tok.digits[1],
        tok.middle,
        tok.digits[6],
        tok.digits[0],
        tok.digits[5],
        tok.comma,
        tok.digits[2],
        tok.digits[9],
        tok.digits[4],
        tok.box_close,
        tok.end,
        tok.view_current,
    ]
    sel = parse_selection(
        tok, gen_write, margin=3.5, unified_vqa=True, stm_frames_when_recent=2, view_margin=-8.0
    )
    assert sel.write is True
    assert sel.slots == (4,)
    assert sel.boxes == {4: (534, 231, 605, 294)}
    assert sel.view_mode == "current"
    assert sel.stm_frames == 0

    # Degenerate box falls back to FULL_FRAME_BOX + recent
    gen_degen = [
        tok.write,
        tok.slots[0],
        tok.box_open,
        tok.digits[5],
        tok.comma,
        tok.digits[5],
        tok.middle,
        tok.digits[2],
        tok.comma,
        tok.digits[2],
        tok.box_close,
        tok.end,
        tok.view_recent,
    ]
    sel_d = parse_selection(tok, gen_degen, margin=1.0, unified_vqa=True, stm_frames_when_recent=2)
    assert sel_d.boxes == {0: FULL_FRAME_BOX}
    assert sel_d.view_mode == "recent"
    assert sel_d.stm_frames == 2

    # Skip + recent
    sel_s = parse_selection(tok, [tok.skip, tok.view_recent], margin=-2.0, unified_vqa=True)
    assert sel_s.write is False
    assert sel_s.view_mode == "recent"
    assert sel_s.stm_frames == 2


def test_t0_bootstrap_does_not_pollute_memory_and_sets_stm():
    cfg = KeyframeMemoryConfig()
    bank = KeyframeBank(cfg)
    img0 = np.full((16, 24, 3), 42, dtype=np.uint8)
    state = MemoryState(ring=[Frame(0, img0)], ring_start=0)

    assert bank.selection_due(state, is_first_step=True) is True
    win = bank.window(state)
    assert win.writable == ()

    sel_recent = Selection(
        write=True,
        slots=(0,),
        boxes={0: FULL_FRAME_BOX},
        margin=5.0,
        view_mode="recent",
        stm_frames=2,
        view_margin=10.0,
    )
    written = bank.commit(state, win, sel_recent)
    assert written == []
    assert state.memory == []
    assert state.boxes == {}
    assert state.stm_frames == 2
    assert state.consecutive_skips == 0
    assert state.last_select_frame == 0

    # Next step at t=16: selection not due yet, short-term taps = 2 frames clamped to 0
    state.ring = [Frame(i, img0) for i in range(17)]
    assert bank.selection_due(state, is_first_step=False) is False
    stm = bank.short_term(state, state.stm_frames, cfg.unified_stm_stride)
    assert [f.index for f in stm] == [8, 12]


def test_full_frame_fast_path_and_tight_crop():
    img = np.arange(120 * 160 * 3, dtype=np.uint8).reshape(120, 160, 3)
    same = crop_to_box(img, FULL_FRAME_BOX)
    assert same is img  # zero-copy fast path

    cropped = crop_to_box(img, (200, 200, 500, 600))
    assert cropped.shape == img.shape
    assert cropped.dtype == np.uint8
    assert not np.array_equal(cropped, img)


def test_client_state_sparse_ring_and_dynamic_ring_plan():
    mc = _load_client_module()
    cfg = KeyframeMemoryConfig()

    client = mc.KFMemClientState("xpl-test-e0")
    client.reset(initial_state(None))
    img = np.zeros((16, 24, 3), dtype=np.uint8)
    client.record_frame(0, img)

    # t=0: full ring [0], no ring_sparse
    st0 = client.request_state(0)
    assert "ring_sparse" not in st0
    assert [f["sim_frame"] for f in st0["ring"]] == [0]
    assert st0["stm_frames"] == 0
    assert client.history(0) == []

    # Server responds with stm_frames=2 and dynamic ring_plan
    req0 = parse_request(
        {"sim_frame": 0, "kfmem_client_state_v1": st0, "kfmem_history": []},
        max_advance=16,
        config=cfg,
    )
    req0.state.stm_frames = 2
    resp0 = response_state(req0, rng_state=None, ring_plan=cfg.ring_plan(2))
    client.accept_result(resp0)
    assert client.stm_frames == 2
    assert client.ring_plan["short_term"] == [2, 4]

    # Record steps 1..16 -> sparse request sends ONLY [8, 12, 16] and empty history
    for t in range(1, 17):
        client.record_frame(t, img)
    st16 = client.request_state(16)
    assert st16["ring_sparse"] is True
    assert st16["stm_frames"] == 2
    assert [f["sim_frame"] for f in st16["ring"]] == [8, 12, 16]
    assert client.history(16) == []

    # Server parses sparse request cleanly
    req16 = parse_request(
        {"sim_frame": 16, "kfmem_client_state_v1": st16, "kfmem_history": []},
        max_advance=16,
        config=cfg,
    )
    assert req16.state.stm_frames == 2
    assert req16.state.now == 16

    # Advance to t=48: selection due -> sends 16 candidates + 2 taps + 48
    client.accept_result(
        response_state(req16, rng_state=None, ring_plan=cfg.ring_plan(2))
    )
    for t in range(17, 49):
        client.record_frame(t, img)
    st48 = client.request_state(48)
    assert st48["ring_sparse"] is True
    ring_ids = [f["sim_frame"] for f in st48["ring"]]
    assert 48 in ring_ids and 40 in ring_ids and 44 in ring_ids
    assert len(ring_ids) <= 19  # 16 candidates + 2 taps + now (with overlaps)


def test_prompts_unified_question_and_recent_view_injection():
    p = selection_prompt("pick the red block", num_memory=1, num_candidates=2, unified_vqa=True)
    assert SELECTION_QUESTION_UNIFIED in p
    assert "[M_0]:" in p and "<|R_0|>:" in p and "<|R_1|>:" in p

    act = inject_memory(
        "<|im_start|>user\nObservation: face_view: <img/>",
        num_memory=1,
        num_short_term=2,
        frame=None,
        label="progress memory",
    )
    assert "progress memory: [M_0]:" in act
    assert "Recent view:" in act
    assert " now:" in act


def test_policy_server_handles_call_infer_batch_and_multi_eval():
    class DummyModel:
        supports_batch_infer = True

        def reset(self):
            return initial_state(None)

        def infer(self, obs):
            return {"actions": [{"step": obs["sim_frame"]}], "kfmem_state": {"ok": True}}

        def infer_batch(self, obs_list):
            return [
                {"actions": [{"step": o["sim_frame"]}], "kfmem_state": {"idx": i}}
                for i, o in enumerate(obs_list)
            ]

    server = PolicyServer(DummyModel())

    async def _run():
        f_reset = WsFrame(
            message_type=MessageType.RESET,
            request_id="r1",
            evaluation_id="eval-gpu1",
            payload={},
        )
        r_reset = await server.process_frame(f_reset)
        assert r_reset.message_type == MessageType.RESET_RESULT
        assert r_reset.payload["result"]["stm_frames"] == 0

        f_batch = WsFrame(
            message_type=MessageType.CALL,
            request_id="r2",
            evaluation_id="eval-gpu2",
            payload={
                "func_name": "infer_batch",
                "obs": [{"sim_frame": 0}, {"sim_frame": 16}],
            },
        )
        r_batch = await server.process_frame(f_batch)
        assert r_batch.message_type == MessageType.CALL_RESULT
        assert r_batch.payload["ok"] is True
        assert len(r_batch.payload["result"]) == 2
        assert r_batch.payload["result"][1]["actions"] == [{"step": 16}]

    asyncio.run(_run())


def test_left_padded_merge_and_joint_attention_mask():
    import torch
    from wall_x._vendor.harrix.infer.model_wrapper import WallxModelWrapper
    from wall_x.model.core.ops.attention_mask import update_joint_attention_mask_2d

    # Row 0: prefix 4 + action 3 = 7; Row 1: prefix 6 + action 3 = 9
    s0 = {
        "input_ids": torch.tensor([[10, 11, 12, 13, 99, 99, 99]], dtype=torch.long),
        "attention_mask": torch.ones((1, 7), dtype=torch.long),
        "moe_token_types": torch.tensor([[False, False, False, False, True, True, True]]),
        "dataset_names": ["ex_normal"],
        "image_size": [(448, 448)],
    }
    s1 = {
        "input_ids": torch.tensor([[20, 21, 22, 23, 24, 25, 99, 99, 99]], dtype=torch.long),
        "attention_mask": torch.ones((1, 9), dtype=torch.long),
        "moe_token_types": torch.tensor(
            [[False, False, False, False, False, False, True, True, True]]
        ),
        "dataset_names": ["ex_normal"],
        "image_size": [(448, 448)],
    }
    merged = WallxModelWrapper._merge_model_inputs([s0, s1], pad_token_id=7)
    assert merged["input_ids"].shape == (2, 9)
    assert merged["input_ids"][0, :2].tolist() == [7, 7]
    assert merged["attention_mask"][0].tolist() == [0, 0, 1, 1, 1, 1, 1, 1, 1]
    assert merged["attention_mask"][1].tolist() == [1, 1, 1, 1, 1, 1, 1, 1, 1]
    # Both rows align their action block at index 6..8
    assert merged["moe_token_types"][:, 6:].all()
    assert not merged["moe_token_types"][:, :6].any()

    mask = update_joint_attention_mask_2d(
        merged["attention_mask"],
        merged["moe_token_types"],
        positional_masks=None,
        causal_action_attention_mask=False,
    )
    assert mask.shape == (2, 9, 9)
    # Valid tokens in row 0 (idx 2..8) must NEVER attend to left-padding keys (idx 0..1)
    assert float(mask[0, 2:, :2].sum()) == 0.0
    # Padding query rows (idx 0..1) attend only to their own diagonal (prevents SDPA NaN)
    assert float(mask[0, 0, 0]) == 1.0 and float(mask[0, 0, 1:].sum()) == 0.0
    assert float(mask[0, 1, 1]) == 1.0 and float(mask[0, 1, 0]) == 0.0
    # Action tokens in row 0 (idx 6..8) attend to valid prefix (2..5) + all actions (6..8)
    assert bool((mask[0, 6:, 2:] == 1).all())
    # Row 1 (no padding) has full causal prefix + bidirectional action tail
    assert bool((mask[1, 6:, :] == 1).all())


def test_plan_selection_chunks_respects_batch_and_image_caps():
    from wall_x.serving.keyframe_memory.wrapper import _plan_selection_chunks

    # Fits in one chunk -> preserves original order
    assert _plan_selection_chunks([16, 20, 16], max_batch=10, max_images=240) == [
        [0, 1, 2]
    ]
    # Splits by max_batch
    chunks_b = _plan_selection_chunks([16] * 5, max_batch=2, max_images=240)
    assert [len(c) for c in chunks_b] == [2, 2, 1]
    assert sorted(i for c in chunks_b for i in c) == list(range(5))
    # Splits by max_images and groups similar image counts to minimize padding
    chunks_img = _plan_selection_chunks(
        [30, 16, 28, 16, 16], max_batch=10, max_images=60
    )
    assert chunks_img == [[1, 3, 4], [2, 0]]
    # Single huge request exceeding max_images still makes progress as size-1 chunk
    chunks_huge = _plan_selection_chunks([100, 16, 16], max_batch=10, max_images=40)
    assert chunks_huge == [[1, 2], [0]]


def test_batched_vqa_selection_mixed_parity_compaction_and_chunking():
    import contextlib
    from wall_x.serving.keyframe_memory.wrapper import KeyframeMemoryModelWrapper

    tok = _dummy_tokens()
    pad_id = 0
    vocab_size = 600
    digits = lambda s: [tok.digits[int(c)] for c in s]

    # Scripted ground-truth answers keyed by instruction string.
    scripts = {
        "task_skip": (
            [tok.skip, tok.view_current],
            -7.5,  # write - skip margin
            -12.0,  # recent - current view_margin
        ),
        "task_write_full_cur": (
            [tok.write, tok.slots[2], tok.box_open]
            + digits("0")
            + [tok.comma]
            + digits("0")
            + [tok.middle]
            + digits("1000")
            + [tok.comma]
            + digits("1000")
            + [tok.box_close, tok.end, tok.view_current],
            6.25,
            -9.5,
        ),
        "task_write_tight_cur": (
            [tok.write, tok.slots[4], tok.box_open]
            + digits("534")
            + [tok.comma]
            + digits("231")
            + [tok.middle]
            + digits("605")
            + [tok.comma]
            + digits("294")
            + [tok.box_close, tok.end, tok.view_current],
            8.5,
            -15.0,
        ),
        "task_write_full_recent": (
            [tok.write, tok.slots[0], tok.box_open]
            + digits("0")
            + [tok.comma]
            + digits("0")
            + [tok.middle]
            + digits("1000")
            + [tok.comma]
            + digits("1000")
            + [tok.box_close, tok.end, tok.view_recent],
            8.0,
            11.25,
        ),
        "task_t0_bootstrap": (
            [tok.write, tok.slots[0], tok.box_open]
            + digits("0")
            + [tok.comma]
            + digits("0")
            + [tok.middle]
            + digits("1000")
            + [tok.comma]
            + digits("1000")
            + [tok.box_close, tok.end, tok.view_recent],
            8.25,
            10.5,
        ),
    }

    # Map each instruction to a unique tag token id embedded in its prompt.
    tag_of_instr = {name: 10 + i for i, name in enumerate(scripts)}
    instr_of_tag = {tag: name for name, tag in tag_of_instr.items()}

    class _FakeCache:
        def __init__(self, row_tags, steps):
            self.row_tags = list(row_tags)
            self.steps = list(steps)
            self.reorder_calls = 0

        def reorder_cache(self, beam_idx):
            idxs = beam_idx.tolist()
            self.row_tags = [self.row_tags[i] for i in idxs]
            self.steps = [self.steps[i] for i in idxs]
            self.reorder_calls += 1

    class _FakeProcessor:
        def __init__(self):
            self.tokenizer = SimpleNamespace(pad_token_id=pad_id, padding_side="right")

        def __call__(self, text, images, return_tensors="pt", padding=False, padding_side="right"):
            seqs = []
            for prompt in text:
                # Encode instruction tag + deterministic length proportional to image count
                tag = next(t for name, t in tag_of_instr.items() if f"Task: {name}\n" in prompt)
                n_imgs = prompt.count("<|image_pad|>")
                seqs.append([tag] + [50] * (n_imgs * 2))
            if not padding:
                assert len(seqs) == 1
                ids = torch.tensor(seqs, dtype=torch.long)
                mask = torch.ones_like(ids)
            else:
                assert padding_side == "left" and self.tokenizer.padding_side == "left"
                max_len = max(len(s) for s in seqs)
                padded = []
                masks = []
                for s in seqs:
                    p = max_len - len(s)
                    padded.append([pad_id] * p + s)
                    masks.append([0] * p + [1] * len(s))
                ids = torch.tensor(padded, dtype=torch.long)
                mask = torch.tensor(masks, dtype=torch.long)
            return {
                "input_ids": ids,
                "attention_mask": mask,
                "pixel_values": torch.zeros((len(images), 4), dtype=torch.float32),
                "image_grid_thw": torch.ones((len(images), 3), dtype=torch.long),
            }

    class _FakeModel:
        def __init__(self):
            self.forward_batch_sizes = []
            self.cache_reorder_total = 0

        def _prepare_position_ids_for_generation(self, input_ids, model_kwargs):
            mask = model_kwargs["attention_mask"]
            pos = mask.long().cumsum(-1) - 1
            pos = pos.masked_fill(mask == 0, 0)
            return pos.unsqueeze(0).expand(4, -1, -1).clone()

        def _logits_for(self, tag, step):
            seq, w_margin, v_margin = scripts[instr_of_tag[tag]]
            vec = torch.full((vocab_size,), -100.0, dtype=torch.float32)
            target = seq[min(step, len(seq) - 1)]
            if step == 0:
                vec[tok.skip] = 0.0
                vec[tok.write] = w_margin
            elif target in (tok.view_current, tok.view_recent):
                vec[tok.view_current] = 0.0
                vec[tok.view_recent] = v_margin
            else:
                vec[target] = 50.0
            return vec

        def __call__(
            self,
            input_ids,
            attention_mask,
            position_ids,
            past_key_values=None,
            use_cache=True,
            cache_position=None,
            logits_to_keep=0,
            pixel_values=None,
            image_grid_thw=None,
        ):
            assert use_cache is True
            assert logits_to_keep == 1
            bs = int(input_ids.shape[0])
            self.forward_batch_sizes.append(bs)
            assert position_ids.shape == (4, bs, input_ids.shape[1])
            if past_key_values is None:
                assert pixel_values is not None and image_grid_thw is not None
                assert cache_position[0].item() == 0
                tags = []
                for r in range(bs):
                    valid = input_ids[r][attention_mask[r].bool()]
                    tags.append(int(valid[0].item()))
                    # Left-padding must start valid positions at 0
                    valid_pos = position_ids[0, r][attention_mask[r].bool()]
                    assert valid_pos[0].item() == 0
                    assert valid_pos[-1].item() == len(valid) - 1
                cache = _FakeCache(tags, [0] * bs)
            else:
                assert pixel_values is None
                assert input_ids.shape[1] == 1
                assert cache_position.shape == (1,) and cache_position[0].item() > 0
                cache = past_key_values
                self.cache_reorder_total = max(self.cache_reorder_total, cache.reorder_calls)
            logits = torch.stack(
                [self._logits_for(tag, step) for tag, step in zip(cache.row_tags, cache.steps)],
                dim=0,
            ).unsqueeze(1)
            cache.steps = [s + 1 for s in cache.steps]
            return SimpleNamespace(logits=logits, past_key_values=cache)

        def generate(self, **kwargs):
            # Minimal single-row reference path matching HuggingFace generate
            input_ids = kwargs["input_ids"]
            attention_mask = kwargs["attention_mask"]
            prompt_len = input_ids.shape[1]
            grammar = kwargs["logits_processor"][0]
            stop_ids = set(kwargs["eos_token_id"])
            tag = int(input_ids[0, 0].item())
            seq = input_ids.clone()
            logits_list = []
            for step in range(kwargs["max_new_tokens"]):
                raw = self._logits_for(tag, step).unsqueeze(0)
                logits_list.append(raw)
                masked = grammar(seq, raw)
                nxt = int(masked.argmax(dim=-1).item())
                seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
                if nxt in stop_ids:
                    break
            return SimpleNamespace(sequences=seq, logits=tuple(logits_list))

    def _make_wrapper(*, max_batch=10, max_images=240):
        w = object.__new__(KeyframeMemoryModelWrapper)
        w.config = SimpleNamespace(model_device="cpu", image_resize="training")
        w.memory_config = KeyframeMemoryConfig()
        w.bank = KeyframeBank(w.memory_config)
        w.selection_tokens = tok
        w.processor = _FakeProcessor()
        w.model = _FakeModel()
        w._inference_autocast = lambda: contextlib.nullcontext()
        w._resize_calls = 0

        def _fake_head(img):
            w._resize_calls += 1
            return img

        w._head_image = _fake_head
        w._vqa_max_batch = max_batch
        w._vqa_max_images = max_images
        return w

    img = np.full((16, 24, 3), 7, dtype=np.uint8)

    def _build_mixed_requests():
        # 0: skip + current, n_mem=0, t=96
        s0 = MemoryState(
            ring=[Frame(i, img) for i in range(36, 97)],
            memory=[],
            last_select_frame=48,
        )
        # 1: write + full_box + current, n_mem=2 (older than window [48..96]), t=96
        s1 = MemoryState(
            ring=[Frame(i, img) for i in range(36, 97)],
            memory=[Frame(10, img), Frame(30, img)],
            boxes={10: FULL_FRAME_BOX, 30: FULL_FRAME_BOX},
            last_select_frame=48,
        )
        # 2: write + tight_box + current, n_mem=5 (all < 48), t=144
        s2 = MemoryState(
            ring=[Frame(i, img) for i in range(84, 145)],
            memory=[Frame(10, img), Frame(20, img), Frame(30, img), Frame(40, img), Frame(50, img)],
            boxes={10: (100, 100, 200, 200), 20: FULL_FRAME_BOX, 30: FULL_FRAME_BOX, 40: FULL_FRAME_BOX, 50: FULL_FRAME_BOX},
            last_select_frame=96,
        )
        # 3: write + full_box + recent, n_mem=1, t=96
        s3 = MemoryState(
            ring=[Frame(i, img) for i in range(36, 97)],
            memory=[Frame(1, img)],
            boxes={1: FULL_FRAME_BOX},
            last_select_frame=48,
        )
        # 4: t=0 read-only bootstrap -> recent (stm_frames=2), must NOT write memory
        s4 = MemoryState(ring=[Frame(0, img)], memory=[], last_select_frame=0, ring_start=0)
        # 5: NOT due (t=64, last_select_frame=48, is_first_step=False)
        s5 = MemoryState(
            ring=[Frame(i, img) for i in range(4, 65)],
            memory=[Frame(10, img)],
            boxes={10: FULL_FRAME_BOX},
            last_select_frame=48,
            stm_frames=2,
        )
        return [
            ("task_skip", s0, False),
            ("task_write_full_cur", s1, False),
            ("task_write_tight_cur", s2, False),
            ("task_write_full_recent", s3, False),
            ("task_t0_bootstrap", s4, True),
            ("task_skip", s5, False),
        ]

    # Reference serial execution
    w_serial = _make_wrapper()
    reqs_serial = _build_mixed_requests()
    out_serial = [
        w_serial.prepare_memory(instr, st, is_first_step=first)
        for instr, st, first in reqs_serial
    ]

    # Single-chunk batched execution (all 5 due requests in 1 batch)
    w_batch = _make_wrapper(max_batch=10, max_images=240)
    reqs_batch = _build_mixed_requests()
    out_batch = w_batch.prepare_memory_batch(reqs_batch)

    # Active-row compaction must have shrunk batch size from 5 -> 4 after skip finished at step 1!
    assert w_batch.model.forward_batch_sizes[0] == 5
    assert 4 in w_batch.model.forward_batch_sizes
    assert w_batch.model.cache_reorder_total >= 1
    # Tokenizer padding_side restored to original "right"
    assert w_batch.processor.tokenizer.padding_side == "right"
    # Image deduplication: the same `img` object was resized only ONCE for the whole batch!
    assert w_batch._resize_calls == 1

    # Micro-batch chunked execution (max_images=40 splits 5 due items across multiple chunks)
    w_chunked = _make_wrapper(max_batch=10, max_images=40)
    reqs_chunked = _build_mixed_requests()
    out_chunked = w_chunked.prepare_memory_batch(reqs_chunked)

    # Exact parity across serial, single-chunk batched, and multi-chunk batched!
    for label, out_test, reqs_test in (
        ("batched", out_batch, reqs_batch),
        ("chunked", out_chunked, reqs_chunked),
    ):
        assert len(out_test) == len(out_serial), label
        for i, ((mem_s, rep_s), (mem_b, rep_b)) in enumerate(zip(out_serial, out_test)):
            assert [f.index for f in mem_b.frames] == [f.index for f in mem_s.frames], (label, i)
            assert [f.index for f in mem_b.short_term] == [f.index for f in mem_s.short_term], (label, i)
            assert mem_b.boxes == mem_s.boxes, (label, i)
            if rep_s is None:
                assert rep_b is None, (label, i)
            else:
                assert rep_b is not None, (label, i)
                assert rep_b.selection == rep_s.selection, (label, i)
                assert rep_b.written == rep_s.written, (label, i)
            st_s = reqs_serial[i][1]
            st_b = reqs_test[i][1]
            assert [f.index for f in st_b.memory] == [f.index for f in st_s.memory], (label, i)
            assert st_b.boxes == st_s.boxes, (label, i)
            assert st_b.stm_frames == st_s.stm_frames, (label, i)
            assert st_b.last_select_frame == st_s.last_select_frame, (label, i)
            assert st_b.consecutive_skips == st_s.consecutive_skips, (label, i)

    # Verify specific semantics on t=0 bootstrap (index 4) and tight box (index 2)
    assert reqs_batch[4][1].memory == []
    assert reqs_batch[4][1].boxes == {}
    assert reqs_batch[4][1].stm_frames == 2
    assert reqs_batch[4][1].last_select_frame == 0
    assert reqs_batch[4][1].consecutive_skips == 0
    assert out_batch[2][1].selection.boxes == {4: (534, 231, 605, 294)}
    assert out_batch[3][1].selection.view_mode == "recent"
    assert out_batch[3][1].selection.stm_frames == 2
    assert out_batch[5][1] is None


def test_prepare_memory_batch_single_due_uses_single_select():
    from wall_x.serving.keyframe_memory.wrapper import KeyframeMemoryModelWrapper

    w = object.__new__(KeyframeMemoryModelWrapper)
    w.memory_config = KeyframeMemoryConfig()
    w.bank = KeyframeBank(w.memory_config)
    calls = {"select": 0, "select_batch": 0}

    def _select(instr, win, st):
        calls["select"] += 1
        return Selection(write=False, view_mode="current", stm_frames=0)

    def _select_batch(items):
        calls["select_batch"] += 1
        raise AssertionError("select_batch must not run when only 1 request is due")

    w.select = _select
    w.select_batch = _select_batch

    img = np.zeros((8, 8, 3), dtype=np.uint8)
    s_due = MemoryState(ring=[Frame(0, img)], ring_start=0)
    s_not_due = MemoryState(ring=[Frame(i, img) for i in range(17)], last_select_frame=0)
    out = w.prepare_memory_batch([("a", s_due, True), ("b", s_not_due, False)])
    assert calls == {"select": 1, "select_batch": 0}
    assert out[0][1] is not None and out[1][1] is None


def test_unified_vqa_v2_state_history_and_ragged_proprio_batching():
    from wall_x._vendor.harrix.infer.model_wrapper import WallxModelWrapper
    from wall_x._vendor.harrix.utils.dataset_v2 import inject_dataset_v2_state_strings
    from wall_x.model.core.action.processor import ActionProcessor

    tokens = SelectionTokens(
        write=100,
        skip=101,
        end=102,
        slots=tuple(range(200, 208)),
        box_open=300,
        comma=301,
        middle=302,
        box_close=303,
        digits=tuple(range(400, 410)),
        view_current=500,
        view_recent=501,
        state_single=600,
        state_history=601,
    )
    grammar = SelectionGrammar(
        tokens,
        prompt_length=0,
        max_writes=4,
        boxes=True,
        unified_vqa=True,
        state_history=True,
    )
    seq = [101, 500, 601]
    assert grammar.allowed([101, 500])[0] == [600, 601]
    sel = parse_selection(
        tokens,
        seq,
        margin=-1.0,
        unified_vqa=True,
        stm_frames_when_recent=2,
        state_history=True,
        obs_horizon_when_history=16,
    )
    assert sel.view_mode == "current" and sel.stm_frames == 0
    assert sel.state_history_mode == "history" and sel.obs_horizon == 16

    # Multi-step state string join (`; `) for L=16 vs L=1
    pos16 = torch.linspace(-0.5, 0.5, 16 * 20).reshape(1, 16, 20)
    mask16 = torch.ones(1, 16, 20)
    txt = inject_dataset_v2_state_strings(
        ["Observation: <|propri|>"],
        pos16,
        mask16,
        ["ex_normal"],
        keep_dims_by_dataset={"ex_normal": list(range(20))},
        state_bins=255,
    )
    assert txt[0].count("; ") == 15

    # Mixed-horizon ragged proprioception merge (L=16 + L=1 -> [1, 17, 20])
    m1 = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5]]),
        "attention_mask": torch.ones(1, 5, dtype=torch.long),
        "moe_token_types": torch.tensor([[False, False, False, True, True]]),
        "proprioception": torch.randn(1, 16, 20),
        "agent_pos_mask": torch.ones(1, 16, 20),
        "dof_mask": torch.ones(1, 32, 26),
        "dataset_names": ["ex_normal"],
        "image_size": [(448, 448)],
    }
    m2 = {
        "input_ids": torch.tensor([[20, 21, 22]]),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
        "moe_token_types": torch.tensor([[False, True, True]]),
        "proprioception": torch.randn(1, 1, 20),
        "agent_pos_mask": torch.ones(1, 1, 20),
        "dof_mask": torch.ones(1, 32, 26),
        "dataset_names": ["ex_normal"],
        "image_size": [(448, 448)],
    }
    merged = WallxModelWrapper._merge_model_inputs([m1, m2], pad_token_id=0)
    assert tuple(merged["input_ids"].shape) == (2, 5)
    assert tuple(merged["proprioception"].shape) == (1, 17, 20)

    ap = ActionProcessor(
        SimpleNamespace(
            dof_config={"a": 26},
            agent_pos_config={"s": 20},
            action_hidden_size=64,
            state_hidden_size=64,
            hidden_size=128,
            dim_inputs=(128, 64),
            use_state_string_representation=False,
            proj_with_mask=True,
            use_flow_action_expert=False,
        )
    )
    emb = ap.proprioception_proj(merged["proprioception"], dof_mask=merged["agent_pos_mask"])
    assert tuple(emb.shape) == (1, 17, 128)


def test_from_checkpoint_legacy_defaults_and_large_window():
    # Legacy non-unified checkpoint without memory_box_crop / now_frame_stamp keeps old defaults
    legacy = KeyframeMemoryConfig.from_checkpoint({}, vla_config={"unified_vqa": False})
    assert legacy.unified_vqa is False
    assert legacy.box_crop is False
    assert legacy.frame_stamp is True

    # Unified checkpoint with window > 60 expands ring_span automatically
    wide = KeyframeMemoryConfig.from_checkpoint(
        {}, vla_config={"unified_vqa": True, "unified_vqa_window": 96, "unified_vqa_n_buffer": 16}
    )
    assert wide.window == 96 and wide.ring_span == 96
