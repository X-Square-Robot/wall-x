"""Two-pass unified keyframe-memory inference on top of :class:`WallxModelWrapper`.

Per request, with the episode's :class:`MemoryState` supplied by the caller
(zero ``task_id`` branching):

1. **Selection** (at ``t=0`` read-only bootstrap, and every ``select_stride``
   frames thereafter): the model sees the task instruction, memory older than
   the candidate window, and ``num_candidates`` frames of the recent window,
   and constrained-decodes::

       <|kf_skip|> <VIEW>
       <|kf_write|><|R_i|> (x1,y1),(x2,y2)...<|kf_end|> <VIEW>

   where ``<VIEW>`` is ``current`` (``stm_frames=0``) or ``recent``
   (``stm_frames=unified_stm_frames``). Newly observed candidates in the
   writable tail enter memory with their decoded bounding box (full-frame
   ``(0, 0, 1000, 1000)`` uses the uncropped fast path; tight boxes crop with
   20% expansion).
2. **Action**: the flow-action pass (single or batched across episodes), with
   memory images and optional short-term ``Recent view:`` images prepended to
   the current camera images and referenced from the prompt in lockstep.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from qwen_vl_utils.vision_process import smart_resize as qwen_smart_resize
from transformers import LogitsProcessorList

from wall_x._vendor.harrix.infer.model_wrapper import WallxModelWrapper, move_to_cuda
from wall_x.serving.keyframe_memory.boxes import crop_to_box
from wall_x.serving.keyframe_memory.config import KeyframeMemoryConfig
from wall_x.serving.keyframe_memory.grammar import (
    SelectionGrammar,
    SelectionTokens,
    parse_selection,
)
from wall_x.serving.keyframe_memory.prompts import inject_memory, selection_prompt
from wall_x.serving.keyframe_memory.state import (
    FULL_FRAME_BOX,
    Box,
    Frame,
    KeyframeBank,
    MemoryState,
    Selection,
    SelectionWindow,
)

logger = logging.getLogger(__name__)

# Observation key carrying the memory of one action pass.
MEMORY_KEY = "keyframe_memory"

# Safe defaults for batched VQA selection on 32 GiB GPUs (RTX 5090).
# Override via WALLX_VQA_MAX_BATCH / WALLX_VQA_MAX_IMAGES if needed.
DEFAULT_VQA_MAX_BATCH = 10
DEFAULT_VQA_MAX_IMAGES = 240

_RESIZE_POOL: Optional[ThreadPoolExecutor] = None


def _get_resize_pool() -> ThreadPoolExecutor:
    global _RESIZE_POOL
    if _RESIZE_POOL is None:
        workers = min(16, max(2, os.cpu_count() or 4))
        _RESIZE_POOL = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="wallx_vqa_resize"
        )
    return _RESIZE_POOL


def _env_positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r; using default %d", name, raw, default)
        return default
    return max(1, value)


def _plan_selection_chunks(
    image_counts: Sequence[int],
    *,
    max_batch: int,
    max_images: int,
) -> List[List[int]]:
    """Partition selection requests into VRAM-safe micro-batches.

    When the whole batch fits within ``max_batch`` and ``max_images``, returns
    a single chunk in original order. Otherwise sorts by image count ascending
    before greedy packing so left-padding waste stays minimal.
    """
    n = len(image_counts)
    if n == 0:
        return []
    max_batch = max(1, int(max_batch))
    max_images = max(1, int(max_images))
    if n <= max_batch and sum(image_counts) <= max_images:
        return [list(range(n))]

    order = sorted(range(n), key=lambda i: (int(image_counts[i]), i))
    chunks: List[List[int]] = []
    cur: List[int] = []
    cur_imgs = 0
    for idx in order:
        imgs = int(image_counts[idx])
        if cur and (len(cur) >= max_batch or cur_imgs + imgs > max_images):
            chunks.append(cur)
            cur = [idx]
            cur_imgs = imgs
        else:
            cur.append(idx)
            cur_imgs += imgs
    if cur:
        chunks.append(cur)
    return chunks


def _grammar_token_index(tokens: SelectionTokens) -> Tuple[List[int], Dict[int, int]]:
    """Sorted unique vocabulary IDs touched by the selection grammar."""
    ids = {tokens.write, tokens.skip, tokens.end, *tokens.slots, *tokens.digits}
    for extra in (
        tokens.box_open,
        tokens.comma,
        tokens.middle,
        tokens.box_close,
        tokens.view_current,
        tokens.view_recent,
        tokens.state_single,
        tokens.state_history,
    ):
        if extra is not None:
            ids.add(int(extra))
    ordered = sorted(int(tok) for tok in ids)
    return ordered, {tok: col for col, tok in enumerate(ordered)}


def _pick_next_token(
    grammar: SelectionGrammar,
    generated: Sequence[int],
    row_scores: Sequence[float],
    id_to_col: Dict[int, int],
) -> int:
    """Greedy constrained next token matching ``torch.argmax(grammar(...))``."""
    allowed, merged = grammar.allowed(generated)
    if len(allowed) == 1 and not merged:
        return int(allowed[0])

    candidates = sorted(set(int(t) for t in allowed))
    end_tok = int(grammar.tokens.end)
    if merged and end_tok not in candidates:
        candidates = sorted(candidates + [end_tok])

    best_tok = candidates[0]
    best_val = float("-inf")
    for tok in candidates:
        val = float(row_scores[id_to_col[tok]])
        if merged and tok == end_tok:
            for m_tok in merged:
                m_val = float(row_scores[id_to_col[int(m_tok)]])
                if m_val > val:
                    val = m_val
        if val > best_val:
            best_val = val
            best_tok = tok
    return best_tok


def _compact_past_key_values(past_key_values: Any, keep_idx: torch.LongTensor) -> None:
    """Slice hybrid KV+GDN cache in place to keep only ``keep_idx`` rows."""
    if past_key_values is None:
        return
    if hasattr(past_key_values, "reorder_cache"):
        past_key_values.reorder_cache(keep_idx)
        return
    if hasattr(past_key_values, "batch_select_indices"):
        past_key_values.batch_select_indices(keep_idx)
        return
    raise TypeError(
        f"past_key_values of type {type(past_key_values).__name__} does not support "
        "active-row compaction"
    )


@dataclass(frozen=True)
class ActionMemory:
    frames: Tuple[Frame, ...] = ()
    short_term: Tuple[Frame, ...] = ()
    boxes: Dict[int, Box] = field(default_factory=dict)
    frame_stamp: Optional[int] = None


@dataclass(frozen=True)
class SelectionReport:
    now: int
    candidates: Tuple[int, ...]
    writable: Tuple[int, ...]
    selection: Selection
    written: Tuple[int, ...]


class KeyframeMemoryModelWrapper(WallxModelWrapper):
    def __init__(self, config, memory_config: KeyframeMemoryConfig):
        super().__init__(config)
        self.memory_config = memory_config
        self.bank = KeyframeBank(memory_config)
        self.selection_tokens = SelectionTokens.from_tokenizer(
            self.processor.tokenizer,
            memory_config.num_candidates,
            boxes=(memory_config.box_crop or memory_config.unified_vqa),
            unified_vqa=memory_config.unified_vqa,
            state_history=memory_config.unified_vqa_state_history,
        )
        self._selection_token_ids, self._selection_token_col = _grammar_token_index(
            self.selection_tokens
        )
        self._vqa_max_batch = _env_positive_int(
            "WALLX_VQA_MAX_BATCH", DEFAULT_VQA_MAX_BATCH
        )
        self._vqa_max_images = _env_positive_int(
            "WALLX_VQA_MAX_IMAGES", DEFAULT_VQA_MAX_IMAGES
        )
        logger.info(
            "keyframe memory: %s (vqa_max_batch=%d, vqa_max_images=%d)",
            memory_config,
            self._vqa_max_batch,
            self._vqa_max_images,
        )

    def _vqa_batch_limits(self) -> Tuple[int, int]:
        max_batch = getattr(self, "_vqa_max_batch", None)
        max_images = getattr(self, "_vqa_max_images", None)
        if max_batch is None:
            max_batch = _env_positive_int("WALLX_VQA_MAX_BATCH", DEFAULT_VQA_MAX_BATCH)
        if max_images is None:
            max_images = _env_positive_int(
                "WALLX_VQA_MAX_IMAGES", DEFAULT_VQA_MAX_IMAGES
            )
        return int(max_batch), int(max_images)

    # ------------------------------------------------------------------
    # Request entry points (zero task_id)
    # ------------------------------------------------------------------
    def infer_with_memory(
        self,
        observation: Dict[str, Any],
        instruction: str,
        state: MemoryState,
        *,
        is_first_step: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[SelectionReport]]:
        """Run one request; ``state`` is updated in place by the selection pass."""
        memory, report = self.prepare_memory(
            instruction, state, is_first_step=is_first_step
        )
        output = self.infer_flow_action({**observation, MEMORY_KEY: memory}, instruction)
        return output, report

    def infer_with_memory_batch(
        self,
        requests: List[Tuple[Dict[str, Any], str, MemoryState, bool]],
        init_noises: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Optional[SelectionReport]]]:
        """Run several independent requests, one
        ``(observation, instruction, state, is_first_step)`` each.

        Due VQA selection passes run batched through :meth:`prepare_memory_batch`
        (falling back to the bit-identical single-request path when only 1
        request is due); the flow-action + residual refiner pass runs batched
        through :meth:`infer_flow_action_batch`.
        """
        prepared = self.prepare_memory_batch(
            [
                (instruction, state, is_first_step)
                for _, instruction, state, is_first_step in requests
            ]
        )
        observations = [
            {**observation, MEMORY_KEY: memory}
            for (observation, _, _, _), (memory, _) in zip(requests, prepared)
        ]
        instructions = [instruction for _, instruction, _, _ in requests]
        outputs = self.infer_flow_action_batch(
            observations, instructions, init_noises=init_noises
        )
        return outputs, [report for _, report in prepared]

    def _assemble_action_memory(self, state: MemoryState) -> ActionMemory:
        cfg = self.memory_config
        return ActionMemory(
            frames=tuple(self.bank.action_memory(state)),
            short_term=tuple(
                self.bank.short_term(state, state.stm_frames, cfg.unified_stm_stride)
            ),
            boxes=dict(state.boxes) if (cfg.box_crop or cfg.unified_vqa) else {},
            frame_stamp=state.now if cfg.frame_stamp else None,
        )

    def prepare_memory(
        self,
        instruction: str,
        state: MemoryState,
        *,
        is_first_step: bool = False,
    ) -> Tuple[ActionMemory, Optional[SelectionReport]]:
        """Run selection when due (including ``t=0`` bootstrap), then assemble action memory."""
        report = None
        if self.bank.selection_due(state, is_first_step=is_first_step):
            window = self.bank.window(state)
            selection = self.select(instruction, window, state)
            written = self.bank.commit(state, window, selection)
            report = SelectionReport(
                now=window.now,
                candidates=tuple(f.index for f in window.candidates),
                writable=window.writable,
                selection=selection,
                written=tuple(written),
            )
        return self._assemble_action_memory(state), report

    def prepare_memory_batch(
        self,
        items: Sequence[Tuple[str, MemoryState, bool]],
    ) -> List[Tuple[ActionMemory, Optional[SelectionReport]]]:
        """Run VQA selection for all due requests in one batched pass, then assemble memory."""
        if not items:
            return []

        due_indices: List[int] = []
        due_windows: Dict[int, SelectionWindow] = {}
        for idx, (_, state, is_first_step) in enumerate(items):
            if self.bank.selection_due(state, is_first_step=is_first_step):
                due_indices.append(idx)
                due_windows[idx] = self.bank.window(state)

        selections: Dict[int, Selection] = {}
        if len(due_indices) == 1:
            idx = due_indices[0]
            instruction, state, _ = items[idx]
            selections[idx] = self.select(instruction, due_windows[idx], state)
        elif len(due_indices) >= 2:
            batch_inputs = [
                (items[idx][0], due_windows[idx], items[idx][1]) for idx in due_indices
            ]
            batch_selections = self.select_batch(batch_inputs)
            for idx, sel in zip(due_indices, batch_selections):
                selections[idx] = sel

        results: List[Tuple[ActionMemory, Optional[SelectionReport]]] = []
        for idx, (_, state, _) in enumerate(items):
            report: Optional[SelectionReport] = None
            if idx in selections:
                window = due_windows[idx]
                selection = selections[idx]
                written = self.bank.commit(state, window, selection)
                report = SelectionReport(
                    now=window.now,
                    candidates=tuple(f.index for f in window.candidates),
                    writable=window.writable,
                    selection=selection,
                    written=tuple(written),
                )
            results.append((self._assemble_action_memory(state), report))
        return results

    def infer_modes_readonly(
        self, instruction: str, state: MemoryState
    ) -> Tuple[int, int]:
        """Read-only VQA query to recover ``(stm_frames, obs_horizon)`` without mutating ``state``."""
        cfg = self.memory_config
        if not cfg.unified_vqa or not state.ring:
            return int(state.stm_frames), int(state.obs_horizon)
        window = self.bank.window(state)
        selection = self.select(instruction, window, state)
        obs_h = (
            int(selection.obs_horizon)
            if cfg.unified_vqa_state_history
            else int(state.obs_horizon)
        )
        return int(selection.stm_frames), obs_h

    def infer_view_mode_readonly(self, instruction: str, state: MemoryState) -> int:
        """Read-only VQA query to recover ``stm_frames`` without mutating ``state``."""
        stm_frames, _ = self.infer_modes_readonly(instruction, state)
        return stm_frames

    # ------------------------------------------------------------------
    # Selection pass (Hybrid KV+GDN cached generate with unified grammar)
    # ------------------------------------------------------------------
    def _build_selection_inputs(
        self,
        prompts: Sequence[str],
        images: Sequence[np.ndarray],
        *,
        left_pad: bool,
    ) -> Dict[str, Any]:
        if not left_pad:
            return dict(
                self.processor(
                    text=list(prompts),
                    images=list(images),
                    return_tensors="pt",
                    padding=False,
                )
            )
        tokenizer = getattr(self.processor, "tokenizer", None)
        prev_side = getattr(tokenizer, "padding_side", None)
        try:
            if tokenizer is not None:
                tokenizer.padding_side = "left"
            try:
                out = self.processor(
                    text=list(prompts),
                    images=list(images),
                    return_tensors="pt",
                    padding=True,
                    padding_side="left",
                )
            except TypeError:
                out = self.processor(
                    text=list(prompts),
                    images=list(images),
                    return_tensors="pt",
                    padding=True,
                )
        finally:
            if tokenizer is not None and prev_side is not None:
                tokenizer.padding_side = prev_side
        return dict(out)

    @torch.no_grad()
    def select(
        self,
        instruction: str,
        window: SelectionWindow,
        state: MemoryState,
    ) -> Selection:
        cfg = self.memory_config
        tokens = self.selection_tokens
        use_boxes = cfg.box_crop or cfg.unified_vqa
        use_state_hist = bool(cfg.unified_vqa and cfg.unified_vqa_state_history)
        prompt = selection_prompt(
            instruction,
            len(window.memory),
            len(window.candidates),
            unified_vqa=cfg.unified_vqa,
            state_history=use_state_hist,
        )
        head_cache: Dict[int, np.ndarray] = {}
        images = [
            self._memory_image_numpy(
                f.image,
                state.boxes.get(f.index) if use_boxes else None,
                head_cache=head_cache,
            )
            for f in window.memory
        ] + [self._head_image_numpy(f.image, cache=head_cache) for f in window.candidates]
        inputs = self._build_selection_inputs([prompt], images, left_pad=False)
        inputs = move_to_cuda(inputs, self.config.model_device)
        prompt_length = inputs["input_ids"].shape[1]
        grammar = SelectionGrammar(
            tokens,
            prompt_length,
            cfg.max_writes,
            boxes=use_boxes,
            unified_vqa=cfg.unified_vqa,
            state_history=use_state_hist,
        )
        # Longest answer: write + per slot (slot + box_open + 4*(4 digits + sep))
        # + end + view token (+ optional state_history token).
        max_new_tokens = (4 if use_state_hist else 3) + cfg.max_writes * (2 + 4 * 5)
        with self._inference_autocast():
            out = self.model.generate(
                **inputs,
                logits_processor=LogitsProcessorList([grammar]),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                eos_token_id=tokens.stop_ids(
                    unified_vqa=cfg.unified_vqa, state_history=use_state_hist
                ),
                pad_token_id=self.processor.tokenizer.pad_token_id,
                output_logits=True,
                return_dict_in_generate=True,
            )
        generated = out.sequences[0, prompt_length:].tolist()
        first = out.logits[0][0].float()
        margin = float(first[tokens.write] - first[tokens.skip])
        view_margin = 0.0
        state_history_margin = 0.0
        if use_state_hist and out.logits:
            last_logits = out.logits[-1][0].float()
            assert tokens.state_history is not None and tokens.state_single is not None
            state_history_margin = float(
                last_logits[tokens.state_history] - last_logits[tokens.state_single]
            )
            if len(out.logits) >= 2:
                view_logits = out.logits[-2][0].float()
                assert tokens.view_recent is not None and tokens.view_current is not None
                view_margin = float(
                    view_logits[tokens.view_recent] - view_logits[tokens.view_current]
                )
        elif cfg.unified_vqa and out.logits:
            last_logits = out.logits[-1][0].float()
            assert tokens.view_recent is not None and tokens.view_current is not None
            view_margin = float(
                last_logits[tokens.view_recent] - last_logits[tokens.view_current]
            )
        return parse_selection(
            tokens,
            generated,
            margin,
            unified_vqa=cfg.unified_vqa,
            stm_frames_when_recent=cfg.unified_stm_frames,
            view_margin=view_margin,
            state_history=use_state_hist,
            obs_horizon_when_history=cfg.unified_obs_horizon,
            state_history_margin=state_history_margin,
        )

    @torch.no_grad()
    def select_batch(
        self,
        items: Sequence[Tuple[str, SelectionWindow, MemoryState]],
    ) -> List[Selection]:
        """Run batched VQA keyframe selection with VRAM-safe adaptive micro-batching."""
        if not items:
            return []
        if len(items) == 1:
            return [self.select(*items[0])]

        max_batch, max_images = self._vqa_batch_limits()
        image_counts = [
            len(window.memory) + len(window.candidates) for _, window, _ in items
        ]
        chunks = _plan_selection_chunks(
            image_counts, max_batch=max_batch, max_images=max_images
        )

        head_cache: Dict[int, np.ndarray] = {}
        results: List[Optional[Selection]] = [None] * len(items)
        t0 = time.perf_counter()
        for chunk in chunks:
            if len(chunk) == 1:
                idx = chunk[0]
                results[idx] = self.select(*items[idx])
            else:
                chunk_items = [items[idx] for idx in chunk]
                chunk_selections = self._select_chunk(
                    chunk_items, head_cache=head_cache
                )
                for idx, sel in zip(chunk, chunk_selections):
                    results[idx] = sel
        dt_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(
            "select_batch n=%d chunks=%d imgs=%d dt=%.1fms",
            len(items),
            len(chunks),
            sum(image_counts),
            dt_ms,
        )
        return [sel for sel in results if sel is not None]

    def _prepare_unique_selection_images(
        self,
        raw_specs: Sequence[Tuple[Any, Optional[Box]]],
        *,
        head_cache: Dict[int, np.ndarray],
    ) -> Tuple[List[np.ndarray], List[int]]:
        """Deduplicate, resize (in parallel for CPU PIL), and crop selection images.

        Returns ``(unique_images, slot_to_unique)`` where ``unique_images`` has
        one writable uint8 ``(H, W, 3)`` array per distinct ``(id(image), box)``
        and ``slot_to_unique[k]`` indexes into ``unique_images`` for slot ``k``.
        """
        # 1. Deduplicate unique (image_id, tight_box) pairs and unique base images
        unique_keys: Dict[Tuple[int, Optional[Box]], int] = {}
        unique_raw: List[Tuple[Any, Optional[Box]]] = []
        slot_to_unique: List[int] = []
        base_to_resize: Dict[int, Any] = {}

        for image, box in raw_specs:
            tight_box = (
                tuple(box)
                if (box is not None and tuple(box) != FULL_FRAME_BOX)
                else None
            )
            img_id = id(image)
            if img_id not in head_cache and img_id not in base_to_resize:
                base_to_resize[img_id] = image
            key = (img_id, tight_box)
            uid = unique_keys.get(key)
            if uid is None:
                uid = len(unique_raw)
                unique_keys[key] = uid
                unique_raw.append((image, tight_box))
            slot_to_unique.append(uid)

        # 2. Resize missing base images (parallel thread pool for PIL serving path)
        if base_to_resize:
            is_serving = (
                getattr(getattr(self, "config", None), "image_resize", "training")
                == "serving"
            )
            if is_serving and len(base_to_resize) >= 4:
                ids = list(base_to_resize.keys())
                imgs = [base_to_resize[i] for i in ids]
                resized_list = list(
                    _get_resize_pool().map(self._resize_head_serving_numpy, imgs)
                )
                for i, arr in zip(ids, resized_list):
                    head_cache[i] = arr
            else:
                for img_id, img in base_to_resize.items():
                    self._head_image_numpy(img, cache=head_cache)

        # 3. Apply tight box crops (parallel if >= 4 unique crops)
        crop_indices = [
            uid for uid, (_, tight_box) in enumerate(unique_raw) if tight_box is not None
        ]
        cropped_map: Dict[int, np.ndarray] = {}
        if len(crop_indices) >= 4:
            crop_args = [
                (head_cache[id(unique_raw[uid][0])], unique_raw[uid][1])
                for uid in crop_indices
            ]
            cropped_list = list(
                _get_resize_pool().map(
                    lambda pair: np.array(crop_to_box(pair[0], pair[1]), copy=True),
                    crop_args,
                )
            )
            for uid, arr in zip(crop_indices, cropped_list):
                cropped_map[uid] = arr
        else:
            for uid in crop_indices:
                img, tight_box = unique_raw[uid]
                cropped_map[uid] = np.array(
                    crop_to_box(head_cache[id(img)], tight_box), copy=True
                )

        unique_images: List[np.ndarray] = [
            cropped_map[uid] if tight_box is not None else head_cache[id(img)]
            for uid, (img, tight_box) in enumerate(unique_raw)
        ]
        return unique_images, slot_to_unique

    def _build_selection_inputs_fast_gpu(
        self,
        prompts: Sequence[str],
        unique_images: Sequence[np.ndarray],
        slot_to_unique: Sequence[int],
    ) -> Optional[Tuple[Dict[str, Any], torch.Tensor, torch.Tensor]]:
        """Vectorized GPU uint8->patchify + left-padded tokenize matching Qwen3VLProcessor.

        Returns ``(inputs_on_device, unique_pixel_values, unique_grid_thw)`` when
        all unique images share a valid pre-resized ``(H, W, 3)`` uint8 shape
        requiring no processor resize; otherwise returns ``None`` so the caller
        falls back cleanly to ``self._build_selection_inputs``.
        """
        if not unique_images or not slot_to_unique:
            return None
        ip = getattr(self.processor, "image_processor", None)
        tokenizer = getattr(self.processor, "tokenizer", None)
        if ip is None or tokenizer is None or not callable(tokenizer):
            return None
        patch_size = getattr(ip, "patch_size", None)
        temporal_patch_size = getattr(ip, "temporal_patch_size", None)
        merge_size = getattr(ip, "merge_size", None)
        rescale_factor = getattr(ip, "rescale_factor", None)
        image_mean = getattr(ip, "image_mean", None)
        image_std = getattr(ip, "image_std", None)
        size_cfg = getattr(ip, "size", None)
        if (
            patch_size is None
            or temporal_patch_size is None
            or merge_size is None
            or rescale_factor is None
            or image_mean is None
            or image_std is None
            or not isinstance(size_cfg, dict)
            or not getattr(ip, "do_rescale", True)
            or not getattr(ip, "do_normalize", True)
        ):
            return None

        first = unique_images[0]
        if (
            not isinstance(first, np.ndarray)
            or first.ndim != 3
            or first.shape[2] != 3
            or first.dtype != np.uint8
        ):
            return None
        h, w, c = first.shape
        if any(
            (not isinstance(arr, np.ndarray))
            or arr.shape != (h, w, c)
            or arr.dtype != np.uint8
            for arr in unique_images[1:]
        ):
            return None

        factor = int(patch_size) * int(merge_size)
        min_px = int(size_cfg.get("shortest_edge", getattr(ip, "min_pixels", 0)))
        max_px = int(size_cfg.get("longest_edge", getattr(ip, "max_pixels", 1 << 30)))
        if getattr(ip, "do_resize", True):
            rh, rw = qwen_smart_resize(
                h, w, factor=factor, min_pixels=min_px, max_pixels=max_px
            )
        else:
            rh, rw = h, w
        if rh % factor != 0 or rw % factor != 0:
            return None

        needs_resize = (rh, rw) != (h, w)
        tvf = None
        if needs_resize:
            # Match Qwen2VLImageProcessorFast's exact BICUBIC uint8 resize on GPU.
            if int(getattr(ip, "resample", 3)) != 3:
                return None
            try:
                from torchvision.transforms.v2 import functional as tvf  # type: ignore
            except Exception:
                return None

        placeholder = getattr(self.processor, "image_token", "<|image_pad|>")
        if sum(p.count(placeholder) for p in prompts) != len(slot_to_unique):
            return None

        grid_h = rh // int(patch_size)
        grid_w = rw // int(patch_size)
        tokens_per_img = (grid_h * grid_w) // (int(merge_size) ** 2)
        expanded_prompts = [
            p.replace(placeholder, placeholder * tokens_per_img) for p in prompts
        ]

        prev_side = getattr(tokenizer, "padding_side", None)
        try:
            tokenizer.padding_side = "left"
            try:
                tok_out = tokenizer(
                    expanded_prompts,
                    return_tensors="pt",
                    padding=True,
                    padding_side="left",
                )
            except TypeError:
                tok_out = tokenizer(
                    expanded_prompts,
                    return_tensors="pt",
                    padding=True,
                )
        finally:
            if prev_side is not None:
                tokenizer.padding_side = prev_side

        device = torch.device(self.config.model_device)
        stacked_u8 = torch.from_numpy(np.stack(unique_images, axis=0)).to(
            device=device, non_blocking=True
        )
        n_uniq = int(stacked_u8.shape[0])
        x_u8 = stacked_u8.permute(0, 3, 1, 2).contiguous()
        if needs_resize:
            assert tvf is not None
            x_u8 = tvf.resize(
                x_u8,
                [rh, rw],
                interpolation=tvf.InterpolationMode.BICUBIC,
                antialias=True,
            )
        x = x_u8.to(torch.float32) * float(rescale_factor)
        mean_t = torch.tensor(image_mean, dtype=torch.float32, device=device).view(
            1, 3, 1, 1
        )
        std_t = torch.tensor(image_std, dtype=torch.float32, device=device).view(
            1, 3, 1, 1
        )
        x = (x - mean_t) / std_t

        p = int(patch_size)
        tp = int(temporal_patch_size)
        m = int(merge_size)
        patches = x.unsqueeze(1).expand(n_uniq, tp, c, rh, rw)
        patches = patches.reshape(n_uniq, 1, tp, c, grid_h // m, m, p, grid_w // m, m, p)
        patches = patches.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
        unique_pixel_values = patches.reshape(
            n_uniq * grid_h * grid_w, c * tp * p * p
        ).contiguous()
        unique_grid_thw = torch.tensor(
            [[1, grid_h, grid_w]], dtype=torch.long, device=device
        ).expand(n_uniq, 3).contiguous()

        input_ids_t = tok_out["input_ids"].to(device=device, non_blocking=True)
        inputs_on_device: Dict[str, Any] = {
            "input_ids": input_ids_t,
            "attention_mask": tok_out["attention_mask"].to(
                device=device, non_blocking=True
            ),
        }
        img_tok_id = getattr(getattr(self.model, "config", None), "image_token_id", None)
        if img_tok_id is not None:
            inputs_on_device["mm_token_type_ids"] = (
                input_ids_t == int(img_tok_id)
            ).to(torch.int32)
        return inputs_on_device, unique_pixel_values, unique_grid_thw

    @torch.no_grad()
    def _select_chunk(
        self,
        items: Sequence[Tuple[str, SelectionWindow, MemoryState]],
        *,
        head_cache: Optional[Dict[int, np.ndarray]] = None,
    ) -> List[Selection]:
        """Run one left-padded batched prefill + compacting FSM decode chunk."""
        cfg = self.memory_config
        tokens = self.selection_tokens
        use_boxes = cfg.box_crop or cfg.unified_vqa
        use_state_hist = bool(cfg.unified_vqa and cfg.unified_vqa_state_history)
        batch_size = len(items)
        if head_cache is None:
            head_cache = {}

        prompts: List[str] = []
        raw_specs: List[Tuple[Any, Optional[Box]]] = []
        for instruction, window, state in items:
            prompts.append(
                selection_prompt(
                    instruction,
                    len(window.memory),
                    len(window.candidates),
                    unified_vqa=cfg.unified_vqa,
                    state_history=use_state_hist,
                )
            )
            for f in window.memory:
                raw_specs.append(
                    (f.image, state.boxes.get(f.index) if use_boxes else None)
                )
            for f in window.candidates:
                raw_specs.append((f.image, None))

        unique_images, slot_to_unique = self._prepare_unique_selection_images(
            raw_specs, head_cache=head_cache
        )
        fast_pack = self._build_selection_inputs_fast_gpu(
            prompts, unique_images, slot_to_unique
        )
        dedup_vit = False
        unique_pixel_values: Optional[torch.Tensor] = None
        unique_grid_thw: Optional[torch.Tensor] = None

        if fast_pack is not None:
            inputs, unique_pixel_values, unique_grid_thw = fast_pack
            device = inputs["input_ids"].device
            slot_idx_t = torch.tensor(slot_to_unique, dtype=torch.long, device=device)
            full_grid_thw = unique_grid_thw.index_select(0, slot_idx_t)
            can_dedup_vit = (
                len(unique_images) < len(slot_to_unique)
                and hasattr(self.model, "model")
                and hasattr(self.model.model, "get_image_features")
                and hasattr(self.model, "get_input_embeddings")
                and getattr(getattr(self.model, "config", None), "image_token_id", None)
                is not None
            )
            if can_dedup_vit:
                dedup_vit = True
                inputs["image_grid_thw"] = full_grid_thw
            else:
                if len(unique_images) == len(slot_to_unique):
                    inputs["pixel_values"] = unique_pixel_values
                    inputs["image_grid_thw"] = unique_grid_thw
                else:
                    patches_per_img = int(unique_grid_thw[0].prod().item())
                    inputs["pixel_values"] = (
                        unique_pixel_values.view(
                            len(unique_images), patches_per_img, -1
                        )
                        .index_select(0, slot_idx_t)
                        .reshape(-1, unique_pixel_values.shape[-1])
                    )
                    inputs["image_grid_thw"] = full_grid_thw
        else:
            flat_images = [unique_images[u] for u in slot_to_unique]
            inputs = self._build_selection_inputs(prompts, flat_images, left_pad=True)
            inputs = move_to_cuda(inputs, self.config.model_device)

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        device = input_ids.device
        prompt_length = int(input_ids.shape[1])

        if hasattr(self.model, "_prepare_position_ids_for_generation"):
            position_ids = self.model._prepare_position_ids_for_generation(
                input_ids, dict(inputs)
            )
        else:
            pos = attention_mask.long().cumsum(-1) - 1
            position_ids = pos.masked_fill(attention_mask == 0, 0)

        cache_position = torch.arange(prompt_length, dtype=torch.long, device=device)
        extra_prefill = {
            k: v
            for k, v in inputs.items()
            if k not in ("input_ids", "attention_mask", "position_ids")
        }

        grammar = SelectionGrammar(
            tokens,
            prompt_length,
            cfg.max_writes,
            boxes=use_boxes,
            unified_vqa=cfg.unified_vqa,
            state_history=use_state_hist,
        )
        token_ids = getattr(self, "_selection_token_ids", None)
        id_to_col = getattr(self, "_selection_token_col", None)
        if token_ids is None or id_to_col is None:
            token_ids, id_to_col = _grammar_token_index(tokens)
        token_idx_tensor = torch.tensor(token_ids, dtype=torch.long, device=device)

        col_write = id_to_col[int(tokens.write)]
        col_skip = id_to_col[int(tokens.skip)]
        col_view_recent = (
            id_to_col[int(tokens.view_recent)]
            if cfg.unified_vqa and tokens.view_recent is not None
            else None
        )
        col_view_current = (
            id_to_col[int(tokens.view_current)]
            if cfg.unified_vqa and tokens.view_current is not None
            else None
        )
        col_state_history = (
            id_to_col[int(tokens.state_history)]
            if use_state_hist and tokens.state_history is not None
            else None
        )
        col_state_single = (
            id_to_col[int(tokens.state_single)]
            if use_state_hist and tokens.state_single is not None
            else None
        )
        view_token_set = (
            {int(tokens.view_current), int(tokens.view_recent)}
            if cfg.unified_vqa
            and tokens.view_current is not None
            and tokens.view_recent is not None
            else set()
        )

        stop_ids = set(
            tokens.stop_ids(unified_vqa=cfg.unified_vqa, state_history=use_state_hist)
        )
        max_new_tokens = (4 if use_state_hist else 3) + cfg.max_writes * (2 + 4 * 5)

        generated: List[List[int]] = [[] for _ in range(batch_size)]
        margins: List[float] = [0.0] * batch_size
        view_margins: List[float] = [0.0] * batch_size
        state_history_margins: List[float] = [0.0] * batch_size
        active_orig: List[int] = list(range(batch_size))
        past_key_values = None

        with self._inference_autocast():
            if dedup_vit:
                assert (
                    unique_pixel_values is not None and unique_grid_thw is not None
                )
                inputs_embeds = self.model.get_input_embeddings()(input_ids)
                img_out = self.model.model.get_image_features(
                    unique_pixel_values, unique_grid_thw
                )
                uniq_embeds = torch.stack(img_out.pooler_output, dim=0).to(
                    device=inputs_embeds.device, dtype=inputs_embeds.dtype
                )
                slot_idx_t = torch.tensor(
                    slot_to_unique, dtype=torch.long, device=device
                )
                all_img_embeds = uniq_embeds.index_select(0, slot_idx_t).reshape(
                    -1, inputs_embeds.shape[-1]
                )
                img_flat_idx = (
                    input_ids.reshape(-1) == self.model.config.image_token_id
                ).nonzero(as_tuple=True)[0]
                inputs_embeds = (
                    inputs_embeds.reshape(-1, inputs_embeds.shape[-1])
                    .index_copy(0, img_flat_idx, all_img_embeds)
                    .view_as(inputs_embeds)
                )
                out = self.model(
                    input_ids=None,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=True,
                    cache_position=cache_position,
                    logits_to_keep=1,
                )
                del inputs_embeds, uniq_embeds, all_img_embeds, img_out
            else:
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=True,
                    cache_position=cache_position,
                    logits_to_keep=1,
                    **extra_prefill,
                )
            past_key_values = out.past_key_values
            step_scores = (
                out.logits[:, -1, :].index_select(1, token_idx_tensor).float().cpu().tolist()
            )

            next_active: List[Tuple[int, int, int]] = []
            for row, orig_i in enumerate(active_orig):
                scores_row = step_scores[row]
                margins[orig_i] = float(scores_row[col_write] - scores_row[col_skip])
                nxt = _pick_next_token(grammar, generated[orig_i], scores_row, id_to_col)
                generated[orig_i].append(nxt)
                finished = (nxt in stop_ids) or (max_new_tokens == 1)
                if finished:
                    if cfg.unified_vqa:
                        assert (
                            col_view_recent is not None and col_view_current is not None
                        )
                        view_margins[orig_i] = float(
                            scores_row[col_view_recent] - scores_row[col_view_current]
                        )
                else:
                    next_active.append((row, orig_i, nxt))

            for step in range(1, max_new_tokens):
                if not next_active:
                    break
                if len(next_active) < len(active_orig):
                    keep_idx = torch.tensor(
                        [row for row, _, _ in next_active],
                        dtype=torch.long,
                        device=device,
                    )
                    _compact_past_key_values(past_key_values, keep_idx)
                    attention_mask = attention_mask.index_select(0, keep_idx)
                    if position_ids.ndim == 3:
                        position_ids = position_ids.index_select(1, keep_idx)
                    else:
                        position_ids = position_ids.index_select(0, keep_idx)

                active_orig = [orig_i for _, orig_i, _ in next_active]
                next_input_ids = torch.tensor(
                    [[tok] for _, _, tok in next_active],
                    dtype=torch.long,
                    device=device,
                )
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        attention_mask.new_ones((len(active_orig), 1)),
                    ],
                    dim=1,
                )
                position_ids = position_ids[..., -1:] + 1
                cache_position = cache_position[-1:] + 1

                out = self.model(
                    input_ids=next_input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    cache_position=cache_position,
                    logits_to_keep=1,
                )
                past_key_values = out.past_key_values
                step_scores = (
                    out.logits[:, -1, :]
                    .index_select(1, token_idx_tensor)
                    .float()
                    .cpu()
                    .tolist()
                )

                new_next_active: List[Tuple[int, int, int]] = []
                is_last_step = step == max_new_tokens - 1
                for row, orig_i in enumerate(active_orig):
                    scores_row = step_scores[row]
                    nxt = _pick_next_token(
                        grammar, generated[orig_i], scores_row, id_to_col
                    )
                    generated[orig_i].append(nxt)
                    if cfg.unified_vqa and nxt in view_token_set:
                        assert (
                            col_view_recent is not None
                            and col_view_current is not None
                        )
                        view_margins[orig_i] = float(
                            scores_row[col_view_recent] - scores_row[col_view_current]
                        )
                    if (nxt in stop_ids) or is_last_step:
                        if use_state_hist:
                            assert (
                                col_state_history is not None
                                and col_state_single is not None
                            )
                            state_history_margins[orig_i] = float(
                                scores_row[col_state_history]
                                - scores_row[col_state_single]
                            )
                    else:
                        new_next_active.append((row, orig_i, nxt))
                next_active = new_next_active

        # Release hybrid cache promptly between micro-batch chunks.
        del past_key_values, out, inputs, extra_prefill

        return [
            parse_selection(
                tokens,
                generated[i],
                margins[i],
                unified_vqa=cfg.unified_vqa,
                stm_frames_when_recent=cfg.unified_stm_frames,
                view_margin=view_margins[i],
                state_history=use_state_hist,
                obs_horizon_when_history=cfg.unified_obs_horizon,
                state_history_margin=state_history_margins[i],
            )
            for i in range(batch_size)
        ]

    # ------------------------------------------------------------------
    # Action pass: memory blocks in the prompt, memory images before cameras
    # ------------------------------------------------------------------
    def _action_prompt(self, observation, instruction):
        prefix, postfix = super()._action_prompt(observation, instruction)
        memory = observation.get(MEMORY_KEY)
        if memory is not None:
            cfg = self.memory_config
            prefix = inject_memory(
                prefix,
                num_memory=len(memory.frames),
                num_short_term=len(memory.short_term),
                frame=memory.frame_stamp,
                label=cfg.memory_label,
                memory_in_prompt=cfg.memory_in_prompt,
            )
        # Expand single <|propri|> placeholder to L consecutive tokens when
        # multi-step proprioception history (obs_horizon > 1) is supplied.
        use_state_string = getattr(
            self.config.data_config,
            "use_state_string_representation",
            self.config.train_config.get("use_state_string_representation", False),
        )
        rsad = observation.get("robot_state_action_data")
        if rsad is not None and not use_state_string:
            agent_pos = rsad.agent_pos
            if agent_pos is not None:
                propri_len = (
                    int(agent_pos.shape[1])
                    if agent_pos.ndim == 3
                    else (int(agent_pos.shape[0]) if agent_pos.ndim == 2 else 1)
                )
                if propri_len > 1 and self.propri_symbol in prefix:
                    prefix = prefix.replace(
                        self.propri_symbol, self.propri_symbol * propri_len, 1
                    )
        return prefix, postfix

    def _observation_images(self, observation):
        cameras = super()._observation_images(observation)
        memory = observation.get(MEMORY_KEY)
        if memory is None or not self.memory_config.memory_in_prompt:
            return cameras
        extra: List[Any] = [
            self._memory_image(f.image, memory.boxes.get(f.index))
            for f in memory.frames
        ]
        extra += [self._head_image(f.image) for f in memory.short_term]
        return extra + cameras

    def _head_image(self, image):
        """A head-camera frame resized exactly like the live head camera."""
        return self._resize_camera_images({"face_view": image})[0]

    def _resize_head_serving_numpy(self, image) -> np.ndarray:
        """Exact serving two-stage PIL resize for ``face_view`` returning uint8 numpy."""
        if isinstance(image, np.ndarray):
            img_pil = Image.fromarray(image)
        elif isinstance(image, Image.Image):
            img_pil = image
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
        orig_width, orig_height = img_pil.size
        data_cfg = self.config.data_config
        target_size = data_cfg.resolution.get("face_view", -1)
        if target_size != -1:
            if orig_width > orig_height:
                new_width = target_size
                new_height = int(target_size * orig_height / orig_width)
            else:
                new_height = target_size
                new_width = int(target_size * orig_width / orig_height)
            img_pil = img_pil.resize((new_width, new_height))
        current_width, current_height = img_pil.size
        resized_height, resized_width = qwen_smart_resize(
            current_height,
            current_width,
            factor=data_cfg.image_factor,
            min_pixels=data_cfg.min_pixels,
            max_pixels=data_cfg.max_pixels,
        )
        return np.array(img_pil.resize((resized_width, resized_height)), copy=True)

    def _head_image_numpy(
        self, image, *, cache: Optional[Dict[int, np.ndarray]] = None
    ) -> np.ndarray:
        """Resize a head-camera frame to numpy without a CUDA->CPU roundtrip."""
        img_id = id(image)
        if cache is not None and img_id in cache:
            return cache[img_id]
        cfg = getattr(self, "config", None)
        if getattr(cfg, "image_resize", "training") == "serving":
            resized_np = self._resize_head_serving_numpy(image)
        else:
            resized_np = self._to_numpy(self._head_image(image))
        if cache is not None:
            cache[img_id] = resized_np
        return resized_np

    def _memory_image(self, image, box: Optional[Box]):
        resized = self._head_image(image)
        if box is None or tuple(box) == FULL_FRAME_BOX:
            return resized
        if torch.is_tensor(resized):
            cropped = np.array(crop_to_box(resized.cpu().numpy(), box), copy=True)
            return torch.from_numpy(cropped).to(resized.device)
        return crop_to_box(resized, box)

    def _memory_image_numpy(
        self,
        image,
        box: Optional[Box],
        *,
        head_cache: Optional[Dict[int, np.ndarray]] = None,
    ) -> np.ndarray:
        resized = self._head_image_numpy(image, cache=head_cache)
        if box is None or tuple(box) == FULL_FRAME_BOX:
            return resized
        return np.array(crop_to_box(resized, box), copy=True)

    @staticmethod
    def _to_numpy(image):
        return image.cpu().numpy() if torch.is_tensor(image) else np.asarray(image)
