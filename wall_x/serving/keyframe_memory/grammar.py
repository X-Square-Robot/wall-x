"""Constrained decoding of the unified keyframe-memory VQA answer.

Unified VQA grammar (mandatory box per written slot + 1-token view suffix)::

    <|kf_skip|> <VIEW>
    <|kf_write|><|R_i|> (x1,y1),(x2,y2)...<|kf_end|> <VIEW>

where ``<VIEW>`` is the single token ``' current'`` or ``' recent'``, slot
indices are distinct (1..``max_writes``), and box coordinates are integers in
``[0, 1000]`` without leading zeros (except ``0`` itself). Degenerate boxes
fall back to ``(0, 0, 1000, 1000)``.

Legacy non-unified grammar (``unified_vqa=False``) is also supported for
backwards compatibility with older checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from wall_x.serving.keyframe_memory.state import FULL_FRAME_BOX, Box, Selection

BOX_SCALE = 1000
_MAX_DIGITS = 4
# Training-format box text and its expected tokenization; checked against the
# checkpoint tokenizer so the grammar matches the trained answer format.
_BOX_SAMPLE = " (212,405),(378,592)"
_BOX_PIECES = [
    " (", "2", "1", "2", ",", "4", "0", "5", "),(",
    "3", "7", "8", ",", "5", "9", "2", ")",
]


@dataclass(frozen=True)
class SelectionTokens:
    write: int
    skip: int
    end: int
    slots: Tuple[int, ...]
    # Box grammar: " (" d+ "," d+ "),(" d+ "," d+ ")"
    box_open: Optional[int] = None
    comma: Optional[int] = None
    middle: Optional[int] = None
    box_close: Optional[int] = None
    digits: Tuple[int, ...] = ()
    # Unified VQA view suffix: " current" vs " recent"
    view_current: Optional[int] = None
    view_recent: Optional[int] = None
    # Unified VQA v2 state-history suffix: " single" vs " history"
    state_single: Optional[int] = None
    state_history: Optional[int] = None

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer,
        num_candidates: int,
        *,
        boxes: bool = True,
        unified_vqa: bool = True,
        state_history: bool = False,
    ):
        ids = {
            name: tokenizer.convert_tokens_to_ids(token)
            for name, token in (
                ("write", "<|kf_write|>"),
                ("skip", "<|kf_skip|>"),
                ("end", "<|kf_end|>"),
            )
        }
        slots = tuple(
            tokenizer.convert_tokens_to_ids(f"<|R_{i}|>") for i in range(num_candidates)
        )
        unknown = {tokenizer.unk_token_id, None}
        if set(ids.values()) & unknown or set(slots) & unknown:
            raise ValueError(
                "tokenizer lacks the keyframe-memory special tokens "
                "(<|kf_write|>, <|kf_skip|>, <|kf_end|>, <|R_i|>); this checkpoint "
                "was not trained for keyframe memory"
            )
        view_current: Optional[int] = None
        view_recent: Optional[int] = None
        state_single: Optional[int] = None
        state_history_tok: Optional[int] = None
        if unified_vqa:
            cur_ids = tokenizer.encode(" current", add_special_tokens=False)
            rec_ids = tokenizer.encode(" recent", add_special_tokens=False)
            if len(cur_ids) != 1 or len(rec_ids) != 1 or cur_ids[0] == rec_ids[0]:
                raise ValueError(
                    f"Expected distinct single-token view IDs for ' current'/' recent', "
                    f"got {cur_ids!r} / {rec_ids!r}"
                )
            if (
                tokenizer.decode(cur_ids) != " current"
                or tokenizer.decode(rec_ids) != " recent"
            ):
                raise ValueError(
                    f"Unexpected view tokenization: {tokenizer.decode(cur_ids)!r} / "
                    f"{tokenizer.decode(rec_ids)!r}"
                )
            view_current = int(cur_ids[0])
            view_recent = int(rec_ids[0])
            if state_history:
                sgl_ids = tokenizer.encode(" single", add_special_tokens=False)
                hst_ids = tokenizer.encode(" history", add_special_tokens=False)
                if len(sgl_ids) != 1 or len(hst_ids) != 1 or sgl_ids[0] == hst_ids[0]:
                    raise ValueError(
                        f"Expected distinct single-token state-history IDs for ' single'/' history', "
                        f"got {sgl_ids!r} / {hst_ids!r}"
                    )
                if (
                    tokenizer.decode(sgl_ids) != " single"
                    or tokenizer.decode(hst_ids) != " history"
                ):
                    raise ValueError(
                        f"Unexpected state-history tokenization: {tokenizer.decode(sgl_ids)!r} / "
                        f"{tokenizer.decode(hst_ids)!r}"
                    )
                state_single = int(sgl_ids[0])
                state_history_tok = int(hst_ids[0])
            boxes = True

        if not boxes:
            return cls(
                slots=slots,
                view_current=view_current,
                view_recent=view_recent,
                state_single=state_single,
                state_history=state_history_tok,
                **ids,
            )

        sample = tokenizer(_BOX_SAMPLE, add_special_tokens=False)["input_ids"]
        digits = tuple(tokenizer.convert_tokens_to_ids(str(d)) for d in range(10))
        if (
            [tokenizer.decode([t]) for t in sample] != _BOX_PIECES
            or len(set(digits)) != 10
        ):
            raise ValueError(
                "unexpected box tokenization; the box grammar would not match training"
            )
        return cls(
            slots=slots,
            box_open=int(sample[0]),
            comma=int(sample[4]),
            middle=int(sample[8]),
            box_close=int(sample[16]),
            digits=tuple(int(d) for d in digits),
            view_current=view_current,
            view_recent=view_recent,
            state_single=state_single,
            state_history=state_history_tok,
            **ids,
        )

    def stop_ids(
        self, *, unified_vqa: bool = True, state_history: bool = False
    ) -> List[int]:
        if unified_vqa and state_history:
            assert self.state_single is not None and self.state_history is not None
            return [self.state_single, self.state_history]
        if unified_vqa:
            assert self.view_current is not None and self.view_recent is not None
            return [self.view_current, self.view_recent]
        return [self.skip, self.end]

    @property
    def stop(self) -> List[int]:
        return [self.skip, self.end]


class _Cursor:
    """Where a partial answer stands in the grammar."""

    def __init__(self):
        self.started = False  # <|kf_write|> emitted
        self.skipped = False  # <|kf_skip|> emitted
        self.ended = False  # <|kf_end|> emitted
        self.view_chosen = False  # " current"/" recent" emitted after skip/end
        self.chosen: List[int] = []
        self.after_slot = False  # last token was a slot: a box must/may open
        self.box_seps: Optional[List[int]] = None  # separators still to come
        self.digits_buf: List[int] = []  # digits of current coordinate


def _walk(tokens: SelectionTokens, generated: Sequence[int]) -> _Cursor:
    digit_of = {tok: d for d, tok in enumerate(tokens.digits)}
    cursor = _Cursor()
    for tok in generated:
        if not cursor.started and not cursor.skipped:
            if tok == tokens.write:
                cursor.started = True
            elif tok == tokens.skip:
                cursor.skipped = True
            continue
        if cursor.skipped or cursor.ended:
            if tok in (tokens.view_current, tokens.view_recent):
                cursor.view_chosen = True
            continue
        if cursor.box_seps is not None:
            if tok == cursor.box_seps[0]:
                cursor.box_seps.pop(0)
                cursor.digits_buf = []
                if not cursor.box_seps:
                    cursor.box_seps = None
            elif tok in digit_of:
                cursor.digits_buf.append(digit_of[tok])
            continue
        if tok == tokens.end:
            cursor.ended = True
            cursor.after_slot = False
        elif tok == tokens.box_open and cursor.after_slot:
            cursor.box_seps = [
                tokens.comma,
                tokens.middle,
                tokens.comma,
                tokens.box_close,
            ]
            cursor.digits_buf = []
            cursor.after_slot = False
        elif tok in tokens.slots:
            cursor.chosen.append(tokens.slots.index(tok))
            cursor.after_slot = True
    return cursor


class SelectionGrammar:
    """``LogitsProcessor`` restricting greedy decoding to valid answers."""

    def __init__(
        self,
        tokens: SelectionTokens,
        prompt_length: int,
        max_writes: int,
        *,
        boxes: bool = True,
        unified_vqa: bool = True,
        state_history: bool = False,
    ):
        self.tokens = tokens
        self.prompt_length = prompt_length
        self.max_writes = max_writes
        self.unified_vqa = unified_vqa
        self.state_history = bool(state_history and unified_vqa)
        self.boxes = (boxes or unified_vqa) and tokens.box_open is not None

    def allowed(self, generated: Sequence[int]) -> Tuple[List[int], List[int]]:
        """Return ``(allowed, merged_into_end)`` for the next token."""
        t = self.tokens
        if not generated:
            return [t.write, t.skip], []
        cursor = _walk(t, generated)

        if self.unified_vqa:
            assert t.view_current is not None and t.view_recent is not None
            if cursor.skipped or cursor.ended:
                if self.state_history and cursor.view_chosen:
                    assert t.state_single is not None and t.state_history is not None
                    return [t.state_single, t.state_history], []
                return [t.view_current, t.view_recent], []
            if cursor.box_seps is not None:
                sep = cursor.box_seps[0]
                d = cursor.digits_buf
                if len(d) == 0:
                    return list(t.digits), []
                if d == [0]:
                    return [sep], []
                if len(d) == 3:
                    if d == [1, 0, 0]:
                        return [t.digits[0], sep], []
                    return [sep], []
                if len(d) >= _MAX_DIGITS:
                    return [sep], []
                return list(t.digits) + [sep], []
            if cursor.after_slot:
                # Mandatory box immediately after <|R_i|>
                return [t.box_open], []
            remaining = [s for i, s in enumerate(t.slots) if i not in cursor.chosen]
            if len(cursor.chosen) == 0:
                # Disallow empty write: <|kf_end|> forbidden until >= 1 slot chosen.
                return remaining if remaining else [t.end], []
            if len(cursor.chosen) >= self.max_writes or not remaining:
                return [t.end], []
            return remaining + [t.end], []

        # Legacy non-unified grammar
        if cursor.box_seps is not None:
            allowed = list(t.digits) if len(cursor.digits_buf) < _MAX_DIGITS else []
            if cursor.digits_buf:
                allowed.append(cursor.box_seps[0])
            return allowed, []
        remaining = [s for i, s in enumerate(t.slots) if i not in cursor.chosen]
        box = [t.box_open] if self.boxes and cursor.after_slot else []
        if len(cursor.chosen) >= self.max_writes:
            return box + [t.end], remaining
        return box + remaining + [t.end], []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        masked = torch.full_like(scores, float("-inf"))
        for row in range(input_ids.shape[0]):
            allowed, merged = self.allowed(
                input_ids[row, self.prompt_length :].tolist()
            )
            masked[row, allowed] = scores[row, allowed]
            if merged:
                end = self.tokens.end
                masked[row, end] = torch.max(scores[row, merged + [end]])
        return masked


def parse_selection(
    tokens: SelectionTokens,
    generated: Sequence[int],
    margin: float,
    *,
    unified_vqa: bool = True,
    stm_frames_when_recent: int = 2,
    view_margin: float = 0.0,
    state_history: bool = False,
    obs_horizon_when_history: int = 16,
    state_history_margin: float = 0.0,
) -> Selection:
    view_mode = "current"
    stm_frames = 0
    state_history_mode = "single"
    obs_horizon = 1
    if unified_vqa and generated:
        if state_history:
            hist_tok = generated[-1]
            if tokens.state_history is not None and hist_tok == tokens.state_history:
                state_history_mode = "history"
                obs_horizon = int(obs_horizon_when_history)
            else:
                state_history_mode = "single"
                obs_horizon = 1
            view_tok = generated[-2] if len(generated) >= 2 else None
        else:
            view_tok = generated[-1]
        if tokens.view_recent is not None and view_tok == tokens.view_recent:
            view_mode = "recent"
            stm_frames = int(stm_frames_when_recent)
        else:
            view_mode = "current"
            stm_frames = 0

    if not generated or generated[0] != tokens.write:
        return Selection(
            write=False,
            margin=margin,
            view_mode=view_mode,
            stm_frames=stm_frames,
            view_margin=view_margin,
            state_history_mode=state_history_mode,
            obs_horizon=obs_horizon,
            state_history_margin=state_history_margin,
        )

    slots: List[int] = []
    boxes: Dict[int, Box] = {}
    digit_of = {tok: d for d, tok in enumerate(tokens.digits)}
    values: List[int] = []
    current = ""
    in_box = False
    for tok in generated[1:]:
        if tok == tokens.end:
            break
        if in_box:
            if tok in digit_of:
                current += str(digit_of[tok])
                continue
            values.append(int(current))
            current = ""
            if tok == tokens.box_close:
                in_box = False
                if len(values) == 4:
                    x1, y1, x2, y2 = (min(BOX_SCALE, v) for v in values)
                    if 0 <= x1 < x2 <= BOX_SCALE and 0 <= y1 < y2 <= BOX_SCALE:
                        boxes[slots[-1]] = (x1, y1, x2, y2)
                    elif unified_vqa:
                        boxes[slots[-1]] = FULL_FRAME_BOX
            continue
        if tok == tokens.box_open:
            in_box, values = True, []
        elif tok in tokens.slots:
            slots.append(tokens.slots.index(tok))
    if unified_vqa:
        for slot in slots:
            boxes.setdefault(slot, FULL_FRAME_BOX)
    return Selection(
        write=True,
        slots=tuple(slots),
        boxes=boxes,
        margin=margin,
        view_mode=view_mode,
        stm_frames=stm_frames,
        view_margin=view_margin,
        state_history_mode=state_history_mode,
        obs_horizon=obs_horizon,
        state_history_margin=state_history_margin,
    )
