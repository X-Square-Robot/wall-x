"""Keyframe-memory serving configuration (zero task_id branching)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping


def _read_vla_field(vla_config: Any, key: str, default: Any) -> Any:
    if vla_config is None:
        return default
    if isinstance(vla_config, Mapping):
        return vla_config.get(key, default)
    return getattr(vla_config, key, default)


@dataclass(frozen=True)
class KeyframeMemoryConfig:
    """Geometry of the unified selection pass and memory bank.

    All selection, bounding-box cropping, and short-term view decisions come
    from the model's own unified VQA output — never from task names.
    """

    # Selection: every ``select_stride`` frames, ``num_candidates`` uniformly
    # spaced frames of the last ``window`` frames are offered as <|R_i|>.
    window: int = 48
    num_candidates: int = 16
    select_stride: int = 48
    # Only candidates newer than ``write_tail`` frames (and newer than the last
    # selection) may enter memory; older ones are context for the decision.
    write_tail: int = 48
    max_writes: int = 4
    # A new keyframe within this many frames of a stored one is a duplicate.
    dedup_radius: int = 3
    capacity: int = 22
    # Raw head-camera frames the client keeps/sends: [now - span, now].
    ring_span: int = 60

    # Action prompt (``keyframe_memory_packing`` epilogue params).
    memory_in_prompt: bool = True
    memory_label: str = "progress memory"
    frame_stamp: bool = False
    # Crop memory frames to the object box decoded with them (full-frame
    # (0, 0, 1000, 1000) boxes take the uncropped fast path).
    box_crop: bool = True

    # Unified VQA switches (read from ``model.config.vla_config``).
    unified_vqa: bool = True
    unified_stm_frames: int = 2
    unified_stm_stride: int = 4
    unified_vqa_state_history: bool = False
    unified_obs_horizon: int = 16

    def __post_init__(self):
        if not 0 < self.select_stride <= self.window:
            raise ValueError("select_stride must be in (0, window]")
        if not 0 < self.write_tail <= self.window:
            raise ValueError("write_tail must be in (0, window]")
        if self.ring_span < self.window:
            raise ValueError("ring_span must cover the selection window")
        if min(self.num_candidates, self.capacity, self.max_writes) < 1:
            raise ValueError("num_candidates, capacity and max_writes must be positive")
        if self.unified_stm_frames < 0 or self.unified_stm_stride < 1:
            raise ValueError("unified_stm_frames must be >= 0 and unified_stm_stride >= 1")
        if self.unified_obs_horizon < 1:
            raise ValueError("unified_obs_horizon must be >= 1")

    @classmethod
    def from_checkpoint(
        cls,
        epilogue_params: Mapping[str, Any],
        *,
        vla_config: Any = None,
        **overrides,
    ):
        """Read the action-prompt and unified-VQA switches from the checkpoint."""
        params = dict(epilogue_params or {})
        unified_vqa = bool(_read_vla_field(vla_config, "unified_vqa", True))
        unified_stm_frames = int(
            _read_vla_field(vla_config, "unified_vqa_stm_frames", 2)
        )
        unified_stm_stride = int(
            _read_vla_field(vla_config, "unified_vqa_stm_stride", 4)
        )
        unified_vqa_state_history = bool(
            _read_vla_field(vla_config, "unified_vqa_state_history", False)
        )
        unified_obs_horizon = int(
            _read_vla_field(vla_config, "unified_vqa_obs_horizon", 16)
        )
        vla_window = _read_vla_field(vla_config, "unified_vqa_window", None)
        vla_n_buffer = _read_vla_field(vla_config, "unified_vqa_n_buffer", None)
        vla_select_stride = _read_vla_field(vla_config, "unified_vqa_select_stride", None)
        vla_write_tail = _read_vla_field(vla_config, "unified_vqa_write_tail", None)
        window = int(vla_window) if vla_window is not None else 48
        num_candidates = int(vla_n_buffer) if vla_n_buffer is not None else 16
        select_stride = int(vla_select_stride) if vla_select_stride is not None else window
        write_tail = int(vla_write_tail) if vla_write_tail is not None else window
        base = cls(
            window=window,
            num_candidates=num_candidates,
            select_stride=select_stride,
            write_tail=write_tail,
            ring_span=max(60, window),
            memory_in_prompt=bool(params.get("memory_in_prompt", True)),
            memory_label=str(params.get("memory_display", "progress memory")),
            frame_stamp=bool(params.get("now_frame_stamp", not unified_vqa)),
            box_crop=bool(params.get("memory_box_crop", False)) or unified_vqa,
            unified_vqa=unified_vqa,
            unified_stm_frames=unified_stm_frames,
            unified_stm_stride=unified_stm_stride,
            unified_vqa_state_history=unified_vqa_state_history,
            unified_obs_horizon=unified_obs_horizon,
        )
        return replace(base, **overrides)

    def allowed_stm_values(self) -> tuple[int, ...]:
        return tuple(sorted({0, int(self.unified_stm_frames)}))

    def allowed_obs_horizon_values(self) -> tuple[int, ...]:
        if not (self.unified_vqa and self.unified_vqa_state_history):
            return (1,)
        return tuple(sorted({1, int(self.unified_obs_horizon)}))

    def ring_plan(self, stm_frames: int = 0) -> dict:
        """What a client needs to send only the ring frames a request reads."""
        return {
            "span": int(self.ring_span),
            "window": int(self.window),
            "num_candidates": int(self.num_candidates),
            "select_stride": int(self.select_stride),
            "short_term": [int(stm_frames), int(self.unified_stm_stride)],
            "selection": True,
        }
