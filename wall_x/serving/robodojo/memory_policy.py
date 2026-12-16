"""RoboDojo policy for unified keyframe-memory checkpoints (zero task_id branching).

Each observation carries its episode's memory in ``kfmem_client_state_v1``
(see :mod:`wall_x.serving.robodojo.memory_protocol`); the response returns
the updated state (``mem_frame_ids``, ``mem_boxes``, ``stm_frames``,
``ring_plan``, ``rng_state``) alongside the full action chunk.

Zero ``task_id`` branching: memory selection, bounding-box cropping, and
short-term view taps (``stm_frames`` / ``ring_plan``) are determined entirely
by the model's unified VQA output.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from wall_x.serving.keyframe_memory.config import KeyframeMemoryConfig
from wall_x.serving.keyframe_memory.state import FULL_FRAME_BOX
from wall_x.serving.keyframe_memory.wrapper import MEMORY_KEY
from wall_x.serving.robodojo.memory_protocol import (
    MAX_ADVANCE,
    RESPONSE_KEY,
    ClientRequest,
    initial_state,
    parse_request,
    response_state,
    validate_sparse_ring,
)
from wall_x.serving.robodojo.policy import (
    _STATE_ROT6D_FP32,
    RoboDojoPolicyConfig,
    WallXRoboDojoPolicy,
    _invalid,
    _state_rot6d_fp32,
    observation_arms,
    quat_wxyz_to_matrix,
)

logger = logging.getLogger(__name__)

_CACHE_SIZE = 512


class ClientRng:
    """CUDA generator state carried by the client from request to request.

    Flow sampling draws its noise from the CUDA generator. Loading the client's
    state for the request and returning the advanced state makes an episode's
    noise sequence independent of whatever else the server ran in between.
    """

    def __init__(self, device: str):
        self.enabled = str(device).startswith("cuda") and torch.cuda.is_available()
        self.device = torch.device(device) if self.enabled else None
        self.initial = self._get() if self.enabled else None

    def _get(self) -> bytes:
        return bytes(torch.cuda.get_rng_state(self.device).numpy())

    def validate(self, raw: Optional[bytes]) -> None:
        if not self.enabled:
            if raw is not None:
                _invalid("CUDA RNG state is unavailable on this model host")
        elif raw is None:
            _invalid("rng_state is required for CUDA client-state mode")
        elif len(raw) != len(self.initial):
            _invalid("rng_state byte length does not match CUDA generator state")

    @contextlib.contextmanager
    def loaded(self, raw: Optional[bytes]):
        """Run with the client's generator; yields a function returning the new state."""
        if not self.enabled:
            yield lambda: None
            return
        saved = torch.cuda.get_rng_state(self.device)
        torch.cuda.set_rng_state(
            torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone(), self.device
        )
        try:
            yield self._get
        finally:
            torch.cuda.set_rng_state(saved, self.device)


class KeyframeMemoryRoboDojoPolicy(WallXRoboDojoPolicy):
    # Every request carries its own episode state, so requests from different
    # episodes can share the flow-action + residual refiner pass (see ``infer_batch``).
    supports_batch_infer = True
    # The client advances by ``replan_steps``; the platform still wants the
    # complete chunk, so every request returns the whole prediction horizon.
    returns_full_chunk = True

    def __init__(
        self,
        config: RoboDojoPolicyConfig,
        infer_config=None,
        memory: Optional[KeyframeMemoryConfig] = None,
        memory_overrides: Optional[Dict[str, Any]] = None,
    ):
        if config.replan_steps > MAX_ADVANCE:
            raise ValueError(
                f"keyframe-memory serving supports replan_steps <= {MAX_ADVANCE}, "
                f"got {config.replan_steps}"
            )
        self._memory = memory
        self._memory_overrides = dict(memory_overrides or {})
        self._box_cache: "OrderedDict[str, dict]" = OrderedDict()
        self._stm_cache: "OrderedDict[str, int]" = OrderedDict()
        self._obs_h_cache: "OrderedDict[str, int]" = OrderedDict()
        super().__init__(config, infer_config)
        self._rng = ClientRng(self.infer_config.model_device)

    @property
    def memory_config(self) -> KeyframeMemoryConfig:
        return self.model.memory_config

    def _build_model(self, infer_config):
        from wall_x.serving.keyframe_memory.wrapper import KeyframeMemoryModelWrapper

        vla_config = getattr(infer_config.model_config, "vla_config", None)
        memory = self._memory or KeyframeMemoryConfig.from_checkpoint(
            infer_config.data_config.epilogue_params,
            vla_config=vla_config,
            **self._memory_overrides,
        )
        return KeyframeMemoryModelWrapper(infer_config, memory)

    # ------------------------------------------------------------------
    # XPolicyLab model interface
    # ------------------------------------------------------------------
    def reset(self) -> Dict[str, Any]:
        self._pending = None
        return initial_state(self._rng.initial)

    def update_obs(self, obs: Mapping[str, Any]) -> None:
        self._pending = self._parse(obs)

    def get_action(self) -> Dict[str, Any]:
        if self._pending is None:
            raise RuntimeError("get_action called before update_obs")
        observation, instruction, request = self._pending
        self._pending = None
        self._prepare_request_state(instruction, request)
        is_first_step = request.previous_frame is None
        with self._rng.loaded(request.rng_state) as export_rng:
            memory, report = self.model.prepare_memory(
                instruction, request.state, is_first_step=is_first_step
            )
            self._apply_state_history(observation, request)
            output = self.model.infer_flow_action(
                {**observation, MEMORY_KEY: memory}, instruction
            )
            rng_state = export_rng()
        return self._respond(request, output, report, rng_state)

    def infer(self, obs: Mapping[str, Any]) -> Dict[str, Any]:
        """Single-episode atomic inference."""
        self.update_obs(obs)
        return self.get_action()

    def infer_batch(self, observations) -> List[Dict[str, Any]]:
        """Serve several episodes at once; one response per observation, in order.

        Each response matches what ``infer`` returns for that observation alone:
        selection runs per request on its isolated ``MemoryState``, and each
        request's initial flow noise is drawn from its own client RNG state.
        The flow-action + residual refiner forward runs batched across episodes.
        """
        t0 = time.perf_counter()
        if not isinstance(observations, (list, tuple)) or not observations:
            _invalid("infer_batch needs a nonempty list of observations")
        parsed = [self._parse(obs) for obs in observations]
        for _, instruction, request in parsed:
            self._prepare_request_state(instruction, request)
        noises, rng_states = [], []
        for _, _, request in parsed:
            with self._rng.loaded(request.rng_state) as export_rng:
                noises.append(self._initial_noise())
                rng_states.append(export_rng())
        prepared = self.model.prepare_memory_batch(
            [
                (instruction, request.state, request.previous_frame is None)
                for _, instruction, request in parsed
            ]
        )
        batch_obs = []
        batch_inst = []
        for (observation, instruction, request), (memory, _) in zip(parsed, prepared):
            self._apply_state_history(observation, request)
            batch_obs.append({**observation, MEMORY_KEY: memory})
            batch_inst.append(instruction)
        outputs = self.model.infer_flow_action_batch(
            batch_obs, batch_inst, init_noises=noises
        )
        reports = [report for _, report in prepared]
        responses = [
            self._respond(request, output, report, rng_state)
            for (_, _, request), output, report, rng_state in zip(
                parsed, outputs, reports, rng_states
            )
        ]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_sel = sum(1 for r in reports if getattr(r, "selection", None) is not None)
        n_sparse = sum(1 for _, _, req in parsed if req.ring_sparse)
        mems = [len(req.state.memory) for _, _, req in parsed]
        stms = sorted({int(req.state.stm_frames) for _, _, req in parsed})
        frames = [int(req.state.now) for _, _, req in parsed]
        logger.info(
            "infer_batch bs=%d dt=%.1fms (%.1fms/env) sel=%d sparse=%d/%d "
            "mem=[%d..%d] stm=%s frames=%s",
            len(parsed),
            dt_ms,
            dt_ms / max(len(parsed), 1),
            n_sel,
            n_sparse,
            len(parsed),
            min(mems),
            max(mems),
            stms,
            frames[:4] if len(frames) > 4 else frames,
        )
        return responses

    # ------------------------------------------------------------------
    # Request handling shared by single and batched paths
    # ------------------------------------------------------------------
    def _parse(self, obs: Mapping[str, Any]):
        if not isinstance(obs, Mapping):
            _invalid("observation must be a mapping")
        request = parse_request(
            obs, max_advance=self.config.replan_steps, config=self.memory_config
        )
        self._rng.validate(request.rng_state)
        observation, instruction = self._convert(obs)
        return observation, instruction, request

    def _prepare_request_state(self, instruction: str, request: ClientRequest) -> None:
        request.state.boxes = self._boxes_for(request)
        stm_frames, needs_stm_recovery = self._resolve_stm_frames(request)
        obs_horizon, needs_obs_h_recovery = self._resolve_obs_horizon(request)
        if request.ring_sparse:
            validate_sparse_ring(request, self.memory_config, stm_frames)
        if needs_stm_recovery or needs_obs_h_recovery:
            rec_stm, rec_obs_h = self.model.infer_modes_readonly(
                instruction, request.state
            )
            if needs_stm_recovery:
                stm_frames = rec_stm
                self._remember_stm(request.context_key, stm_frames)
                if request.ring_sparse:
                    validate_sparse_ring(request, self.memory_config, stm_frames)
            if needs_obs_h_recovery:
                obs_horizon = rec_obs_h
                self._remember_obs_h(request.context_key, obs_horizon)
        request.state.stm_frames = int(stm_frames)
        request.state.obs_horizon = int(obs_horizon)

    def _state_dict_to_agent_pos_row(
        self, state_dict: Mapping[str, Any]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert one raw RoboDojo arm state dict into ``(agent_pos, mask)`` of shape ``(1, 1, D)``."""
        from wall_x._vendor.harrix.infer.base_dataclass import RobotStateActionData

        arms = observation_arms({"state": state_dict})
        tmp = RobotStateActionData(config=self.infer_config)
        for side, (pose, grip) in arms.items():
            rot6d = (
                _state_rot6d_fp32(pose[3:])
                if _STATE_ROT6D_FP32
                else quat_wxyz_to_matrix(pose[3:])[:2].reshape(6)
            )
            tmp.save_state_data_with_key(
                pose[None, :3].astype(np.float32), f"follow_{side}_ee_cartesian_pos"
            )
            tmp.save_state_data_with_key(
                rot6d[None].astype(np.float32), f"follow_{side}_ee_rotation_6D"
            )
            tmp.save_state_data_with_key(
                np.array([[grip]], dtype=np.float32), f"follow_{side}_gripper"
            )
        return tmp.get_agent_pos(), tmp.get_agent_pos_mask()

    def _apply_state_history(
        self, observation: Dict[str, Any], request: ClientRequest
    ) -> None:
        """Assemble ``[1, obs_horizon, D]`` proprioception history when ``obs_horizon > 1``.

        Uses exact ``ActionProcessor`` left-padding semantics: for ``k = 0..obs_h-1``,
        ``target_frame = max(0, now - (obs_h - 1) + k)``. Frame ``now`` always comes
        from the current ``robot_state_action_data`` (so ``_absolute_arm`` anchor is
        untouched). Missing historical frames fall back to the nearest available
        frame in ``state_ring`` (or current state if ``state_ring`` was omitted).
        """
        obs_h = int(request.state.obs_horizon)
        if obs_h <= 1:
            return
        rsad = observation.get("robot_state_action_data")
        if rsad is None:
            return
        cur_pos = rsad.get_agent_pos()  # (1, 1, D)
        cur_mask = rsad.get_agent_pos_mask()  # (1, 1, D)
        now = int(request.state.now)
        ring_map = request.state_ring
        if not ring_map:
            rsad.agent_pos_override = np.repeat(cur_pos, obs_h, axis=1)
            rsad.agent_pos_mask_override = np.repeat(cur_mask, obs_h, axis=1)
            return

        row_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {
            now: (cur_pos, cur_mask)
        }
        available = sorted(set(ring_map.keys()) | {now})

        def _row_for(target: int) -> Tuple[np.ndarray, np.ndarray]:
            nearest = min(available, key=lambda fid: abs(fid - target))
            if nearest not in row_cache:
                row_cache[nearest] = self._state_dict_to_agent_pos_row(
                    ring_map[nearest]
                )
            return row_cache[nearest]

        pos_rows = []
        mask_rows = []
        for k in range(obs_h):
            target = max(0, now - (obs_h - 1) + k)
            pos_k, mask_k = _row_for(target)
            pos_rows.append(pos_k)
            mask_rows.append(mask_k)
        rsad.agent_pos_override = np.concatenate(pos_rows, axis=1)
        rsad.agent_pos_mask_override = np.concatenate(mask_rows, axis=1)

    def _initial_noise(self) -> torch.Tensor:
        """The flow noise the single path draws from the current CUDA generator."""
        config = self.infer_config
        return torch.randn(
            (1, int(config.action_horizon), int(config.action_dim)),
            dtype=torch.float32,
            device=config.model_device,
        )

    def _respond(self, request, output, report, rng_state) -> Dict[str, Any]:
        if report is not None:
            sel = report.selection
            suffix = f" {sel.view_mode}"
            if self.memory_config.unified_vqa_state_history:
                suffix += f" {sel.state_history_mode}"
            if sel.write:
                answer = (
                    "<|kf_write|>"
                    + "".join(
                        f"<|R_{i}|> ({b[0]},{b[1]}),({b[2]},{b[3]})"
                        for i in sel.slots
                        for b in (sel.boxes.get(i, FULL_FRAME_BOX),)
                    )
                    + f"<|kf_end|>{suffix}"
                )
            else:
                answer = f"<|kf_skip|>{suffix}"
            logger.info(
                "[%s] select t=%d answer=%s slots=%s written=%s "
                "margin=%+.3f view=%s(stm=%d,margin=%+.3f) "
                "hist=%s(obs_h=%d,margin=%+.3f) memory=%s mem_boxes=%s",
                request.context_key,
                report.now,
                answer,
                list(sel.slots),
                list(report.written),
                sel.margin,
                sel.view_mode,
                request.state.stm_frames,
                sel.view_margin,
                sel.state_history_mode,
                request.state.obs_horizon,
                sel.state_history_margin,
                [f.index for f in request.state.memory],
                dict(request.state.boxes),
            )
        self._remember_boxes(request)
        self._remember_stm(request.context_key, request.state.stm_frames)
        self._remember_obs_h(request.context_key, request.state.obs_horizon)
        return {
            "actions": self._actions(output["robot_state_action_data"]),
            RESPONSE_KEY: response_state(
                request,
                rng_state=rng_state,
                include_boxes=True,
                ring_plan=self.memory_config.ring_plan(request.state.stm_frames),
            ),
        }

    # ------------------------------------------------------------------
    # Fallback LRU caches for legacy clients that omit mem_boxes / stm_frames
    # ------------------------------------------------------------------
    def _boxes_for(self, request: ClientRequest) -> dict:
        key = request.context_key
        if request.previous_frame is None:
            self._box_cache.pop(key, None)
        if request.client_boxes is not None:
            return dict(request.client_boxes)
        cached = self._box_cache.get(key, {})
        frames = [f.index for f in request.state.memory]
        missing = [f for f in frames if f not in cached]
        if missing:
            logger.warning(
                "[%s] no boxes for memory frames %s; they stay uncropped", key, missing
            )
        return {f: cached[f] for f in frames if f in cached}

    def _remember_boxes(self, request: ClientRequest) -> None:
        self._box_cache[request.context_key] = dict(request.state.boxes)
        self._box_cache.move_to_end(request.context_key)
        while len(self._box_cache) > _CACHE_SIZE:
            self._box_cache.popitem(last=False)

    def _resolve_stm_frames(self, request: ClientRequest) -> Tuple[int, bool]:
        """3-layer stm_frames persistence: wire -> server LRU -> readonly fallback."""
        if not self.memory_config.unified_vqa:
            return 0, False
        key = request.context_key
        if request.previous_frame is None:
            self._stm_cache.pop(key, None)
            return 0, False
        if request.client_stm_frames is not None:
            return int(request.client_stm_frames), False
        if key in self._stm_cache:
            self._stm_cache.move_to_end(key)
            return int(self._stm_cache[key]), False
        if self.model.bank.selection_due(request.state):
            return 0, False
        return 0, True

    def _remember_stm(self, key: str, stm_frames: int) -> None:
        self._stm_cache[key] = int(stm_frames)
        self._stm_cache.move_to_end(key)
        while len(self._stm_cache) > _CACHE_SIZE:
            self._stm_cache.popitem(last=False)

    def _resolve_obs_horizon(self, request: ClientRequest) -> Tuple[int, bool]:
        """3-layer obs_horizon persistence: wire -> server LRU -> readonly fallback."""
        if not (
            self.memory_config.unified_vqa
            and self.memory_config.unified_vqa_state_history
        ):
            return 1, False
        key = request.context_key
        if request.previous_frame is None:
            self._obs_h_cache.pop(key, None)
            return 1, False
        if request.client_obs_horizon is not None:
            return int(request.client_obs_horizon), False
        if key in self._obs_h_cache:
            self._obs_h_cache.move_to_end(key)
            return int(self._obs_h_cache[key]), False
        if self.model.bank.selection_due(request.state):
            return 1, False
        return 1, True

    def _remember_obs_h(self, key: str, obs_horizon: int) -> None:
        self._obs_h_cache[key] = int(obs_horizon)
        self._obs_h_cache.move_to_end(key)
        while len(self._obs_h_cache) > _CACHE_SIZE:
            self._obs_h_cache.popitem(last=False)
