"""WebSocket policy server (multi-connection, supports both CALL and INFER)."""

from __future__ import annotations

import asyncio
import inspect
import io
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import msgpack
import numpy as np
from PIL import Image
from websockets.asyncio.server import Server, ServerConnection, serve

from wall_x.serving.robodojo.protocol.codec import decode_envelope, encode_frame
from wall_x.serving.robodojo.protocol.exceptions import ErrorCode, WsError
from wall_x.serving.robodojo.protocol.messages import (
    CAPABILITY_JPEG_NDARRAY_V1,
    MessageType,
)
from wall_x.serving.robodojo.protocol.schemas import Frame

logger = logging.getLogger(__name__)


def _ok_payload(result: Any = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": True}
    if result is not None:
        payload["result"] = result
    return payload


_IMAGE_FIELDS = ("color", "rgb", "image", "image_rgb")


def _decode_image_bytes(val: Any) -> Any:
    """Decode standard RGB JPEG/PNG image bytes into an HxWx3 uint8 RGB array."""
    if isinstance(val, np.ndarray):
        return val
    if isinstance(val, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(val))) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    return val


def _decode_obs_images(obj: Any) -> Any:
    """Decode any RGB JPEG/bytes camera frames inside an observation or list of observations."""
    if isinstance(obj, list):
        return [_decode_obs_images(item) for item in obj]
    if not isinstance(obj, Mapping):
        return obj
    vision = obj.get("vision")
    if not isinstance(vision, Mapping):
        return obj
    changed = False
    new_vision = {}
    for cam, entry in vision.items():
        if isinstance(entry, Mapping):
            entry_copy = None
            for field in _IMAGE_FIELDS:
                raw = entry.get(field)
                if isinstance(raw, (bytes, bytearray, memoryview)):
                    if entry_copy is None:
                        entry_copy = dict(entry)
                    entry_copy[field] = _decode_image_bytes(raw)
                    changed = True
            if entry_copy is not None:
                entry = entry_copy
        elif isinstance(entry, (bytes, bytearray, memoryview)):
            entry = _decode_image_bytes(entry)
            changed = True
        new_vision[cam] = entry
    if not changed:
        return obj
    out = dict(obj)
    out["vision"] = new_vision
    return out


@dataclass
class PolicyServerConfig:
    host: str = "0.0.0.0"
    port: int = 19000
    ws_ping_interval_s: float | None = 20.0
    ws_ping_timeout_s: float | None = 20.0
    jpeg_ndarray_v1: bool = False
    # None matches XPolicyLab's WsModelClient (avoids multi-MB deflate CPU overhead).
    ws_compression: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.jpeg_ndarray_v1, bool):
            raise TypeError("jpeg_ndarray_v1 must be a bool")


@dataclass
class PolicyServer:
    model: Any
    config: PolicyServerConfig = field(default_factory=PolicyServerConfig)
    _server: Server | None = field(default=None, init=False)
    _model_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock,
        init=False,
        repr=False,
    )

    async def start(self) -> None:
        if self._server is not None:
            return
        self._server = await serve(
            self._handle_connection,
            self.config.host,
            self.config.port,
            max_size=None,
            ping_interval=self.config.ws_ping_interval_s,
            ping_timeout=self.config.ws_ping_timeout_s,
            compression=self.config.ws_compression,
        )
        logger.info("websocket policy server listening on %s", self.url)

    async def stop(self) -> None:
        if self._server is None:
            return
        self._server.close()
        await self._server.wait_closed()
        self._server = None

    async def serve_forever(self) -> None:
        await self.start()
        assert self._server is not None
        await self._server.serve_forever()

    @property
    def url(self) -> str:
        port = self.config.port
        if self._server is not None and self._server.sockets:
            port = self._server.sockets[0].getsockname()[1]
        return f"ws://{self.config.host}:{port}"

    async def _handle_connection(self, websocket: ServerConnection) -> None:
        send_lock = asyncio.Lock()
        pending: set[asyncio.Task[None]] = set()

        async def respond(
            frame: Frame,
            *,
            decode_ms: float,
            request_bytes: int,
        ) -> None:
            dispatch_start = time.perf_counter()
            try:
                response = await self.process_frame(frame)
                dispatch_ms = (time.perf_counter() - dispatch_start) * 1000.0
                if response is None:
                    await websocket.close()
                    return
                encode_start = time.perf_counter()
                encoded = encode_frame(response)
                encode_ms = (time.perf_counter() - encode_start) * 1000.0
                send_start = time.perf_counter()
                async with send_lock:
                    await websocket.send(encoded)
                send_ms = (time.perf_counter() - send_start) * 1000.0
                logger.info(
                    "[WS_TIMING] type=%s request_id=%s request_bytes=%d "
                    "response_bytes=%d decode_ms=%.3f dispatch_ms=%.3f "
                    "encode_ms=%.3f send_ms=%.3f",
                    frame.message_type.value,
                    frame.request_id,
                    request_bytes,
                    len(encoded),
                    decode_ms,
                    dispatch_ms,
                    encode_ms,
                    send_ms,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("failed to send policy server response")

        try:
            async for raw in websocket:
                if not isinstance(raw, (bytes, bytearray)):
                    continue
                decode_start = time.perf_counter()
                try:
                    frame = decode_envelope(bytes(raw))
                except WsError as exc:
                    decode_ms = (time.perf_counter() - decode_start) * 1000.0
                    logger.error(
                        "[WS_TIMING] invalid request request_bytes=%d "
                        "decode_ms=%.3f error=%s",
                        len(raw),
                        decode_ms,
                        exc,
                    )
                    error_response = self._invalid_frame_reply_from_raw(
                        bytes(raw),
                        exc,
                    )
                    if error_response is not None:
                        async with send_lock:
                            await websocket.send(encode_frame(error_response))
                    continue
                decode_ms = (time.perf_counter() - decode_start) * 1000.0
                task = asyncio.create_task(
                    respond(
                        frame,
                        decode_ms=decode_ms,
                        request_bytes=len(raw),
                    )
                )
                pending.add(task)
                task.add_done_callback(pending.discard)
        finally:
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    @staticmethod
    def _invalid_frame_reply_from_raw(data: bytes, exc: WsError) -> Frame | None:
        try:
            wire = msgpack.unpackb(data, raw=False, strict_map_key=False)
        except Exception:
            return None
        if not isinstance(wire, Mapping):
            return None

        request_id = wire.get("message_id")
        evaluation_id = wire.get("evaluation_id")
        if request_id is None or evaluation_id is None:
            return None
        return Frame(
            message_type=MessageType.ERROR,
            request_id=str(request_id),
            evaluation_id=str(evaluation_id),
            payload={
                "code": ErrorCode.INVALID_FRAME.value,
                "message": exc.message,
                "details": exc.details or {},
            },
        )

    async def process_frame(self, frame: Frame) -> Frame | None:
        try:
            return await self._dispatch_frame(frame)
        except WsError as exc:
            return self._error_reply(frame, exc.code, exc.message, exc.details)
        except Exception as exc:
            logger.exception("policy server request failed")
            return self._error_reply(frame, ErrorCode.INTERNAL, str(exc))

    def _reply(
        self,
        frame: Frame,
        message_type: MessageType,
        payload: dict[str, Any] | None = None,
    ) -> Frame:
        return Frame(
            message_type=message_type,
            request_id=frame.request_id,
            evaluation_id=frame.evaluation_id,
            action_case_id=frame.action_case_id,
            trial_id=frame.trial_id,
            repeat_index=frame.repeat_index,
            step=frame.step,
            payload=payload or {},
        )

    def _error_reply(
        self,
        frame: Frame,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> Frame:
        return self._reply(
            frame,
            MessageType.ERROR,
            {
                "code": code.value,
                "message": message,
                "details": details or {},
            },
        )

    async def _invoke_method(self, method, *args: Any) -> Any:
        if inspect.iscoroutinefunction(method):
            return await method(*args)
        result = await self._run_sync(method, *args)
        if inspect.isawaitable(result):
            return await result
        return result

    @staticmethod
    async def _run_sync(method, *args: Any) -> Any:
        task = asyncio.create_task(asyncio.to_thread(method, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            try:
                await task
            except Exception:
                logger.exception("model method failed after caller cancellation")
            raise

    async def _call_model_method(self, method, *args: Any) -> Any:
        async with self._model_lock:
            return await self._invoke_method(method, *args)

    def _supports_batch_infer(self) -> bool:
        declared_support = getattr(self.model, "supports_batch_infer", None)
        if declared_support is not None:
            return bool(declared_support)
        return callable(getattr(self.model, "infer_batch", None)) or (
            callable(getattr(self.model, "update_obs_batch", None))
            and callable(getattr(self.model, "get_action_batch", None))
        )

    @staticmethod
    def _requested_capabilities(frame: Frame) -> set[str]:
        requested = frame.payload.get("capabilities", [])
        if requested is None:
            return set()
        if not isinstance(requested, (list, tuple)) or any(
            not isinstance(capability, str) for capability in requested
        ):
            raise WsError(
                ErrorCode.INVALID_FRAME,
                "hello payload capabilities must be a sequence of strings",
            )
        return set(requested)

    @staticmethod
    def _batch_length(value: Any, field_name: str) -> int:
        if isinstance(value, (str, bytes, bytearray, Mapping)):
            raise WsError(
                ErrorCode.INVALID_FRAME,
                f"infer payload field {field_name!r} must be a batch sequence",
            )
        try:
            size = len(value)
        except (TypeError, AttributeError) as exc:
            raise WsError(
                ErrorCode.INVALID_FRAME,
                f"infer payload field {field_name!r} must be a batch sequence",
            ) from exc
        if size <= 0:
            raise WsError(
                ErrorCode.INVALID_FRAME,
                f"infer payload field {field_name!r} must not be empty",
            )
        return size

    @staticmethod
    def _validate_observation(observation: Any, field_name: str) -> None:
        if not isinstance(observation, Mapping):
            raise WsError(
                ErrorCode.INVALID_FRAME,
                f"infer payload field {field_name!r} must be a map",
            )

    @classmethod
    def _validate_batch(cls, observations: Any, env_ids: Any) -> int:
        batch_size = cls._batch_length(observations, "observations")
        for index, observation in enumerate(observations):
            cls._validate_observation(observation, f"observations[{index}]")
        if env_ids is not None:
            env_count = cls._batch_length(env_ids, "env_ids")
            if any(
                isinstance(env_id, bool) or not isinstance(env_id, int)
                for env_id in env_ids
            ):
                raise WsError(
                    ErrorCode.INVALID_FRAME,
                    "infer payload field 'env_ids' must contain integers",
                )
            if len(set(env_ids)) != env_count:
                raise WsError(
                    ErrorCode.INVALID_FRAME,
                    "infer payload field 'env_ids' must not contain duplicates",
                )
            if env_count != batch_size:
                raise WsError(
                    ErrorCode.INVALID_FRAME,
                    "infer payload batch length mismatch: "
                    f"len(observations)={batch_size}, len(env_ids)={env_count}",
                )
        return batch_size

    async def _dispatch_frame(self, frame: Frame) -> Frame | None:
        if frame.message_type == MessageType.HELLO:
            requested_capabilities = self._requested_capabilities(frame)
            capabilities = []
            if self._supports_batch_infer():
                capabilities.append("batch_infer")
            if (
                self.config.jpeg_ndarray_v1
                and CAPABILITY_JPEG_NDARRAY_V1 in requested_capabilities
            ):
                capabilities.append(CAPABILITY_JPEG_NDARRAY_V1)
            return self._reply(
                frame,
                MessageType.HELLO_ACK,
                {
                    "ok": True,
                    "server": "wall_x",
                    "capabilities": capabilities,
                },
            )
        if frame.message_type == MessageType.PREPARE_CASE:
            return await self._handle_prepare_case(frame)
        if frame.message_type == MessageType.RESET:
            return await self._handle_reset(frame)
        if frame.message_type == MessageType.CALL:
            return await self._handle_call(frame)
        if frame.message_type == MessageType.INFER:
            return await self._handle_infer(frame)
        if frame.message_type == MessageType.TRIAL_END:
            return await self._handle_trial_end(frame)
        if frame.message_type == MessageType.HEARTBEAT:
            return self._reply(frame, MessageType.HEARTBEAT_ACK, {"ok": True})
        if frame.message_type == MessageType.CLOSE:
            return None
        raise WsError(
            ErrorCode.UNKNOWN_MESSAGE_TYPE,
            f"unsupported request type: {frame.message_type.value}",
        )

    async def _handle_call(self, frame: Frame) -> Frame:
        """Generic RPC matching XPolicyLab's WsModelClient.call(func_name, obs)."""
        func_name = frame.payload.get("func_name")
        if (
            not isinstance(func_name, str)
            or not func_name
            or func_name.startswith("_")
        ):
            raise WsError(
                ErrorCode.INVALID_FRAME, f"invalid call func_name: {func_name!r}"
            )
        method = getattr(self.model, func_name, None)
        if not callable(method):
            raise WsError(
                ErrorCode.CALL_FAILED, f"model has no callable method {func_name!r}"
            )

        obs = frame.payload.get("obs") if "obs" in frame.payload else None
        if obs is not None:
            try:
                obs = await asyncio.to_thread(_decode_obs_images, obs)
            except Exception as exc:
                raise WsError(ErrorCode.INVALID_FRAME, str(exc)) from exc

        batch_size = (
            len(obs)
            if func_name == "infer_batch" and isinstance(obs, (list, tuple))
            else (1 if func_name == "infer" else 0)
        )
        start = time.perf_counter()
        try:
            if obs is None:
                result = await self._call_model_method(method)
            else:
                result = await self._call_model_method(method, obs)
        except WsError:
            raise
        except Exception as exc:
            logger.exception("model.%s failed", func_name)
            raise WsError(ErrorCode.CALL_FAILED, str(exc)) from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        if batch_size > 0:
            logger.info(
                "[CALL_TIMING] func=%s B=%d eval=%s latency_ms=%.3f",
                func_name,
                batch_size,
                frame.evaluation_id,
                latency_ms,
            )
        payload = _ok_payload(result)
        payload["latency_ms"] = latency_ms
        return self._reply(frame, MessageType.CALL_RESULT, payload)

    async def _handle_prepare_case(self, frame: Frame) -> Frame:
        case_meta = dict(frame.payload)
        if frame.action_case_id is not None:
            case_meta.setdefault("action_case_id", frame.action_case_id)

        hook = getattr(self.model, "prepare_case", None)
        hook_result = (
            await self._call_model_method(hook, case_meta) if callable(hook) else None
        )
        return self._reply(
            frame, MessageType.PREPARE_CASE_ACK, _ok_payload(hook_result)
        )

    async def _handle_reset(self, frame: Frame) -> Frame:
        method = getattr(self.model, "reset", None)
        if not callable(method):
            raise WsError(ErrorCode.RESET_FAILED, "model.reset is not callable")
        try:
            result = await self._call_model_method(method)
        except Exception as exc:
            raise WsError(ErrorCode.RESET_FAILED, str(exc)) from exc
        return self._reply(frame, MessageType.RESET_RESULT, _ok_payload(result))

    async def _handle_infer_batch(self, frame: Frame, observations: Any) -> Frame:
        env_ids = frame.payload.get("env_ids")
        batch_size = self._validate_batch(observations, env_ids)
        if not self._supports_batch_infer():
            raise WsError(
                ErrorCode.INVALID_FRAME,
                "server model does not advertise batch_infer",
            )
        try:
            observations = await asyncio.to_thread(_decode_obs_images, observations)
        except Exception as exc:
            raise WsError(ErrorCode.INVALID_FRAME, str(exc)) from exc

        start = time.perf_counter()
        try:
            infer_batch = getattr(self.model, "infer_batch", None)
            if callable(infer_batch):
                result = await self._call_model_method(infer_batch, observations)
            else:
                async with self._model_lock:
                    update_obs_batch = getattr(self.model, "update_obs_batch", None)
                    get_action_batch = getattr(self.model, "get_action_batch", None)
                    if not (callable(update_obs_batch) and callable(get_action_batch)):
                        raise AttributeError(
                            "model must implement infer_batch(observations) or "
                            "update_obs_batch()/get_action_batch()"
                        )
                    await self._invoke_method(update_obs_batch, observations)
                    result = await self._invoke_method(get_action_batch, env_ids)
            if len(result) != batch_size:
                raise ValueError(
                    "batch inference result length mismatch: "
                    f"len(observations)={batch_size}, len(actions_batch)={len(result)}"
                )
        except WsError:
            raise
        except Exception as exc:
            logger.exception("[BATCH_TIMING] failed B=%d", batch_size)
            raise WsError(ErrorCode.INFER_FAILED, str(exc)) from exc
        latency_ms = (time.perf_counter() - start) * 1000.0
        logger.info("[BATCH_TIMING] B=%d latency_ms=%.3f", batch_size, latency_ms)
        return self._reply(
            frame,
            MessageType.INFER_RESULT,
            {
                "actions_batch": result,
                "latency_ms": latency_ms,
                "timings_ms": {"server_infer_total": latency_ms},
                "batch_profile": {
                    "batch_size": batch_size,
                    "session_capacity": batch_size,
                },
            },
        )

    async def _handle_infer(self, frame: Frame) -> Frame:
        if "observation" in frame.payload and "observations" in frame.payload:
            raise WsError(
                ErrorCode.INVALID_FRAME,
                "infer payload must contain exactly one of observation or observations",
            )
        observations = frame.payload.get("observations")
        if observations is not None:
            return await self._handle_infer_batch(frame, observations)
        observation = frame.payload.get("observation")
        if observation is None:
            raise WsError(ErrorCode.INVALID_FRAME, "infer payload missing observation")
        self._validate_observation(observation, "observation")
        try:
            observation = await asyncio.to_thread(_decode_obs_images, observation)
        except Exception as exc:
            raise WsError(ErrorCode.INVALID_FRAME, str(exc)) from exc

        start = time.perf_counter()
        try:
            async with self._model_lock:
                infer = getattr(self.model, "infer", None)
                if callable(infer):
                    result = await self._invoke_method(infer, observation)
                else:
                    update_obs = getattr(self.model, "update_obs", None)
                    get_action = getattr(self.model, "get_action", None)
                    if not (callable(update_obs) and callable(get_action)):
                        raise AttributeError(
                            "model must implement infer(observation) or update_obs()/get_action()"
                        )
                    await self._invoke_method(update_obs, observation)
                    result = await self._invoke_method(get_action)
        except WsError:
            raise
        except Exception as exc:
            raise WsError(ErrorCode.INFER_FAILED, str(exc)) from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        if isinstance(result, Mapping) and "actions" in result:
            payload: dict[str, Any] = dict(result)
            payload.setdefault("latency_ms", latency_ms)
            payload.setdefault("actions_batch", [payload["actions"]])
            payload.setdefault("timings_ms", {"server_infer_total": latency_ms})
            payload.setdefault(
                "batch_profile", {"batch_size": 1, "session_capacity": 1}
            )
        else:
            payload = {"actions": result, "latency_ms": latency_ms}

        return self._reply(frame, MessageType.INFER_RESULT, payload)

    async def _handle_trial_end(self, frame: Frame) -> Frame:
        hook = getattr(self.model, "on_trial_end", None)
        hook_result = (
            await self._call_model_method(hook, dict(frame.payload))
            if callable(hook)
            else None
        )
        return self._reply(frame, MessageType.TRIAL_END_ACK, _ok_payload(hook_result))
