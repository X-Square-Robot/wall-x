import asyncio
import http
import logging
import time
import uuid
from contextlib import suppress
from typing import Any, Dict, List

import msgpack
import msgpack_numpy
import numpy as np
import websockets.asyncio.server as _server
import websockets.frames

from wall_x.inference.oss10.protocol import (
    RequestError,
    correlation_id,
    public_request,
)

logger = logging.getLogger(__name__)


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 32195
MAX_REQUEST_BYTES = 32 * 1024 * 1024


def _decode_numeric(obj):
    """Accept numeric msgpack-numpy values only, without global codec patches."""
    if b"nd" not in obj:
        return obj
    dtype = np.dtype(obj[b"type"])
    if obj.get(b"kind") or dtype.kind not in "buif":
        raise ValueError("Unsupported array type")
    return msgpack_numpy.decode(obj)


def _encode(value):
    return msgpack.packb(value, default=msgpack_numpy.encode, use_bin_type=True)


class BasePolicy:
    """Base class for policies that can be served."""

    def infer(self, obs: Dict) -> Dict:
        """Infer actions from observations."""
        raise NotImplementedError

    def infer_batch(self, obs_list: List[Dict]) -> List[Dict]:
        """Batch inference. Default implementation calls infer() per sample."""
        return [self.infer(obs) for obs in obs_list]

    def reset(self) -> None:
        """Reset the policy to its initial state."""
        pass

    @property
    def metadata(self) -> Dict[str, Any]:
        """Return metadata about the policy."""
        return {}


class WebsocketPolicyServer:
    """Serves a policy using the websocket protocol.

    Implements a websocket server that:
    1. Sends policy metadata on connection
    2. Receives observations
    3. Returns predicted actions (single or batched)
    4. Tracks timing information

    When batching parameters are provided, dynamic batching is enabled:
    requests from multiple clients are queued and processed in batches.
    """

    def __init__(
        self,
        policy: BasePolicy,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        metadata: Dict | None = None,
        # Dynamic batching parameters (None = disabled)
        max_batch_size: int | None = None,
        max_wait_time_ms: float | None = None,
        max_queue_size: int = 100,
        timeout_ms: float = 30000,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        self._form2 = (
            self._metadata.get("api_schema") == "public_v2"
            and "response_profile" in self._metadata
        )

        # Dynamic batching
        self._scheduler = None
        if max_batch_size is not None:
            from .scheduler import RequestScheduler

            self._scheduler = RequestScheduler(
                policy=policy,
                max_batch_size=max_batch_size,
                max_wait_time_ms=(
                    max_wait_time_ms if max_wait_time_ms is not None else 0
                ),
                max_queue_size=max_queue_size,
                timeout_ms=timeout_ms,
            )

        logging.getLogger("websockets.server").setLevel(logging.INFO)

    @property
    def batching_enabled(self) -> bool:
        return self._scheduler is not None

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        # Start the scheduler if batching is enabled
        if self._scheduler is not None:
            await self._scheduler.start()

        try:
            async with _server.serve(
                self._handler,
                self._host,
                self._port,
                compression=None,
                max_size=12 * 1024**2 if self._form2 else MAX_REQUEST_BYTES,
                ping_interval=None,
                ping_timeout=None,
                process_request=_health_check,
            ) as server:
                mode_str = "batched" if self.batching_enabled else "single"
                logger.info(
                    f"Server started on {self._host}:{self._port} (mode={mode_str})"
                )
                await server.serve_forever()
        finally:
            if self._scheduler is not None:
                await self._scheduler.stop()

    async def _handler(self, websocket: _server.ServerConnection):
        logger.info(f"Connection from {websocket.remote_address} opened")

        # Send metadata to client
        await websocket.send(_encode(self._metadata))

        prev_total_time = None
        while True:
            public = False
            request_id = uuid.uuid4().hex[:12]
            try:
                frame = await websocket.recv()
                start_time = time.monotonic()
                try:
                    if not isinstance(frame, bytes):
                        raise ValueError("Expected binary frame")
                    obs = msgpack.unpackb(frame, raw=False, object_hook=_decode_numeric)
                    if not isinstance(obs, dict):
                        raise ValueError("Expected observation map")
                except (
                    ValueError,
                    TypeError,
                    KeyError,
                    OverflowError,
                    msgpack.UnpackException,
                ):
                    logger.warning("Invalid observation request_id=%s", request_id)
                    await _reject(websocket, request_id, "invalid_request", 1007)
                    return

                public = self._form2 and public_request(obs)
                if public:
                    supplied = correlation_id(obs)
                    if supplied is not None:
                        request_id = supplied
                    logger.info("Form 2 request_id=%s", request_id)
                infer_time = time.monotonic()

                if self._scheduler is not None:
                    # Dynamic batching path
                    action = await self._scheduler.add_request(obs)
                else:
                    # Single inference path
                    action = await asyncio.to_thread(self._policy.infer, obs)

                infer_time = time.monotonic() - infer_time

                action["server_timing"] = {
                    "infer_ms": infer_time * 1000,
                }
                if prev_total_time is not None:
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000

                await websocket.send(_encode(action))
                prev_total_time = time.monotonic() - start_time
                logger.info(
                    "Inference completed request_id=%s infer_ms=%.1f",
                    request_id,
                    infer_time * 1000,
                )

            except websockets.ConnectionClosed:
                logger.info(f"Connection from {websocket.remote_address} closed")
                break
            except Exception as exc:
                if public:
                    recoverable = isinstance(exc, RequestError)
                    if recoverable:
                        code, message = exc.code, str(exc)
                        detail = exc.__cause__
                        if detail is not None:
                            logger.warning(
                                "Rejected request_id=%s code=%s detail=%s",
                                request_id,
                                code,
                                detail,
                            )
                        else:
                            logger.warning(
                                "Rejected request_id=%s code=%s reason=%s",
                                request_id,
                                code,
                                message,
                            )
                    else:
                        logger.exception("Inference failed request_id=%s", request_id)
                        code, message = "internal_error", "Inference failed"
                    with suppress(websockets.ConnectionClosed):
                        await websocket.send(
                            _encode(
                                dict(
                                    request_id=request_id,
                                    error=dict(
                                        code=code, message=message, retryable=False
                                    ),
                                )
                            )
                        )
                        if recoverable:
                            continue
                        await websocket.close(code=1011, reason="internal_error")
                    return
                logger.exception("Inference failed request_id=%s", request_id)
                await _reject(websocket, request_id, "inference_failed", 1011)
                return


async def _reject(websocket, request_id, error, code):
    # Older clients distinguish text errors from binary action frames.
    message = f"{error} request_id={request_id}"
    with suppress(websockets.ConnectionClosed):
        await websocket.send(message)
        await websocket.close(code=code, reason=message)


def _health_check(
    connection: _server.ServerConnection, request: _server.Request
) -> _server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    if request.path == "/v2/health/ready":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None
