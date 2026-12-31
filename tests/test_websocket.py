"""Run the public transport on loopback without loading a model."""

import asyncio
import re

import msgpack
import msgpack_numpy
import numpy as np
import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError

from wall_x._vendor.harrix.serving import websocket_policy_server as serving


class Echo:
    def infer(self, obs):
        if "fail" in obs:
            raise RuntimeError("private server detail")
        return {"action": obs["state"]}


def test_transport_success_and_sanitized_errors(caplog):
    async def exercise():
        server = serving.WebsocketPolicyServer(Echo(), metadata={"model": "echo"})
        async with serve(
            server._handler, "127.0.0.1", 0, max_size=serving.MAX_REQUEST_BYTES
        ) as listener:
            uri = "ws://127.0.0.1:" + str(listener.sockets[0].getsockname()[1])
            for frame, error, code in (
                (bytes([193]), "invalid_request", 1007),
                (msgpack.packb([1]), "invalid_request", 1007),
                (msgpack.packb({"fail": True}), "inference_failed", 1011),
            ):
                async with connect(uri) as client:
                    assert msgpack.unpackb(await client.recv()) == {"model": "echo"}
                    await client.send(frame)
                    message = await client.recv()
                    assert re.fullmatch(error + r" request_id=[0-9a-f]{12}", message)
                    assert message.split("=")[1] in caplog.text
                    with pytest.raises(ConnectionClosedError) as exc:
                        await client.recv()
                    assert exc.value.rcvd.code == code
                    assert exc.value.rcvd.reason == message
            async with connect(uri) as client:
                await client.recv()
                state = np.arange(14, dtype=np.float32)
                for i in range(2):
                    await client.send(
                        msgpack.packb({"state": state}, default=msgpack_numpy.encode)
                    )
                    result = msgpack.unpackb(
                        await client.recv(), object_hook=msgpack_numpy.decode
                    )
                    np.testing.assert_array_equal(result["action"], state)
                    assert result["server_timing"]["infer_ms"] >= 0
                    assert ("prev_total_ms" in result["server_timing"]) == bool(i)

    asyncio.run(asyncio.wait_for(exercise(), timeout=15))
    assert "private server detail" in caplog.text
