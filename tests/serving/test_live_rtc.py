"""Real ICE, DTLS and SCTP, with a local HTTP transport for signalling."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware

from trio_engine.front import _Keyed
from trio_engine.live_rtc import rtc_routes, shutdown

rtc = pytest.importorskip("aiortc")


async def exercise(run, client_task, *, ordered=True):
    hub = SimpleNamespace(run=run)
    app = Starlette(routes=rtc_routes(hub), middleware=[Middleware(_Keyed, key="local")])
    pc = rtc.RTCPeerConnection(rtc.RTCConfiguration(iceServers=[]))
    channels = [pc.createDataChannel(name, ordered=ordered) for name in ("live.control", "live.media")]
    replies = asyncio.Queue()
    opened = asyncio.Event()
    closed = asyncio.Event()
    channels[0].on("message", replies.put_nowait)
    channels[0].on("close", closed.set)
    for channel in channels:
        channel.on("open", lambda: all(c.readyState == "open" for c in channels) and opened.set())

    try:
        await pc.setLocalDescription(await pc.createOffer())
        desc = pc.localDescription
        body = {"type": desc.type, "sdp": desc.sdp}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            path = "/v1/live/rtc"
            assert (await client.post(path, json=body)).status_code == 401
            client.headers["Authorization"] = "Bearer local"
            assert (await client.post(path, json={})).status_code == 400
            assert (await client.post(path, content=b"x" * 262145)).status_code == 413
            answer = await client.post(path, json=body)
            assert answer.status_code == 200
            await pc.setRemoteDescription(rtc.RTCSessionDescription(**answer.json()))
        if ordered:
            await opened.wait()
        await client_task(*channels, replies, closed)
    finally:
        await pc.close()
        await shutdown(hub)


def test_live_data_channels(monkeypatch):
    monkeypatch.delenv("TRIO_LIVE_ICE_SERVERS", raising=False)
    obj = {"type": "window.rotate", "instructions": "你好!" * 60000}
    encoded = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()
    upload = bytes(range(256)) * 60

    async def run(receive, send):
        first = await receive()
        assert json.loads(first) == {"type": "session.open"}
        await send({"type": "session.ready"})
        assert await receive() == upload
        await send({"type": "media.ready"})
        assert json.loads(await receive()) == obj
        await send(obj)
        await send({"type": "session.closed"})

    async def client(control, media, replies, closed):
        control.send('{"type":"session.open"}')
        assert json.loads(await replies.get()) == {"type": "session.ready"}
        media.send(upload)
        assert json.loads(await replies.get()) == {"type": "media.ready"}
        for i in range(0, len(encoded), 15000):
            control.send(len(encoded).to_bytes(4, "big") + encoded[i : i + 15000])
        result = bytearray()
        while len(result) < len(encoded):
            packet = await replies.get()
            assert int.from_bytes(packet[:4], "big") == len(encoded)
            result.extend(packet[4:])
        assert bytes(result) == encoded
        assert json.loads(await replies.get()) == {"type": "session.closed"}

    asyncio.run(asyncio.wait_for(exercise(run, client), 15))


@pytest.mark.parametrize("fault", ["unordered", "truncated", "mixed"])
def test_live_channel_rejects_invalid_frames(monkeypatch, fault):
    monkeypatch.delenv("TRIO_LIVE_ICE_SERVERS", raising=False)
    received = []

    async def run(receive, send):
        received.append(await receive())

    async def client(control, media, replies, closed):
        if fault == "truncated":
            control.send((20000).to_bytes(4, "big") + b"x")
            control.send("{}")
        elif fault == "mixed":
            media.send('{"type":"input.commit"}')
        await closed.wait()

    asyncio.run(asyncio.wait_for(exercise(run, client, ordered=fault != "unordered"), 15))
    assert all(item is None for item in received)
