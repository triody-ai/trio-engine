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


async def exercise(run, client_task, *, ordered=True, tracks=(), setup="actpass"):
    hub = SimpleNamespace(run=run)
    app = Starlette(routes=rtc_routes(hub), middleware=[Middleware(_Keyed, key="local")])
    pc = rtc.RTCPeerConnection(rtc.RTCConfiguration(iceServers=[]))
    for track in tracks:
        pc.addTransceiver(track, direction="sendonly")
    channels = [pc.createDataChannel(name, ordered=ordered) for name in ("live.control", "live.media")]
    replies = asyncio.Queue()
    opened = asyncio.Event()
    closed = asyncio.Event()
    channels[0].on("message", replies.put_nowait)
    channels[0].on("close", closed.set)
    for channel in channels:
        channel.on("open", lambda: all(c.readyState == "open" for c in channels) and opened.set())

    try:
        offer = await pc.createOffer()
        offer.sdp = offer.sdp.replace("a=setup:actpass", f"a=setup:{setup}")
        await pc.setLocalDescription(offer)
        desc = pc.localDescription
        body = {"type": desc.type, "sdp": desc.sdp}
        if tracks:
            body["tracks"] = [track.kind for track in tracks]
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            path = "/v1/live/rtc"
            assert (await client.post(path, json=body)).status_code == 401
            client.headers["Authorization"] = "Bearer local"
            assert (await client.post(path, json={})).status_code == 400
            assert (await client.post(path, content=b"x" * 262145)).status_code == 413
            answer = await client.post(path, json=body)
            assert answer.status_code == 200
            negotiated = answer.json()
            assert negotiated.pop("tracks", []) == body.get("tracks", [])
            roles = [line for line in negotiated["sdp"].splitlines() if line.startswith("a=setup:")]
            expected = "active" if setup == "passive" else "passive"
            assert roles == [f"a=setup:{expected}"] * (1 + len(tracks))
            await pc.setRemoteDescription(rtc.RTCSessionDescription(**negotiated))
        if ordered:
            await opened.wait()
        await client_task(*channels, replies, closed)
    finally:
        await pc.close()
        await shutdown(hub)


@pytest.mark.parametrize("setup", ["actpass", "active", "passive"])
def test_live_data_channels(monkeypatch, setup):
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

    asyncio.run(asyncio.wait_for(exercise(run, client, setup=setup), 15))


def test_idle_peer_closes_when_hub_returns(monkeypatch):
    monkeypatch.delenv("TRIO_LIVE_ICE_SERVERS", raising=False)
    connected = asyncio.Event()

    async def run(receive, send):
        await connected.wait()

    async def client(control, media, replies, closed):
        connected.set()
        await asyncio.wait_for(closed.wait(), 2)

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


@pytest.mark.parametrize("window", [1, 3], ids=["open", "resume_with_replay"])
def test_selected_tracks(monkeypatch, window):
    import io
    import wave

    from aiortc.rtp import RtpPacket

    monkeypatch.delenv("TRIO_LIVE_ICE_SERVERS", raising=False)
    original = RtpPacket.serialize
    timestamps = {}

    def serialize(packet, *args, **kwargs):
        timestamps.setdefault(packet.ssrc, packet.timestamp)
        return original(packet, *args, **kwargs)

    monkeypatch.setattr(RtpPacket, "serialize", serialize)
    sources = [rtc.VideoStreamTrack(), rtc.AudioStreamTrack()]
    ssrc = {}
    original_add = rtc.RTCPeerConnection.addTransceiver

    def add(pc, source, **kwargs):
        transceiver = original_add(pc, source, **kwargs)
        ssrc[source.kind] = transceiver.sender._ssrc
        return transceiver

    monkeypatch.setattr(rtc.RTCPeerConnection, "addTransceiver", add)

    async def run(receive, send):
        await send({"type": "session.ready", "window": window})
        if window == 3:
            await send({"type": "window.ready", "window": 2})
        for kind in ("video", "audio"):
            raw = await receive()
            n = int.from_bytes(raw[:4], "big")
            header = json.loads(raw[4 : 4 + n])
            data = raw[4 + n :]
            assert header["type"] == "media.put" and header["window"] == window
            assert header["media_id"] == kind and header["total_bytes"] == len(data)
            if kind == "video":
                assert data.startswith(b"\x89PNG")
            else:
                with wave.open(io.BytesIO(data)) as wav:
                    assert (wav.getnchannels(), wav.getframerate(), wav.getnframes()) == (1, 16000, 640)
            await send({"type": "media.ready", "media_id": kind})
        await receive()

    async def client(control, media, replies, closed):
        assert json.loads(await replies.get())["type"] == "session.ready"
        if window == 3:
            assert json.loads(await replies.get()) == {"type": "window.ready", "window": 2}
        for kind in ("video", "audio"):
            while ssrc[kind] not in timestamps:
                await asyncio.sleep(0.005)
            msg = dict(
                type="track.bind",
                kind=kind,
                media_id=kind,
                window=window,
                rtp_timestamp=timestamps[ssrc[kind]],
                samples=1920,
            )
            control.send(json.dumps(msg))
            assert json.loads(await replies.get()) == {"type": "media.ready", "media_id": kind}
        msg["rtp_timestamp"] = (msg["rtp_timestamp"] + 1) % 2**32
        control.send(json.dumps(msg))
        assert json.loads(await replies.get())["type"] == "media.missing"
        msg["window"] = 2
        control.send(json.dumps(msg))
        assert json.loads(await replies.get())["code"] == "invalid_track_binding"

    asyncio.run(asyncio.wait_for(exercise(run, client, tracks=sources), 10))


def test_cancel_during_missing_track(monkeypatch):
    monkeypatch.delenv("TRIO_LIVE_ICE_SERVERS", raising=False)
    cancel = json.dumps({"type": "response.cancel", "response_id": "r1", "writer_id": "w1"})
    commit = json.dumps({"type": "input.commit", "commit_id": "c1"})
    rotate = json.dumps({"type": "window.rotate", "window": 2})
    received = []

    async def run(receive, send):
        await send({"type": "session.ready", "window": 1})
        received.append(await receive())
        await send({"type": "response.done", "outcome": "cancelled"})
        received.extend([await receive(), await receive()])
        await send({"type": "window.ready", "window": 2})

    async def client(control, media, replies, closed):
        assert json.loads(await replies.get())["type"] == "session.ready"
        for media_id in ("a", "b"):
            control.send(
                json.dumps(dict(type="track.bind", kind="video", media_id=media_id, window=1, rtp_timestamp=17))
            )
        control.send(commit)
        control.send(cancel)
        control.send(rotate)
        assert json.loads(await replies.get()) == {"type": "response.done", "outcome": "cancelled"}
        for media_id in ("a", "b"):
            event = json.loads(await replies.get())
            assert event["type"] == "media.missing" and event["media_ids"] == [media_id]
        assert json.loads(await replies.get()) == {"type": "window.ready", "window": 2}

    asyncio.run(asyncio.wait_for(exercise(run, client, tracks=[rtc.VideoStreamTrack()]), 10))
    assert received == [cancel, commit, rotate]


@pytest.mark.parametrize("limit", ["packets", "bytes"])
def test_pending_track_honors_backpressure(monkeypatch, limit):
    from trio_engine import live_rtc
    from trio_engine.live_tracks import Tracks

    monkeypatch.delenv("TRIO_LIVE_ICE_SERVERS", raising=False)
    if limit == "packets":
        monkeypatch.setattr(live_rtc, "MAX_PACKETS", 3)
    else:
        monkeypatch.setattr(live_rtc, "MAX_EVENT", 256)
    started = asyncio.Event()
    finished = asyncio.Event()
    received = []

    async def select(*args):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            finished.set()

    monkeypatch.setattr(Tracks, "select", select)

    async def run(receive, send):
        await send({"type": "session.ready", "window": 1})
        received.append(await receive())

    async def client(control, media, replies, closed):
        await replies.get()
        bind = dict(type="track.bind", kind="video", media_id="absent", window=1, rtp_timestamp=17)
        control.send(json.dumps(bind))
        await started.wait()
        for _ in range(4):
            control.send(json.dumps({**bind, "media_id": "x" * 50}))
        await closed.wait()
        await finished.wait()

    asyncio.run(asyncio.wait_for(exercise(run, client, tracks=[rtc.VideoStreamTrack()]), 10))
    assert received == [None]
