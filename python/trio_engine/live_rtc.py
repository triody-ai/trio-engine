"""Session transport for POST /v1/live/rtc. The same hub serves /v1/live."""

from __future__ import annotations

import asyncio
import json
import logging
import os

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

log = logging.getLogger(__name__)
CONTROL = "live.control"
MEDIA = "live.media"
MAX_PACKET = 16 * 1024
CONTROL_CHUNK = 15 * 1024
MAX_EVENT = 8 * 1024 * 1024
CONNECT_TIMEOUT = 30
DRAIN_TIMEOUT = 10
MAX_PEERS = 16


class _Control:
    """Each binary control fragment starts with the same full UTF-8 byte count."""

    def __init__(self):
        self.pending = bytearray()
        self.length = 0

    def append(self, packet: str | bytes) -> str | None:
        if isinstance(packet, str):
            if self.pending or len(packet.encode()) > MAX_PACKET:
                raise ValueError("invalid text frame")
            return packet
        n = int.from_bytes(packet[:4], "big")
        if not 4 < len(packet) <= CONTROL_CHUNK + 4 or not MAX_PACKET < n <= MAX_EVENT:
            raise ValueError("invalid control fragment")
        if self.pending and n != self.length:
            raise ValueError("control length changed")
        self.length = n
        self.pending.extend(packet[4:])
        if len(self.pending) > n:
            raise ValueError("excess control data")
        if len(self.pending) == n:
            text = self.pending.decode()
            self.pending.clear()
            return text
        return None


class _Peer:
    """One authenticated offer owns both channels and one hub connection."""

    def __init__(self, pc):
        self.pc = pc
        self.tracks = None
        self.channels = {}
        self.control = _Control()
        self.opened = asyncio.Event()
        self.writable = asyncio.Event()
        self.send_lock = asyncio.Lock()
        self.queue = asyncio.Queue(maxsize=1024)
        self.queued_bytes = 0
        self.closed = False
        self.stopped = asyncio.Event()
        pc.on("datachannel", self.attach)
        pc.on("connectionstatechange", self.state_changed)

    def state_changed(self):
        if self.pc.connectionState in ("failed", "closed"):
            self.disconnect()

    def disconnect(self):
        if self.closed:
            return
        self.closed = True
        self.stopped.set()
        self.opened.set()
        self.writable.set()
        if self.queue.empty():
            self.queue.put_nowait(None)

    def attach(self, channel):
        if (
            channel.label not in (CONTROL, MEDIA)
            or channel.label in self.channels
            or not channel.ordered
            or channel.maxRetransmits is not None
            or channel.maxPacketLifeTime is not None
        ):
            self.disconnect()
            return
        self.channels[channel.label] = channel
        channel.on("close", self.disconnect)
        if channel.label == CONTROL:
            channel.bufferedAmountLowThreshold = 64 * 1024
            channel.on("bufferedamountlow", self.writable.set)

        @channel.on("message")
        def message(packet):
            if self.closed:
                return
            if channel.label == CONTROL:
                try:
                    packet = self.control.append(packet)
                except ValueError:
                    self.disconnect()
                    return
                if packet is None:
                    return
            elif not isinstance(packet, bytes) or not 4 < len(packet) <= MAX_PACKET:
                self.disconnect()
                return
            self.queued_bytes += len(packet.encode()) if isinstance(packet, str) else len(packet)
            if self.queue.full() or self.queued_bytes > 2 * MAX_EVENT:
                self.disconnect()
                return
            self.queue.put_nowait(packet)

        if len(self.channels) == 2:
            self.opened.set()

    async def receive(self):
        while self.tracks and not self.closed:
            block = next(self.tracks.blocks, None)
            if block is not None:
                return block
            packet = await self._read()
            if not await self.tracks.bind(packet, self.send):
                return packet
        return await self._read()

    async def _read(self):
        if self.closed:
            return None
        packet = await self.queue.get()
        if packet is not None:
            self.queued_bytes -= len(packet.encode()) if isinstance(packet, str) else len(packet)
        return packet

    async def send(self, event):
        if self.tracks and event.get("type") in ("session.ready", "window.ready"):
            self.tracks.activate(event.get("window"))
        data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        raw = data.encode()
        n = len(raw)
        if n > MAX_EVENT:
            raise ConnectionError("control event too large")
        async with self.send_lock:
            channel = self.channels[CONTROL]
            for start in range(0, n, CONTROL_CHUNK):
                if channel.bufferedAmount > 256 * 1024:
                    self.writable.clear()
                    await asyncio.wait_for(self.writable.wait(), DRAIN_TIMEOUT)
                if self.closed or channel.readyState != "open":
                    raise ConnectionError("peer closed")
                if n <= MAX_PACKET:
                    channel.send(data)
                    return
                channel.send(n.to_bytes(4, "big") + raw[start : start + CONTROL_CHUNK])

    async def serve(self, hub):
        try:
            await asyncio.wait_for(self.opened.wait(), CONNECT_TIMEOUT)
            if not self.closed:
                await hub.run(self.receive, self.send)
                # send() only enqueues the terminal event. Let the client
                # receive it and close before releasing this transport.
                await asyncio.wait_for(self.stopped.wait(), DRAIN_TIMEOUT)
        except (ConnectionError, asyncio.TimeoutError):
            pass
        finally:
            self.disconnect()
            if self.tracks:
                await self.tracks.close()
            await self.pc.close()


def rtc_routes(hub):
    """Only import the optional WebRTC runtime when an offer arrives."""
    hub.rtc_peers = {}

    async def offer(request: Request):
        try:
            from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
        except ImportError:
            return JSONResponse({"error": "Live WebRTC requires aiortc (trio-engine[mimo])"}, 503)
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > 256 * 1024:
                return JSONResponse({"error": "offer too large"}, 413)
            raw.extend(chunk)
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            body = None
        if (
            not isinstance(body, dict)
            or body.get("type") != "offer"
            or not isinstance(body.get("sdp"), str)
            or "m=application " not in body["sdp"]
        ):
            return JSONResponse({"error": "expected a Live data channel offer"}, 400)
        kinds = body.get("tracks", [])
        if (
            not isinstance(kinds, list)
            or len(kinds) > 2
            or any(k not in ("audio", "video") for k in kinds)
            or len(set(kinds)) != len(kinds)
        ):
            return JSONResponse({"error": "invalid track selection"}, 400)
        if len(hub.rtc_peers) >= MAX_PEERS:
            return JSONResponse({"error": "too many Live peers"}, 503)
        urls = os.getenv("TRIO_LIVE_ICE_SERVERS", "")
        servers = []
        if urls:
            from .rtc import ice_server

            servers = [ice_server(url.strip()) for url in urls.split(",")]
        pc = RTCPeerConnection(RTCConfiguration(iceServers=servers))
        peer = _Peer(pc)
        hub.rtc_peers[peer] = None
        try:
            try:
                await pc.setRemoteDescription(RTCSessionDescription(sdp=body["sdp"], type="offer"))
                if pc.sctp is None or sorted(t.kind for t in pc.getTransceivers()) != sorted(kinds):
                    return JSONResponse({"error": "tracks do not match offer"}, 400)
                if kinds:
                    from .live_tracks import Tracks

                    peer.tracks = Tracks()
                    for transceiver in pc.getTransceivers():
                        transceiver.direction = "recvonly"
                        peer.tracks.attach(transceiver.receiver)
                answer = await pc.createAnswer()
                # Let the offerer initiate once it has installed our answer.
                roles = {line for line in pc.remoteDescription.sdp.splitlines() if line.startswith("a=setup:")}
                if roles == {"a=setup:actpass"}:
                    answer.sdp = answer.sdp.replace("\r\na=setup:active\r\n", "\r\na=setup:passive\r\n")
                await pc.setLocalDescription(answer)
            except (ValueError, AttributeError, AssertionError, IndexError, KeyError, TypeError):
                return JSONResponse({"error": "invalid Live SDP"}, 400)
            if peer.closed:
                return JSONResponse({"error": "peer closed"}, 503)
            task = asyncio.create_task(peer.serve(hub))
            hub.rtc_peers[peer] = task

            def finished(job):
                hub.rtc_peers.pop(peer, None)
                if not job.cancelled() and job.exception():
                    log.warning("Live WebRTC connection stopped: %s", type(job.exception()).__name__)

            task.add_done_callback(finished)
            return JSONResponse(
                {"type": "answer", "sdp": pc.localDescription.sdp, **({"tracks": kinds} if kinds else {})}
            )
        finally:
            if hub.rtc_peers.get(peer) is None:
                hub.rtc_peers.pop(peer, None)
                if peer.tracks:
                    await peer.tracks.close()
                await pc.close()

    return [Route("/v1/live/rtc", offer, methods=["POST"])]


async def shutdown(hub):
    """Close every peer, including offers waiting for a connection."""
    tasks = []
    for peer, task in list(hub.rtc_peers.items()):
        peer.disconnect()
        if task is not None:
            tasks.append(task)
        else:
            tasks.append(peer.pc.close())
    await asyncio.gather(*tasks, return_exceptions=True)
