"""Optional RTC tracks. Only explicitly selected RTP timestamps become Live media."""

import asyncio
import io
import json
import wave
from collections import deque

from aiortc import MediaStreamError
from av import AudioResampler


def _encode(kind, frames):
    output = io.BytesIO()
    if kind == "video":
        frames[0].to_image().save(output, "PNG", compress_level=1)
        return "image/png", output.getvalue()
    resampler = AudioResampler(format="s16", layout="mono", rate=16000)
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        for frame in (*frames, None):
            for block in resampler.resample(frame):
                wav.writeframes(bytes(block.planes[0])[: block.samples * 2])
    return "audio/wav", output.getvalue()


def _pack(msg, mime, data):
    for i in range(0, len(data), 65536):
        header = json.dumps(
            dict(
                type="media.put",
                media_id=msg["media_id"],
                window=msg["window"],
                offset=i,
                total_bytes=len(data),
                mime_type=mime,
            )
        ).encode()
        yield len(header).to_bytes(4, "big") + header + data[i : i + 65536]


class Tracks:
    """Short per-connection buffer. Never substitute a nearby picture or conceal missing audio."""

    def __init__(self):
        self.rings = {}
        self.changed = asyncio.Event()
        self.tasks = []
        self.window = None
        self.blocks = iter(())

    def attach(self, receiver):
        kind = receiver.track.kind
        # aiortc normalizes PTS to the first RTP timestamp. Fail negotiation
        # closed if the installed version cannot recover the sender's clock.
        clock = getattr(receiver, "_RTCRtpReceiver__timestamp_mapper", None)
        if not hasattr(clock, "_origin"):
            raise ValueError("RTC timestamp mapping unsupported")
        self.rings[kind] = deque(maxlen=8 if kind == "video" else 115)
        self.tasks.append(asyncio.create_task(self.collect(receiver.track, clock)))

    async def close(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def collect(self, track, clock):
        try:
            while True:
                frame = await track.recv()
                if clock._origin is None or frame.pts is None:
                    continue
                if track.kind == "video":
                    if frame.width * frame.height > 1920 * 1080 or frame.time_base.denominator != 90000:
                        continue
                elif frame.sample_rate != 48000 or frame.samples != 960:
                    continue
                timestamp = (clock._origin + frame.pts) % 2**32
                self.rings[track.kind].append((timestamp, frame))
                self.changed.set()
        except MediaStreamError:
            pass

    def activate(self, window):
        if self.window is not None:
            if window <= self.window:
                return
            for ring in self.rings.values():
                ring.clear()
        self.window = window

    async def select(self, kind, timestamp, samples):
        while True:
            frames = dict(self.rings[kind])
            selected = [frames.get((timestamp + i) % 2**32) for i in range(0, samples, 960)]
            if all(f is not None for f in selected):
                return selected
            self.changed.clear()
            await self.changed.wait()

    async def bind(self, packet, send):
        if self.window is None or not isinstance(packet, str) or len(packet) > 4096:
            return False
        try:
            msg = json.loads(packet)
        except (ValueError, RecursionError):
            return False
        if not isinstance(msg, dict) or msg.get("type") != "track.bind":
            return False
        kind = msg.get("kind")
        timestamp = msg.get("rtp_timestamp")
        samples = msg.get("samples") if kind == "audio" else 960
        key = msg.get("media_id")
        if (
            not isinstance(key, str)
            or not 1 <= len(key) <= 256
            or not isinstance(kind, str)
            or kind not in self.rings
            or type(timestamp) is not int
            or not 0 <= timestamp < 2**32
            or type(samples) is not int
            or not 960 <= samples <= 96000
            or samples % 960
            or type(msg.get("window")) is not int
            or msg["window"] != self.window
        ):
            await send(
                dict(type="error", code="invalid_track_binding", message="invalid track binding", retryable=False)
            )
            return True
        try:
            frames = await asyncio.wait_for(self.select(kind, timestamp, samples), 0.3)
            mime, data = await asyncio.to_thread(_encode, kind, frames)
        except (asyncio.TimeoutError, ValueError, OSError):
            await send(
                dict(
                    type="media.missing",
                    window=msg["window"],
                    media_ids=[key],
                    code="missing_media",
                    message="selected RTP unavailable",
                    retryable=True,
                )
            )
        else:
            self.blocks = _pack(msg, mime, data)
        return True
