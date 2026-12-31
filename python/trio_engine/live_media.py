"""Wire objects for a Live Window. Media offsets are byte offsets."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import zlib
from dataclasses import dataclass, field

JPEG_DEFLATE = "jpeg_deflate_v1"
JPEG_LIMIT = 256 << 10
JPEG_SLICE = 12 << 10
MAX_HEADER = 4096
MAX_BLOCK = 65536
MAX_OBJECT = 8 << 20
MAX_MEDIA = 128 << 20
MAX_CONTROL = 2 << 20
MAX_ITEMS = 8192
MIME = {"image/jpeg": "image", "image/png": "image", "audio/wav": "audio"}


class Fault(ValueError):
    def __init__(self, code, *, retry=False, **fields):
        self.data = {"code": code, "message": code.replace("_", " "), "retryable": retry, **fields}
        super().__init__(code)


def integer(n, low=0, high=2**53 - 1):
    if type(n) is not int or not low <= n <= high:
        raise Fault("invalid_integer")
    return n


def identifier(s):
    if not isinstance(s, str) or not s or len(s) > 256:
        raise Fault("invalid_id")
    return s


def parse(packet):
    binary = isinstance(packet, bytes)
    if binary:
        length = integer(int.from_bytes(packet[:4], "big"), 2, MAX_HEADER)
        data, block = packet[4 : 4 + length].decode(), packet[4 + length :]
        integer(len(block), 1, MAX_BLOCK)
    else:
        if not isinstance(packet, str) or len(packet.encode()) > MAX_CONTROL:
            raise Fault("invalid_control")
        data, block = packet, None
    msg = json.loads(data)
    if not isinstance(msg, dict) or (msg.get("type") == "media.put") != binary:
        raise Fault("invalid_message")
    return msg, block


def items_by_seq(items, history=False):
    if not isinstance(items, list) or len(items) > MAX_ITEMS:
        raise Fault("invalid_items")
    roles = ("user", "developer", "tool", "assistant") if history else ("user", "developer", "tool")
    result = {}
    for item in items:
        if not isinstance(item, dict) or item.get("role") not in roles:
            raise Fault("invalid_role")
        seq = integer(item.get("seq"), 1, MAX_ITEMS)
        parts = item.get("parts")
        if not isinstance(parts, list) or not parts:
            raise Fault("invalid_parts")
        for part in parts:
            if not isinstance(part, dict):
                raise Fault("invalid_part")
            kind = part.get("type")
            if kind in ("image", "audio"):
                identifier(part.get("media_id"))
            elif kind == "tool_result":
                identifier(part.get("action_id"))
                identifier(part.get("status"))
                if not isinstance(part.get("text", ""), str):
                    raise Fault("invalid_part")
                if item["role"] != "tool":
                    raise Fault("invalid_role")
            elif kind != "text" or not isinstance(part.get("text"), str):
                raise Fault("invalid_part")
        if seq in result:
            raise Fault("duplicate_seq")
        result[seq] = item
    return result


def restore_jpeg(base: bytes, payload: bytes, size: int) -> bytes | None:
    """Decode a single packet of length-prefixed raw DEFLATE streams."""
    parts = []
    pos = 0
    for i in range(0, size, JPEG_SLICE):
        end = i + JPEG_SLICE + 2048
        count = int.from_bytes(payload[pos : pos + 2], "big")
        pos += 2
        if not count or pos + count > len(payload):
            return None
        want = min(size - i, JPEG_SLICE)
        try:
            inflater = zlib.decompressobj(-15, zdict=base[max(0, end - 32768) : end])
            data = inflater.decompress(payload[pos : pos + count], want + 1)
        except zlib.error:
            return None
        if len(data) != want or not inflater.eof or inflater.unused_data or inflater.unconsumed_tail:
            return None
        pos += count
        parts.append(data)
    return b"".join(parts) if pos == len(payload) else None


@dataclass
class Upload:
    mime: str
    size: int
    digest: str | None
    blocks: dict[int, bytes] = field(default_factory=dict)
    received: int = 0
    ready_at: float = 0.0
    jpeg_scope: tuple[object, str] | None = None

    def missing(self):
        start = 0
        for pos, chunk in sorted(self.blocks.items()):
            if pos > start:
                yield [start, pos]
            start = pos + len(chunk)
        if start < self.size:
            yield [start, self.size]


class Media:
    def __init__(self, *, content_addressed=False):
        self.uploads: dict[str, Upload] = {}
        self.data: dict[str, bytes] = {}
        self.changed = asyncio.Event()
        self.reserved = 0
        self.identities = {}
        self.content_addressed = content_addressed
        self.jpeg_writer = None
        self.jpeg_base = None
        self.repair = None

    def available_objects(self):
        free = 1024 - len(self.uploads)
        if self.content_addressed:
            return free
        remaining = MAX_ITEMS - len(self.identities)
        if remaining < 1024:
            remaining -= sum(k not in self.identities for k in self.uploads)
        return min(free, remaining)

    def bind_writer(self, negotiated):
        # Allocate a fresh scope even when a resume keeps all media IDs.
        self.jpeg_writer = object() if negotiated else None
        self.jpeg_base = None
        self.repair = None

    def applied(self, items):
        if self.jpeg_writer is None:
            return
        images = [p["media_id"] for item in items for p in item["parts"] if p["type"] == "image"]
        if images:
            self.jpeg_base = images[0] if len(images) == 1 else None

    def put(self, header, block):
        key = identifier(header.get("media_id"))
        mime = header.get("mime_type")
        if not isinstance(mime, str) or mime not in MIME:
            raise Fault("unsupported_media")
        size = integer(header.get("total_bytes"), 1, MAX_OBJECT)
        offset = integer(header.get("offset"), 0, size - len(block))
        digest = header.get("sha256")
        if digest is not None and (not isinstance(digest, str) or len(digest) != 64):
            raise Fault("invalid_digest")
        track = self.content_addressed and ":track:" in key
        if track:
            source, _, suffix = key.partition(":track:")
            if source != str(header.get("window")) or not suffix:
                raise Fault("stale_window")
        scope = None
        if self.jpeg_writer is not None and "jpeg_scope" in header and mime == "image/jpeg" and size <= JPEG_LIMIT:
            scope = (self.jpeg_writer, identifier(header["jpeg_scope"]))
        encoded = "encoding" in header
        if encoded and (header["encoding"] != JPEG_DEFLATE or not scope or not digest or offset or len(block) >= size):
            raise Fault("invalid_media_encoding")
        obj = self.uploads.get(key)
        if obj is None:
            if key not in self.identities and not self.available_objects():
                raise Fault("media_capacity")
            if size + self.reserved > MAX_MEDIA or len(self.uploads) >= 1024:
                raise Fault("media_capacity")
        elif (mime, size, digest) != (obj.mime, obj.size, obj.digest):
            raise Fault("media_conflict")
        if encoded:
            if key in self.data:
                return key
            base = self.uploads.get(self.jpeg_base)
            raw = None
            if base and base.jpeg_scope == scope and base.digest and base.digest == header.get("base_sha256"):
                raw = restore_jpeg(self.data[self.jpeg_base], block, size)
            if raw is None or hashlib.sha256(raw).hexdigest() != digest:
                # A failed packet never reserves the ID, size or digest. Wake
                # a pending commit for full repair even if control arrived first.
                self.repair = key
                self.changed.set()
                return None
            block = raw
        if obj is None:
            obj = self.uploads[key] = Upload(mime, size, digest, jpeg_scope=scope)
            self.reserved += size
        if self.repair == key:
            self.repair = None
        end = offset + len(block)
        if key in self.data:
            if self.data[key][offset:end] != block:
                raise Fault("media_conflict")
            return key
        if obj.blocks.get(offset) == block:
            return None
        if len(obj.blocks) >= 4096 or any(offset < pos + len(b) and pos < end for pos, b in obj.blocks.items()):
            raise Fault("media_conflict")
        if obj.jpeg_scope != scope:
            obj.jpeg_scope = None
        obj.blocks[offset] = block
        obj.received += len(block)
        if obj.received < size:
            return None
        raw = b"".join(obj.blocks[pos] for pos in sorted(obj.blocks))
        fingerprint = hashlib.sha256(raw).hexdigest()
        prior = self.identities.get(key)
        if (
            (digest and digest != fingerprint)
            or (prior and prior != (mime, fingerprint))
            or (self.content_addressed and not track and key != f"{mime}:{fingerprint}")
        ):
            del self.uploads[key]
            self.reserved -= size
            if digest and digest != fingerprint:
                raise Fault("digest_mismatch")
            raise Fault("media_conflict")
        if not self.content_addressed:
            self.identities[key] = (mime, fingerprint)
        obj.ready_at = time.monotonic()
        self.data[key] = raw
        obj.blocks.clear()
        self.changed.set()
        return key

    async def wait(self, items, rebind=None, timeout=1.0):
        ids = {p["media_id"] for item in items for p in item["parts"] if p["type"] in ("image", "audio")}
        if rebind is not None:
            if not ids.issubset(rebind):
                raise Fault("unbound_media")
            ids = rebind
        deadline = asyncio.get_running_loop().time() + timeout
        while missing := ids.difference(self.data):
            if self.repair in missing:
                self.repair = None
                break
            self.changed.clear()
            try:
                await asyncio.wait_for(self.changed.wait(), deadline - asyncio.get_running_loop().time())
            except asyncio.TimeoutError:
                break
        if missing:
            ranges = {k: list(self.uploads[k].missing())[:32] for k in missing if k in self.uploads}
            raise Fault("missing_media", retry=True, media_ids=sorted(missing), ranges=ranges)
        for item in items:
            for part in item["parts"]:
                if part["type"] in ("image", "audio") and MIME[self.uploads[part["media_id"]].mime] != part["type"]:
                    raise Fault("media_kind")
        ready_at = max((self.uploads[k].ready_at for k in ids), default=0.0)
        if rebind is None:
            return self, ready_at
        new = Media(content_addressed=self.content_addressed)
        new.identities = self.identities
        for k in rebind:
            new.data[k], new.uploads[k] = self.data[k], self.uploads[k]
            new.reserved += len(new.data[k])
        return new, ready_at
