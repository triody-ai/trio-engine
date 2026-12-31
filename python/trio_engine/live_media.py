"""Wire objects for a Live Window. Media offsets are byte offsets."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field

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


@dataclass
class Upload:
    mime: str
    size: int
    digest: str | None
    blocks: dict[int, bytes] = field(default_factory=dict)
    received: int = 0
    ready_at: float = 0.0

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

    def available_objects(self):
        free = 1024 - len(self.uploads)
        if self.content_addressed:
            return free
        remaining = MAX_ITEMS - len(self.identities)
        if remaining < 1024:
            remaining -= sum(k not in self.identities for k in self.uploads)
        return min(free, remaining)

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
        obj = self.uploads.get(key)
        if obj is None:
            if key not in self.identities and not self.available_objects():
                raise Fault("media_capacity")
            if size + self.reserved > MAX_MEDIA or len(self.uploads) >= 1024:
                raise Fault("media_capacity")
            obj = self.uploads[key] = Upload(mime, size, digest)
            self.reserved += size
        elif (mime, size, digest) != (obj.mime, obj.size, obj.digest):
            raise Fault("media_conflict")
        end = offset + len(block)
        if key in self.data:
            if self.data[key][offset:end] != block:
                raise Fault("media_conflict")
            return key
        if obj.blocks.get(offset) == block:
            return None
        if len(obj.blocks) >= 4096 or any(offset < pos + len(b) and pos < end for pos, b in obj.blocks.items()):
            raise Fault("media_conflict")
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
            self.changed.clear()
            try:
                await asyncio.wait_for(self.changed.wait(), deadline - asyncio.get_running_loop().time())
            except asyncio.TimeoutError:
                ranges = {k: list(self.uploads[k].missing())[:32] for k in missing if k in self.uploads}
                raise Fault("missing_media", retry=True, media_ids=sorted(missing), ranges=ranges) from None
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
