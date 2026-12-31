"""Live 0.1. Session state outlives the transport and any resident KV."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import secrets
import time
from collections import deque
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from itertools import chain

from starlette.websockets import WebSocketDisconnect, WebSocketState

from .live_media import (
    JPEG_DEFLATE,
    MAX_BLOCK,
    MAX_CONTROL,
    MAX_HEADER,
    MAX_ITEMS,
    MAX_MEDIA,
    MAX_OBJECT,
    Fault,
    Media,
    identifier,
    integer,
    items_by_seq,
    parse,
)
from .mimo_live_input import LivePrompt, Speech
from .models.mimo_input import MODEL

log = logging.getLogger(__name__)
VERSION = "0.1"
CAPS = ("text", "image", "audio", "tool", "first_eos", "resume", "window", "flow")
PIPELINE = 8
ROTATION_RESERVE = 8
REPLAY = 8192
TTL = 300
POLICIES = ("none", "auto", "required")


def fingerprint(msg):
    body = {k: v for k, v in msg.items() if k not in ("writer_id", "session_id")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).digest()


def usage(stats, positions):
    counts = {k: v for k, v in stats.items() if k not in ("generated_token_ids", "finish_reason", "first_eos_id")}
    counts.setdefault("prompt_tokens", positions)
    counts.setdefault("generated_tokens", 0)
    if "cached_tokens" in counts:
        counts["fresh_positions"] = counts["prompt_tokens"] - counts["cached_tokens"]
    return counts


@dataclass
class Submission:
    key: str
    digest: bytes
    policy: str
    submitted: float = field(default_factory=time.monotonic)
    terminal: dict | None = None
    response: str | None = None
    cancelling: bool = False
    pinned: bool = False


class Writer:
    def __init__(self):
        self.id = secrets.token_hex(16)
        self.events = asyncio.Queue(REPLAY + 64)

    def offer(self, event):
        if self.events.full():
            # A slow consumer must resume from its last durable event.
            self.stop()
        else:
            self.events.put_nowait(event)

    def stop(self):
        while not self.events.empty():
            self.events.get_nowait()
        self.events.put_nowait(None)


class Session:
    def __init__(self, hub, msg):
        self.hub, self.live = hub, hub.live
        if msg.get("version") != VERSION or msg.get("model", MODEL) != MODEL:
            raise Fault("unsupported_session")
        required = msg.get("required", [])
        if not isinstance(required, list) or not all(isinstance(x, str) for x in required):
            raise Fault("invalid_capabilities")
        optional = msg.get("optional", [])
        if not isinstance(optional, list) or not all(isinstance(x, str) for x in optional):
            raise Fault("invalid_capabilities")
        self.capabilities = CAPS + tuple(
            cap for cap in ("audio_lookback", "window_retention") if cap in required + optional
        )
        self.window_retention = "window_retention" in self.capabilities
        if hub.jpeg_deflate and JPEG_DEFLATE in required + optional:
            self.capabilities += (JPEG_DEFLATE,)
        if missing := set(required).difference(self.capabilities):
            raise Fault("missing_capabilities", missing=sorted(missing))
        self.id, self.token = secrets.token_hex(16), secrets.token_hex(32)
        self.owner = ("live", self.id)
        self.writer = None
        self.expiry = None
        self.policy = msg.get("policy", "auto")
        if self.policy not in POLICIES:
            raise Fault("invalid_policy")
        self.limit = integer(msg.get("max_tokens", min(512, self.live.context - 1)), 1, self.live.context - 1)
        self.instructions = msg.get("instructions", "")
        if not isinstance(self.instructions, str):
            raise Fault("invalid_instructions")
        self.history = self.new_prompt(self.instructions)
        self.used = self.live.count(self.history.prompt)
        if self.used >= self.live.context:
            raise Fault("context_exhausted")
        self.window = 1
        self.needs_rotation = False
        self.version = self.event_id = self.committed = self.accepted = self.applied = 0
        self.log = deque(maxlen=REPLAY)
        self.submissions = {}
        self.retry_digests = {}
        self.previous_submissions = {}
        self.previous_digests = {}
        self.media = Media(content_addressed=self.window_retention)
        self.staged = {}
        self.staged_bytes = 0
        self.pending = deque()
        self.task = self.generation = None
        self.current = None

    def new_prompt(self, instructions):
        speech = Speech() if "audio_lookback" in self.capabilities else None
        return LivePrompt(self.live.tokenizer, instructions, speech=speech)

    @property
    def revision(self):
        return f"r{self.version}"

    def progress(self):
        return dict(
            accepted_seq=self.accepted,
            committed_seq=self.committed,
            applied_seq=self.applied,
            revision=self.revision,
            needs_rotation=self.needs_rotation,
            context_capacity=self.live.context,
            context_used=self.used,
        )

    def lookup(self, key):
        return self.submissions.get(key) or self.previous_submissions.get(key)

    def attach(self, writer, msg, *, resume):
        cursor = 0
        if resume:
            token = msg.get("resume_token")
            if not isinstance(token, str) or not secrets.compare_digest(token.encode(), self.token.encode()):
                raise Fault("recovery_required")
            cursor = integer(msg.get("event_id"), 0, self.event_id)
            if "revision" in msg:
                # A client can have saved an older cursor immediately before
                # persisting the matching terminal revision. Resume from the
                # cursor and return our authoritative revision in either case.
                revision = msg["revision"]
                if (
                    not isinstance(revision, str)
                    or not revision.startswith("r")
                    or not revision[1:].isascii()
                    or not revision[1:].isdigit()
                    or len(revision) > 16
                    or int(revision[1:]) > self.version
                    or (cursor == self.event_id and revision != self.revision)
                ):
                    raise Fault("revision_conflict", revision=self.revision)
            if cursor < self.event_id - len(self.log):
                raise Fault("recovery_required")
        ids = msg.get("commit_ids", [])
        if not isinstance(ids, list) or len(ids) > 256:
            raise Fault("invalid_commit_ids")
        settled = [
            k for k in ids if (job := self.lookup(identifier(k))) and job.terminal and job.terminal["type"] != "error"
        ]
        if self.writer:
            self.writer.stop()
        if self.expiry:
            self.expiry.cancel()
            self.expiry = None
        self.writer = writer
        self.media.bind_writer(JPEG_DEFLATE in self.capabilities)
        self.send(
            "session.ready",
            version=VERSION,
            model=MODEL,
            model_revision=getattr(self.live, "revision", None),
            limits=dict(
                max_control_bytes=MAX_CONTROL,
                max_media_bytes=MAX_MEDIA,
                max_object_bytes=MAX_OBJECT,
                chunk_bytes=MAX_BLOCK,
                max_header_bytes=MAX_HEADER,
                max_batches=PIPELINE,
                max_tokens=self.limit,
                max_objects=1024,
                max_events=REPLAY,
                max_commits=MAX_ITEMS,
                max_items=MAX_ITEMS,
            ),
            capabilities=self.capabilities,
            resume_token=self.token,
            resume_ttl_ms=TTL * 1000,
            pending_commit_ids=[job.key for job, _ in self.pending],
            settled_commit_ids=settled,
            last_event_id=self.event_id,
            executor=getattr(self.live.worker, "backend", "unknown"),
            recovery="resident" if getattr(self.live.worker, "owner", None) == self.owner else "history",
            **self.progress(),
        )
        for record in self.log:
            if record["event_id"] > cursor:
                writer.offer(dict(record, writer_id=writer.id))
        self.flow()

    def send(self, event_type, *, record=False, **fields):
        event = dict(type=event_type, session_id=self.id, window=self.window, **fields)
        if record:
            self.event_id += 1
            event["event_id"] = self.event_id
            self.log.append(event)
        if self.writer:
            self.writer.offer(dict(event, writer_id=self.writer.id))
        return event

    def commit_slots(self, rotate=False):
        reserve = ROTATION_RESERVE if rotate and self.window_retention else 0
        return max(0, MAX_ITEMS + reserve - len(self.submissions) - len(self.retry_digests))

    def flow(self):
        rotations = self.commit_slots(rotate=True)
        self.send(
            "flow.update",
            available_bytes=MAX_MEDIA - self.media.reserved,
            available_objects=self.media.available_objects(),
            available_commits=self.commit_slots(),
            available_rotations=rotations,
            retention="window",
            available_batches=min(PIPELINE - len(self.pending), rotations),
            context_remaining=max(0, self.live.context - self.used),
            **self.progress(),
        )

    def reject(self, fault, key=None):
        kind = "media.missing" if fault.data["code"] == "missing_media" else "error"
        return self.send(
            kind,
            commit_id=key,
            scope="commit" if key else "session",
            committed_seq=self.committed,
            revision=self.revision,
            **fault.data,
        )

    def stage(self, items, key=None):
        for seq, item in items.items():
            if seq <= self.committed or (seq in self.staged and self.staged[seq] != item):
                raise Fault("sequence_conflict")
        extra = sum(len(json.dumps(item)) for seq, item in items.items() if seq not in self.staged)
        if self.staged_bytes + extra > MAX_CONTROL * 8:
            raise Fault("staging_capacity")
        self.staged_bytes += extra
        self.staged.update(items)
        while self.accepted + 1 in self.staged:
            self.accepted += 1
        if items:
            self.send("input.accepted", record=True, accepted_seq=self.accepted, commit_id=key)

    def receive(self, msg, block):
        if msg.get("writer_id", self.writer.id) != self.writer.id or msg.get("session_id", self.id) != self.id:
            raise Fault("stale_writer")
        kind = msg.get("type")
        if kind == "session.close":
            return False
        if kind == "response.cancel":
            rid = identifier(msg.get("response_id"))
            if self.current and self.current.response == rid and self.generation:
                if not self.current.cancelling:
                    self.current.cancelling = True
                    self.generation.cancel()
                return True
            for job in chain(reversed(self.submissions.values()), reversed(self.previous_submissions.values())):
                if job.response == rid and job.terminal:
                    self.writer.offer(dict(job.terminal, writer_id=self.writer.id))
                    return True
            raise Fault("unknown_response")
        if self.window_retention and "window" not in msg:
            raise Fault("stale_window")
        if kind in ("input.commit", "window.rotate"):
            key = identifier(msg.get("commit_id"))
            digest = fingerprint(msg)
            if self.retry_digests.get(key, self.previous_digests.get(key, digest)) != digest:
                raise Fault("commit_conflict")
            if job := self.lookup(key):
                if job.digest != digest:
                    raise Fault("commit_conflict")
                if job.terminal is not None:
                    self.writer.offer(dict(job.terminal, writer_id=self.writer.id))
                else:
                    self.flow()
                return True
            rotate = kind == "window.rotate"
            if self.window_retention:
                source, _, suffix = key.partition(":")
                if source != str(self.window) or not suffix:
                    raise Fault("stale_window")
            if self.needs_rotation and not rotate:
                raise Fault("recovery_required")
            if integer(msg.get("window", self.window), 1) != self.window + int(rotate):
                raise Fault("stale_window")
            policy = "rotate" if rotate else msg.get("policy", self.policy)
            if not rotate and (
                policy not in POLICIES or msg.get("trigger", "now") != "now" or (policy == "none" and "trigger" in msg)
            ):
                raise Fault("invalid_policy")
            if len(self.pending) >= PIPELINE:
                raise Fault("backpressure", retry=True, retry_after_ms=25)
            if key not in self.retry_digests and not self.commit_slots(rotate):
                raise Fault("history_capacity")
            if self.pending and (
                rotate or self.pending[-1][0].policy != "none" or msg.get("after_commit_id") != self.pending[-1][0].key
            ):
                raise Fault("busy", retry=True)
            if "after_commit_id" in msg and "base_revision" in msg:
                raise Fault("revision_conflict")
            retry = self.retry_digests.pop(key, None)
            job = self.submissions[key] = Submission(key, digest, policy, pinned=retry is not None)
            self.pending.append((job, msg))
            if not self.task:
                self.task = asyncio.create_task(self.drain())
            return True
        if integer(msg.get("window", self.window), 1) != self.window:
            raise Fault("stale_window")
        if kind == "media.put":
            key = self.media.put(msg, block)
            if key:
                self.send("media.ready", media_id=key)
                self.flow()
        elif kind == "input.append":
            if self.pending and self.pending[0][0].policy == "rotate":
                raise Fault("busy", retry=True)
            self.stage(items_by_seq(msg.get("items")))
        else:
            raise Fault("unknown_event")
        return True

    async def drain(self):
        try:
            while self.pending:
                job, msg = self.pending[0]
                self.current = job
                try:
                    await self.execute(job, msg)
                except Fault as e:
                    job.terminal = self.reject(e, job.key)
                    if e.data["retryable"]:
                        self.retry_digests[job.key] = job.digest
                        del self.submissions[job.key]
                except (ValueError, TypeError, KeyError, OverflowError, OSError, IndexError, AttributeError):
                    job.terminal = self.reject(Fault("invalid_input"), job.key)
                except Exception:
                    log.exception("Live submission failed")
                    job.terminal = self.reject(Fault("execution_failed"), job.key)
                if self.window_retention and job.policy == "rotate" and not job.pinned:
                    self.submissions.pop(job.key, None)
                self.pending.popleft()
                self.current = None
                self.flow()
        finally:
            self.task = None

    async def execute(self, job, msg):
        if "after_commit_id" in msg:
            prev = self.submissions.get(identifier(msg["after_commit_id"]))
            if (
                not prev
                or not prev.terminal
                or prev.terminal["type"] != "input.applied"
                or prev.terminal["revision"] != self.revision
            ):
                raise Fault("dependency_failed")
        elif msg.get("base_revision") != self.revision:
            raise Fault("revision_conflict")
        rotate = job.policy == "rotate"
        generate = job.policy not in ("none", "rotate")
        limit = integer(msg.get("max_tokens", self.limit), 1, self.limit)
        through = integer(msg.get("through_seq", 0 if rotate else None), 0, MAX_ITEMS)
        selected = items_by_seq(msg.get("items", []), rotate)
        rebind = None
        if rotate:
            if set(selected) != set(range(1, through + 1)):
                raise Fault("missing_seq")
            if not isinstance(msg.get("media_ids", []), list):
                raise Fault("invalid_media")
            rebind = {identifier(k) for k in msg.get("media_ids", [])}
            instructions = msg.get("instructions", self.instructions)
            if not isinstance(instructions, str):
                raise Fault("invalid_instructions")
            base = self.new_prompt(instructions)
            items = [selected[i] for i in range(1, through + 1)]
        else:
            if (
                through < self.committed
                or (through == self.committed and not generate)
                or any(i > through for i in selected)
            ):
                raise Fault("invalid_boundary")
            self.stage(selected, job.key)
            if through > self.accepted:
                raise Fault("missing_seq", retry=True, expected_seq=self.accepted + 1)
            items = [self.staged[i] for i in range(self.committed + 1, through + 1)]
            base = self.history
        media, last_media = await self.media.wait(items, rebind)
        start = max(job.submitted, last_media)
        timeout = integer(msg.get("max_queue_ms", 30000), 0, 300000)
        prepare = time.monotonic()
        history = await asyncio.to_thread(base.append, items, media.data, generate=generate, history=rotate)
        positions = self.live.count(history.prompt)
        if positions + (limit if generate else 0) > self.live.context:
            raise Fault("context_exhausted")
        if (
            self.live.active >= self.live.sessions
            or getattr(self.live.worker, "active", None)
            or self.live.closing
            or self.live.broken
        ):
            raise Fault("unavailable", retry=True, retry_after_ms=100)
        if 1000 * (time.monotonic() - start) >= timeout:
            raise Fault("deadline_exceeded", retry=True, committed=False)
        job.pinned = True
        self.live.active += 1
        stats = dict(
            prompt_tokens=positions,
            queue_ms=round(1000 * (prepare - start), 3),
            input_prepare_ms=round(1000 * (time.monotonic() - prepare), 3),
            **(history.speech.usage() if history.speech is not None else {}),
        )
        try:
            if not generate:
                if positions:
                    async for _ in self.live.generate(history.prompt, 1, silent=True, owner=self.owner, result=stats):
                        pass
                if rotate:
                    self.instructions = instructions
                    if self.window_retention:
                        self.previous_submissions, self.submissions = self.submissions, {}
                        self.previous_digests, self.retry_digests = self.retry_digests, {}
                    self.window += 1
                    self.needs_rotation = False
                    self.accepted = through
                    self.staged.clear()
                    self.staged_bytes = 0
                    self.media = media
                    self.media.bind_writer(JPEG_DEFLATE in self.capabilities)
            self.history = history
            self.used = positions
            self.version += 1
            self.committed = through
            if not rotate:
                for item in items:
                    self.staged_bytes -= len(json.dumps(self.staged.pop(item["seq"])))
                self.send("input.committed", record=True, commit_id=job.key, **self.progress())
            if not generate:
                self.applied = through
                if not rotate:
                    self.media.applied(items)
                job.terminal = self.send(
                    "window.ready" if rotate else "input.applied",
                    record=True,
                    commit_id=job.key,
                    usage=usage(stats, positions),
                    **self.progress(),
                )
                return
            job.response = secrets.token_hex(12)
            self.send(
                "response.started",
                record=True,
                commit_id=job.key,
                response_id=job.response,
                input_revision=self.revision,
                through_seq=through,
            )
            self.generation = asyncio.create_task(self.generate(job, history, limit, stats, items))
            try:
                await self.generation
            except asyncio.CancelledError:
                if not self.generation.cancelled():
                    raise
                self.history = history.complete("", {})
                self.finish(job, "cancelled", "cancelled", {}, 0)
            finally:
                self.generation = None
        finally:
            self.live.active -= 1

    def finish(self, job, outcome, reason, stats, index):
        self.version += 1
        positions = self.used
        self.used = self.history.prompt.size(self.live.tokenizer)
        job.terminal = self.send(
            "response.done",
            record=True,
            commit_id=job.key,
            response_id=job.response,
            outcome=outcome,
            finish_reason=reason,
            revision=self.revision,
            items=["0"] if index and outcome == "completed" else [],
            through_seq=self.committed,
            retained_chunks=index,
            generated_tokens=stats.get("generated_tokens", 0),
            context_used=self.used,
            usage=usage(stats, positions),
            **({"first_eos_id": stats["first_eos_id"]} if outcome == "silent" else {}),
        )

    async def generate(self, job, history, limit, stats, items):
        index = 0
        chunks = []
        outcome, reason = "failed", "error"
        ids = dict(commit_id=job.key, response_id=job.response)
        applied = False

        def applied_once():
            nonlocal applied
            if not applied:
                applied = True
                self.applied = self.committed
                self.media.applied(items)
                self.send("input.applied", record=True, **ids, **self.progress(), usage=usage(stats, self.used))

        try:
            output = self.live.generate(history.prompt, limit, owner=self.owner, result=stats, capture_ids=True)
            async with aclosing(output):
                async for piece, _n in output:
                    applied_once()
                    if piece:
                        chunks.append(piece)
                        self.send(
                            "output.delta", record=True, **ids, item_id="0", kind="text", index=index, delta=piece
                        )
                        index += 1
            applied_once()
            reason = stats.get("finish_reason", "stop")
            if reason == "length":
                outcome = "truncated"
            elif index:
                outcome = "completed"
                self.send("output.item_done", record=True, **ids, item_id="0", last_index=index - 1)
            elif job.policy == "auto" and stats.get("first_eos_id"):
                outcome = "silent"
            else:
                reason = "empty_output"
        except asyncio.CancelledError:
            outcome = reason = "cancelled"
        except Exception:
            log.exception("Live generation failed")
        finally:
            if outcome in ("cancelled", "failed"):
                stats.pop("generated_token_ids", None)
            try:
                self.history = history.complete("".join(chunks), stats, silent=outcome == "silent")
            except (ValueError, OverflowError):
                # The response may have crossed a template bound. Preserve the
                # visible prefix in replay and require an explicit snapshot.
                self.needs_rotation = True
                outcome, reason = "failed", "recovery_required"
            self.finish(job, outcome, reason, stats, index)

    async def close(self):
        if self.expiry:
            self.expiry.cancel()
        if self.writer:
            self.writer.stop()
        if self.task:
            while len(self.pending) > 1:
                self.pending.pop()
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        if hasattr(self.live.worker, "release") and getattr(self.live.worker, "owner", None) == self.owner:
            self.live.active += 1
            try:
                await self.live.worker.release(self.owner)
            finally:
                self.live.active -= 1


class Hub:
    def __init__(self, live, *, jpeg_deflate=False):
        self.jpeg_deflate = jpeg_deflate
        self.live = live
        self.sessions = {}
        self.cleanups = set()

    def expire(self, s):
        if self.sessions.pop(s.id, None):
            task = asyncio.create_task(s.close())
            self.cleanups.add(task)
            task.add_done_callback(self.cleanups.discard)

    async def close(self):
        for s in list(self.sessions.values()):
            self.expire(s)
        await asyncio.gather(*self.cleanups)

    async def run(self, receive, send):
        writer = Writer()
        session = None
        read = out = None
        try:
            raw = await asyncio.wait_for(receive(), 15)
            if raw is None:
                return
            msg, _ = parse(raw)
            if msg.get("type") == "session.resume":
                session = self.sessions.get(identifier(msg.get("session_id")))
                if not session:
                    raise Fault("recovery_required")
                session.attach(writer, msg, resume=True)
            elif msg.get("type") == "session.open":
                if self.live.closing or self.live.broken or len(self.sessions) >= max(self.live.sessions, 4):
                    raise Fault("unavailable", retry=True)
                session = Session(self, msg)
                session.attach(writer, msg, resume=False)
                self.sessions[session.id] = session
            else:
                raise Fault("session_required")
            while session.writer is writer:
                if not read:
                    read = asyncio.create_task(receive())
                if not out:
                    out = asyncio.create_task(writer.events.get())
                ready, _ = await asyncio.wait({read, out}, return_when=asyncio.FIRST_COMPLETED, timeout=TTL)
                if not ready or session.writer is not writer:
                    return
                if out in ready:
                    event = out.result()
                    out = None
                    if event is None:
                        return
                    await asyncio.wait_for(send(event), 15)
                if read in ready and session.writer is writer:
                    raw = read.result()
                    read = None
                    if raw is None:
                        return
                    msg = {}
                    try:
                        msg, block = parse(raw)
                        if not session.receive(msg, block):
                            self.sessions.pop(session.id, None)
                            await session.close()
                            await send(dict(type="session.closed", session_id=session.id))
                            return
                    except Fault as e:
                        session.reject(e, msg.get("commit_id"))
                    except (ValueError, TypeError, RecursionError):
                        session.reject(Fault("invalid_message"))
        except Fault as e:
            await send(dict(type="error", **e.data))
        except (ValueError, TypeError, RecursionError):
            await send(dict(type="error", **Fault("invalid_message").data))
        except (WebSocketDisconnect, asyncio.TimeoutError, OSError):
            pass
        finally:
            if session and session.writer is writer:
                session.writer = None
                if session.id in self.sessions:
                    session.expiry = asyncio.get_running_loop().call_later(TTL, self.expire, session)
            tasks = [t for t in (read, out) if t]
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def websocket(self, ws):
        await ws.accept()

        async def receive():
            packet = await ws.receive()
            return packet.get("text") if packet.get("text") is not None else packet.get("bytes")

        with suppress(WebSocketDisconnect, OSError, asyncio.CancelledError):
            await self.run(receive, ws.send_json)
            if ws.application_state is WebSocketState.CONNECTED and ws.client_state is WebSocketState.CONNECTED:
                await ws.close()
