"""Test-only, in-memory text peer for the Live 0.1 single-writer interoperability probe."""

import json
from collections import Counter
from contextlib import contextmanager
from itertools import pairwise
from threading import Thread
from uuid import uuid4

from websockets.sync.server import serve

MODEL = "local/word-pairs"
POLICIES = ("none", "auto", "required")


def valid_id(value):
    return isinstance(value, str) and 0 < len(value) <= 256


def predict(words):
    """Greedy next word from the empirical transition counts of this session."""
    counts = Counter(b for a, b in pairwise(words) if a == words[-1])
    return counts.most_common(1)[0][0] if counts else words[0]


def handle(socket):
    session, writer = uuid4().hex, uuid4().hex
    window, seq, cursor = 1, 0, 0
    revision = uuid4().hex
    history = []
    ledger = {}
    staged = {}
    accepted = 0

    def emit(event_type, key=None, **fields):
        nonlocal cursor
        event = dict(type=event_type, session_id=session, writer_id=writer, window=window, **fields)
        if key or event_type == "input.accepted":
            cursor += 1
            event.update(commit_id=key, event_id=cursor)
        socket.send(json.dumps(event))
        return event

    def reject(key, code, *, retryable=False, **fields):
        return emit(
            "error",
            commit_id=key,
            code=code,
            scope="commit" if key else "session",
            committed_seq=seq,
            revision=revision,
            retryable=retryable,
            **fields,
        )

    hello = json.loads(socket.recv(timeout=5))
    if (
        hello["type"] != "session.open"
        or hello["version"] != "0.1"
        or hello["model"] != MODEL
        or set(hello["required"]) - {"window", "text"}
        or hello["max_tokens"] != 1
    ):
        emit("error", code="unsupported_session", retryable=False)
        return
    default_policy = hello.get("policy", "auto")
    if default_policy not in POLICIES:
        emit("error", code="invalid_policy", retryable=False)
        return
    emit(
        "session.ready",
        model=MODEL,
        version="0.1",
        capabilities=["text", "window"],
        revision=revision,
        accepted_seq=0,
        applied_seq=0,
        committed_seq=0,
        last_event_id=0,
        context_capacity=1024,
        executor="word-pairs",
    )
    for packet in socket:
        message = json.loads(packet)
        if message.get("writer_id", writer) != writer or message.get("session_id", session) != session:
            reject(message.get("commit_id"), "stale_writer")
            continue
        kind = message.get("type")
        if kind == "session.close":
            emit("session.closed")
            return
        if kind == "response.cancel":
            response = message.get("response_id")
            if not valid_id(response):
                reject(None, "invalid_id")
                continue
            for _, terminal in reversed(ledger.values()):
                if terminal and terminal.get("response_id") == response:
                    socket.send(json.dumps(terminal))
                    break
            else:
                reject(None, "unknown_response")
            continue
        if kind not in ("input.append", "input.commit", "window.rotate"):
            reject(message.get("commit_id"), "unknown_event")
            continue
        append = kind == "input.append"
        rotate = kind == "window.rotate"
        key = None if append else message.get("commit_id")
        if not append and not valid_id(key):
            reject(key, "invalid_id")
            continue
        body = json.dumps({k: v for k, v in message.items() if k not in ("session_id", "writer_id")}, sort_keys=True)
        if key in ledger:
            request, terminal = ledger[key]
            if body != request:
                reject(key, "commit_conflict")
                continue
            if terminal is not None:
                socket.send(json.dumps(terminal))
                continue
        if message.get("window", window) != window + int(rotate):
            reject(key, "stale_window")
            continue
        policy = message.get("policy", default_policy)
        if kind == "input.commit" and (
            policy not in POLICIES
            or message.get("trigger", "now") != "now"
            or (policy == "none" and "trigger" in message)
        ):
            reject(key, "invalid_policy")
            continue
        if not append and "after_commit_id" in message:
            if "base_revision" in message:
                reject(key, "revision_conflict")
                continue
            predecessor = message["after_commit_id"]
            if not valid_id(predecessor):
                ledger[key] = body, reject(key, "invalid_id")
                continue
            _, previous = ledger.get(predecessor, (None, None))
            if not previous or previous["type"] != "input.applied" or previous["revision"] != revision:
                ledger[key] = body, reject(key, "dependency_failed")
                continue
        elif not append and message.get("base_revision") != revision:
            ledger[key] = body, reject(key, "revision_conflict")
            continue
        incoming = message.get("items", [])
        selected = {item["seq"]: item for item in incoming}
        roles = ("user", "developer", "tool", "assistant") if rotate else ("user", "developer", "tool")
        if any(item.get("role") not in roles for item in incoming):
            error = reject(key, "invalid_role")
            if key:
                ledger[key] = body, error
            continue
        if len(selected) != len(incoming):
            error = reject(key, "duplicate_seq")
            if key:
                ledger[key] = body, error
            continue
        end = message.get("through_seq", 0)
        if rotate:
            if set(selected) != set(range(1, end + 1)):
                ledger[key] = body, reject(key, "missing_seq")
                continue
            items = [selected[i] for i in range(1, end + 1)]
            staged.clear()
            accepted = end
        else:
            if not append and (end < seq or (end == seq and policy == "none") or any(i > end for i in selected)):
                ledger[key] = body, reject(key, "invalid_boundary")
                continue
            if any(i <= seq or (i in staged and staged[i] != item) for i, item in selected.items()):
                error = reject(key, "sequence_conflict")
                if key:
                    ledger[key] = body, error
                continue
            if selected:
                staged.update(selected)
                while accepted + 1 in staged:
                    accepted += 1
                emit("input.accepted", key, accepted_seq=accepted)
            if append:
                continue
            if end > accepted:
                ledger[key] = body, None
                reject(key, "missing_seq", retryable=True, expected_seq=accepted + 1)
                continue
            items = [staged.pop(i) for i in range(seq + 1, end + 1)]
        words = [word for item in items for part in item["parts"] for word in part["text"].split()]
        seq = end
        revision = uuid4().hex
        progress = dict(accepted_seq=accepted, committed_seq=seq, applied_seq=seq, revision=revision)
        if rotate:
            window += 1
            history = words
            terminal = emit("window.ready", key, **progress)
        else:
            history.extend(words)
            emit("input.committed", key, committed_seq=seq, revision=revision)
            usage = dict(prompt_tokens=len(history), generated_tokens=0)
            if policy == "none":
                terminal = emit("input.applied", key, usage=usage, **progress)
            else:
                rid = uuid4().hex
                emit("response.started", key, input_revision=revision, through_seq=seq, response_id=rid)
                emit("input.applied", key, response_id=rid, usage=usage, **progress)
                word = predict(history)
                history.append(word)
                emit("output.delta", key, response_id=rid, item_id=uuid4().hex, index=0, kind="text", delta=word)
                revision = uuid4().hex
                terminal = emit(
                    "response.done",
                    key,
                    response_id=rid,
                    revision=revision,
                    through_seq=seq,
                    outcome="truncated",
                    finish_reason="length",
                    generated_tokens=1,
                    items=[],
                    usage=dict(usage, generated_tokens=1),
                )
        ledger[key] = body, terminal


@contextmanager
def loopback():
    with serve(handle, "127.0.0.1", 0) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server.socket.getsockname()[1]
        finally:
            server.shutdown()
            thread.join()
