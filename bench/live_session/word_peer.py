"""Test-only, in-memory text peer for the Live 0.1 single-writer interoperability probe."""

import json
from collections import Counter
from contextlib import contextmanager
from itertools import pairwise
from threading import Thread
from uuid import uuid4

from websockets.sync.server import serve

MODEL = "local/word-pairs"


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

    def emit(event_type, key=None, **fields):
        nonlocal cursor
        event = dict(type=event_type, session_id=session, writer_id=writer, window=window, **fields)
        if key:
            cursor += 1
            event.update(commit_id=key, event_id=cursor)
        packet = json.dumps(event)
        socket.send(packet)
        return packet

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
        if message["type"] == "session.close":
            emit("session.closed")
            return
        key = message["commit_id"]
        if key in ledger:
            request, terminal = ledger[key]
            if message == request:
                socket.send(terminal)
            else:
                emit("error", commit_id=key, code="commit_conflict", retryable=False)
            continue
        rotate = message["type"] == "window.rotate"
        if message["base_revision"] != revision or message["window"] != window + int(rotate):
            emit("error", commit_id=key, code="revision_conflict", retryable=False)
            continue
        items = message["items"]
        end = message["through_seq"]
        if [item["seq"] for item in items] != list(range(1 if rotate else seq + 1, end + 1)):
            emit("error", commit_id=key, code="missing_seq", retryable=True)
            continue
        words = [word for item in items for part in item["parts"] for word in part["text"].split()]
        seq = end
        revision = uuid4().hex
        progress = dict(accepted_seq=seq, committed_seq=seq, applied_seq=seq, revision=revision)
        if rotate:
            window += 1
            history = words
            terminal = emit("window.ready", key, **progress)
        else:
            history.extend(words)
            emit("input.accepted", key, accepted_seq=seq)
            emit("input.committed", key, committed_seq=seq, revision=revision)
            usage = dict(prompt_tokens=len(history), generated_tokens=0)
            if message["policy"] == "none":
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
        ledger[key] = message, terminal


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
