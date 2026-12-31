"""Compare two independent Live WebSocket servers using one text-only client."""

import argparse
import inspect
import json
import os

from bench.live_session import word_peer
from websockets.sync.client import connect


def check(ok, message):
    if not ok:
        raise ValueError(message)


class TextSession:
    """Minimal synchronous SDK. IDs and revisions are opaque, output positions are model-specific."""

    def __init__(self, socket, model):
        self.socket = socket
        self.cursor = 0
        self.events = []
        self.send(type="session.open", version="0.1", model=model, required=["text", "window"], max_tokens=1)
        ready = self.read("session.ready")
        check(ready["version"] == "0.1" and ready["model"] == model, "wrong model or version")
        check({"text", "window"} <= set(ready["capabilities"]), "missing capabilities")
        self.session = ready["session_id"]
        self.executor = ready.get("executor")
        self.revision = ready["revision"]
        self.window = ready["window"]
        self.seq = 0

    def send(self, **message):
        self.socket.send(json.dumps(message))

    def read(self, kind, key=None):
        while True:
            event = json.loads(self.socket.recv(timeout=10))
            if event["type"] != "flow.update":
                break
        check(event["type"] == kind, f"expected {kind}, received {event['type']} ({event.get('code')})")
        if kind != "session.ready":
            check(event["session_id"] == self.session, "wrong session")
        if key or kind == "input.accepted":
            check(event["event_id"] == self.cursor + 1, "missing or repeated event")
            check(event["commit_id"] == key and event["window"] == self.window, "wrong input boundary")
            self.cursor += 1
            self.events.append((kind, self.window, event.get("through_seq"), event.get("outcome")))
        return event

    def submit(self, key, text, policy):
        seq = self.seq + 1
        request = dict(
            type="input.commit",
            commit_id=key,
            base_revision=self.revision,
            window=self.window,
            through_seq=seq,
            policy=policy,
            items=[dict(seq=seq, role="user", parts=[dict(type="text", text=text)])],
        )
        if policy != "none":
            request["trigger"] = "now"
        self.send(**request)
        check(self.read("input.accepted", key)["accepted_seq"] == seq, "receipt")
        committed = self.read("input.committed", key)
        check(committed["committed_seq"] == seq and committed["revision"] != self.revision, "commit")
        self.revision = committed["revision"]
        self.seq = seq
        if policy != "none":
            started = self.read("response.started", key)
            check(started["input_revision"] == self.revision and started["through_seq"] == seq, "wrong decision")
        applied = self.read("input.applied", key)
        check(applied["applied_seq"] == seq and applied["revision"] == self.revision, "application")
        if policy == "none":
            return
        delta = self.read("output.delta", key)
        terminal = self.read("response.done", key)
        check(all(e["response_id"] == started["response_id"] for e in [applied, delta, terminal]), "response identity")
        check(delta["kind"] == "text" and delta["index"] == 0 and delta["delta"], "invalid output")
        check(terminal["through_seq"] == seq and terminal["revision"] != self.revision, "unsettled turn")
        check(
            terminal["outcome"] == "truncated"
            and terminal["finish_reason"] == "length"
            and terminal["usage"]["generated_tokens"] == 1
            and not terminal["items"],
            "output budget",
        )
        self.revision = terminal["revision"]
        return request, terminal, delta["delta"]

    def retry(self, request, terminal):
        self.send(**request)
        check(self.read("response.done") == terminal, "retry created a second terminal")
        changed = dict(request["items"][0], parts=[dict(type="text", text="south")])
        self.send(**dict(request, items=[changed]))
        error = self.read("error")
        check(error["commit_id"] == request["commit_id"] and error["code"] == "commit_conflict", "body conflict")

    def rotate(self, key):
        self.send(
            type="window.rotate",
            commit_id=key,
            base_revision=self.revision,
            window=self.window + 1,
            through_seq=0,
            items=[],
        )
        self.window += 1
        ready = self.read("window.ready", key)
        check(ready["applied_seq"] == ready["committed_seq"] == 0 and ready["revision"] != self.revision, "rotation")
        self.revision, self.seq = ready["revision"], 0


def check_recovery(session):
    """Reject old writes, repair a hole, then replay the exact submission."""
    n = session.seq + 1
    request = dict(
        type="input.commit",
        commit_id="gap",
        base_revision=session.revision,
        window=session.window,
        through_seq=n + 1,
        items=[],
        policy="none",
    )

    def reject(message, code):
        session.send(**message)
        error = session.read("error")
        check(error["commit_id"] == message["commit_id"] and error["code"] == code, f"expected {code}")
        check(error["scope"] == "commit" and error["retryable"] == (code == "missing_seq"), "invalid retry")
        check(error["committed_seq"] == session.seq and error["revision"] == session.revision, "wrong boundary")
        return error

    reject(dict(request, commit_id="old", window=session.window - 1), "stale_window")
    reject(dict(request, commit_id="rev", base_revision="obsolete"), "revision_conflict")
    item = dict(seq=n, role="user", parts=[dict(type="text", text="west")])
    session.send(type="input.append", window=session.window, items=[dict(item, seq=n + 1)])
    check(session.read("input.accepted")["accepted_seq"] == session.seq, "advanced across gap")
    check(reject(request, "missing_seq")["expected_seq"] == n, "wrong gap")
    reject(dict(request, items=[item]), "commit_conflict")
    session.send(type="input.append", window=session.window, items=[item])
    check(session.read("input.accepted")["accepted_seq"] == n + 1, "gap repair")
    session.send(**request)
    check(session.read("input.committed", "gap")["committed_seq"] == n + 1, "wrong retry boundary")
    terminal = session.read("input.applied", "gap")
    check(terminal["applied_seq"] == n + 1 and terminal["revision"] != session.revision, "missing application")
    session.send(**request)
    check(session.read("input.applied") == terminal, "duplicate application")
    session.revision, session.seq = terminal["revision"], n + 1


def probe(port, model, token=None):
    options = {"proxy": None} if "proxy" in inspect.signature(connect).parameters else {}
    if token:
        options["additional_headers"] = {"Authorization": "Bearer " + token}
    with connect(f"ws://127.0.0.1:{port}/v1/live", **options) as socket:
        session = TextSession(socket, model)
        session.submit("a", "north east north east", "none")
        request, terminal, before = session.submit("b", "north", "required")
        session.retry(request, terminal)
        session.rotate("r")
        session.retry(request, terminal)
        _, _, after = session.submit("c", "north west north", "required")
        check_recovery(session)
        session.send(type="session.close")
        session.read("session.closed")
        return session.executor, session.events, [before, after]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    with word_peer.loopback() as port:
        peer, expected, words = probe(port, word_peer.MODEL)
    check(words == ["east", "west"], "word model retained the wrong prefix")
    executor, actual, _ = probe(args.port, args.model, os.environ["TRIO_API_KEY"])
    check(executor == "native", "expected native executor")
    check(actual == expected, "control traces diverged")
    print(json.dumps(dict(executors=[peer, executor], trace=actual)))
