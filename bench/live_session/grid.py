"""Exercise an action-dependent desktop over full Chat and incremental Live."""

import argparse
import base64
import inspect
import json
import math
import os
from time import perf_counter

import httpx
from scripts.mimo_grid import ACTION, SYSTEM, hit, screen
from websockets.sync.client import connect

from trio_engine.models.mimo_input import MODEL, REVISION


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Decision:
    def __init__(self):
        self.text = ""
        self.first = self.executable = None
        self.usage = {}

    def add(self, piece):
        self.first = self.first or perf_counter()
        self.text += piece
        if ACTION.fullmatch(self.text.strip()) and self.executable is None:
            self.executable = perf_counter()


class Chat:
    def __init__(self, client):
        self.client = client
        self.history = [dict(role="system", content=SYSTEM)]
        self.sent = 0

    def step(self, cue, image):
        self.history.append(dict(role="user", content=[cue, image]))
        body = encode(dict(model=MODEL, temperature=0, messages=self.history, max_tokens=40, stream=True))
        self.sent += len(body)
        result = Decision()
        reason = None
        with self.client.stream(
            "POST", "/v1/chat/completions", content=body, headers={"Content-Type": "application/json"}
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    require(reason == "stop", "unfinished chat response")
                    self.history.append(dict(role="assistant", content=result.text))
                    return result
                choice = json.loads(line[6:])["choices"][0]
                if text := choice["delta"].get("content"):
                    result.add(text)
                reason = choice.get("finish_reason")
        raise ValueError("missing Chat terminal")


class Session:
    """One decision in flight. A missing event aborts the sample, never a partial click."""

    def __init__(self, socket):
        self.socket = socket
        self.sent = self.cursor = self.seq = 0

    def send(self, kind, **fields):
        packet = encode(dict(type=kind, **fields))
        self.sent += len(packet)
        self.socket.send(packet.decode())

    def receive(self):
        while True:
            event = json.loads(self.socket.recv(timeout=240))
            kind = event["type"]
            if kind == "flow.update":
                continue
            require(kind not in ("error", "media.missing"), event.get("code", kind))
            if "event_id" in event:
                require(event["session_id"] == self.ready["session_id"], "wrong session")
                if event["event_id"] <= self.cursor:
                    continue
                require(event["event_id"] == self.cursor + 1, "missing event")
                self.cursor += 1
            return event

    def expect(self, kind):
        event = self.receive()
        require(event["type"] == kind, f"expected {kind}, received {event['type']}")
        return event

    def open(self, model=MODEL, instructions=SYSTEM, limit=40):
        self.send(
            "session.open",
            version="0.1",
            model=model,
            instructions=instructions,
            max_tokens=limit,
            required=["image", "resume", "window"],
        )
        self.ready = self.expect("session.ready")
        require(self.ready["model"] == model and self.ready["version"] == "0.1", "incorrect negotiation")
        self.revision = self.ready["revision"]
        self.window = self.ready["window"]

    def upload(self, name, data, mime):
        for offset in range(0, len(data), 16384):
            header = encode(
                dict(
                    type="media.put",
                    media_id=name,
                    offset=offset,
                    total_bytes=len(data),
                    window=self.window,
                    mime_type=mime,
                )
            )
            packet = len(header).to_bytes(4, "big") + header + data[offset : offset + 16384]
            self.socket.send(packet)
            self.sent += len(packet)
        require(self.expect("media.ready")["media_id"] == name, "wrong media")

    def submit(self, parts, policy="required"):
        self.seq += 1
        self.key = f"c{self.window}-{self.seq}"
        self.send(
            "input.commit",
            window=self.window,
            commit_id=self.key,
            base_revision=self.revision,
            through_seq=self.seq,
            policy=policy,
            trigger="now",
            items=[dict(role="user", seq=self.seq, parts=parts)],
        )
        for kind in ("input.accepted", "input.committed", "response.started"):
            event = self.expect(kind)
            require(event["commit_id"] == self.key and event["window"] == self.window, "wrong input")
        self.response = event["response_id"]

    def settle(self):
        result = Decision()
        index = 0
        applied = done = False
        while True:
            event = self.receive()
            require(
                event["commit_id"] == self.key
                and event["window"] == self.window
                and event["response_id"] == self.response,
                "stale response",
            )
            kind = event["type"]
            if kind == "input.applied":
                require(event["applied_seq"] == self.seq, "stale input")
                applied = True
            elif kind == "output.delta":
                require(applied and not done and event["index"] == index, "incomplete output")
                result.add(event["delta"])
                index += 1
            elif kind == "output.item_done":
                require(not done and event["last_index"] == index - 1, "wrong item boundary")
                done = True
            elif kind == "response.done":
                self.revision = event["revision"]
                if event["outcome"] == "completed":
                    require(done and index and event["through_seq"] == self.seq, "incomplete decision")
                result.usage = event.get("usage", {})
                return result, event
            else:
                raise ValueError(kind)

    def step(self, cue, image):
        name = f"frame{self.seq + 1}"
        self.upload(name, base64.b64decode(image["image_url"]["url"].split(",", 1)[1]), "image/png")
        self.submit([cue, dict(type="image", media_id=name)])
        result, event = self.settle()
        require(event["outcome"] == "completed", event["outcome"])
        return result


def exercise(driver, turns, miss):
    require(turns > 0, "expected a positive turn count")
    start = world = perf_counter()
    rows = []
    hits = 0
    for attempt in range(turns + int(miss)):
        image, cell = screen(hits)
        retry = attempt == 1 and miss
        cue = dict(type="text", text=("The previous click missed. " if retry else "") + "Click the blue square.")
        selected = perf_counter()
        result = driver.step(cue, image)
        dispatch = perf_counter() if ACTION.fullmatch(result.text.strip()) else None
        dropped = miss and attempt == 0
        correct = hit(result.text, cell)
        advanced = correct and not dropped
        hits += int(advanced)
        effect = perf_counter()
        rows.append(
            dict(
                attempt=attempt,
                cell=cell,
                answer=result.text,
                dropped=dropped,
                advanced=advanced,
                usage=result.usage,
                wait_ms=(selected - world) * 1000,
                first_ms=(result.first - selected) * 1000 if result.first else None,
                executable_ms=(result.executable - selected) * 1000 if result.executable else None,
                dispatch_ms=(dispatch - selected) * 1000 if dispatch else None,
                effect_ms=(effect - selected) * 1000 if advanced else None,
            )
        )
        if not correct:
            break
        world = effect
    elapsed = effect - start
    return dict(
        success=hits == turns,
        correct_clicks=hits,
        correct_per_s=hits / elapsed,
        task_ms=elapsed * 1000,
        uplink_bytes=driver.sent,
        turns=rows,
    )


def percentiles(values):
    ordered = sorted(x for x in values if x is not None)
    return {f"p{q}": ordered[math.ceil(q * len(ordered) / 100) - 1] for q in (50, 95)} if ordered else None


def compare(base, turns, trials, scripted, miss):
    require(turns > 0 and trials > 0, "positive trial and turn counts required")
    key = os.getenv("TRIO_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    with httpx.Client(base_url=base, headers=headers, timeout=240, trust_env=False) as client:
        identity = client.get("/v1/models").raise_for_status().json()["data"][0]
        executor = "scripted" if scripted else "native"
        require(identity["id"] == MODEL and identity["trio_executor"] == executor, "unexpected model or executor")
        require(
            scripted or (identity["trio_revision"] == REVISION and identity["trio_compact_kv"]),
            "wrong native configuration",
        )
        print(json.dumps(identity), flush=True)
        samples = {"chat": [], "live": []}
        for i in range(trials):
            for mode in ("chat", "live") if i % 2 == 0 else ("live", "chat"):
                before = client.get("/metrics/live").raise_for_status().json()
                if mode == "chat":
                    report = exercise(Chat(client), turns, miss)
                else:
                    url = base.rstrip("/").replace("http", "ws", 1) + "/v1/live"
                    options = {"proxy": None} if "proxy" in inspect.signature(connect).parameters else {}
                    with connect(url, additional_headers=headers, compression=None, **options) as socket:
                        session = Session(socket)
                        session.open()
                        require(session.ready["executor"] == executor, "executor switched")
                        report = exercise(session, turns, miss)
                        session.send("session.close")
                        session.expect("session.closed")
                after = client.get("/metrics/live").raise_for_status().json()
                report["server_delta"] = {
                    k: v - before.get(k, 0) for k, v in after.items() if isinstance(v, (int, float))
                }
                samples[mode].append(report)
                print(json.dumps(dict(mode=mode, trial=i, **report)), flush=True)
        for mode, runs in samples.items():
            summary = {
                "completed": sum(r["success"] for r in runs),
                "trials": len(runs),
                "task_ms": percentiles(r["task_ms"] for r in runs if r["success"]),
            }
            for phase in ("initial", "steady"):
                summary[phase] = {
                    key: percentiles(
                        t[key] for r in runs for t in r["turns"] if (t["attempt"] == 0) == (phase == "initial")
                    )
                    for key in ("wait_ms", "first_ms", "executable_ms", "dispatch_ms", "effect_ms")
                }
            print(json.dumps(dict(mode=mode, summary=summary)), flush=True)
        return all(r["success"] for runs in samples.values() for r in runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8127")
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--scripted", action="store_true")
    parser.add_argument("--miss", action="store_true", help="Drop the first valid click")
    raise SystemExit(int(not compare(**vars(parser.parse_args()))))
