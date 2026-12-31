"""Offline tests including the real MiMo websocket state machine with a CPU stub."""

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import audit
from run import drive, fixed, remote, summarize, verify
from workload import compile_trace


def make(path, **kwargs):
    config = dict(seed=42, load=3, warm=1, window=4, seconds=1, hz=5, repeat=None, action=None, solo=False)
    return compile_trace(path, **(config | kwargs))


def args():
    return SimpleNamespace(rotate=3, timeout=2, max_tokens=512, slo=300)


def test_repeatable_load(tmp_path):
    a, ha = make(tmp_path / "a")
    b, hb = make(tmp_path / "b")
    assert a == b and ha == hb
    starts = [c["at_ms"] for c in a["calls"]]
    assert starts == sorted(set(starts)) and starts[0] > 0
    assert any(c["measured"] for c in a["calls"]) and any(not c["measured"] for c in a["calls"])
    assert any(u["at_ms"] + u["duration_ms"] > v["at_ms"] for u, v in zip(a["calls"], a["calls"][1:]))
    d, _ = make(tmp_path / "c", seed=43)
    assert [c["at_ms"] for c in d["calls"]] != starts
    verify(tmp_path / "a/media", a)
    (tmp_path / "a/media" / a["calls"][0]["events"][0]["image"]).write_bytes(b"x")
    with pytest.raises(ValueError, match="digest"):
        verify(tmp_path / "a/media", a)


def test_media_and_cache(tmp_path):
    a, _ = make(tmp_path, solo=True, repeat=1, action=1)
    obs = a["calls"][0]["events"]
    assert len(set(x["image"] for x in obs)) == 1
    assert len(set(x["audio"] for x in obs)) == len(obs)
    assert all(x["action_tokens"] for x in obs)
    assert audit(tmp_path)["exact_pairs"] == 4
    b, _ = make(tmp_path / "b", solo=True, repeat=0, action=1)
    assert all(not x["exact"] for x in b["calls"][0]["events"])
    for field in ["audio", "action_tokens", "input_target"]:
        assert [x[field] for x in obs] == [x[field] for x in b["calls"][0]["events"]]


def test_failure_and_late_work(tmp_path):
    a, _ = make(tmp_path, solo=True)
    c = a["calls"][0]
    for i, e in enumerate(c["events"]):
        e["at_ms"] = i + 1

    @asynccontextmanager
    async def slow():
        async def fn(body, target):
            if body.get("input_id") == 2:
                raise RuntimeError("offline")
            await asyncio.sleep(0.025)
            return {}

        yield fn

    opts = args()
    opts.slo = 10
    result = asyncio.run(drive(a, tmp_path / "media", slow, opts))
    summary = summarize(result)
    assert result[0]["steps"][1]["dispatch_lag_ms"] > 15
    assert (summary["offered"], summary["completed"], summary["unserved"], summary["failed"]) == (5, 2, 3, 1)
    assert summary["on_time_ratio"] == 0 and summary["good_sessions"] == 0


def test_mimo_transports(tmp_path):
    pytest.importorskip("starlette")
    pytest.importorskip("websockets.asyncio.server")
    from starlette.websockets import WebSocketDisconnect
    from websockets.asyncio.server import serve
    from websockets.exceptions import ConnectionClosed

    from trio_engine.mimo import Live

    class Stub(Live):
        def count(self, prompt):
            assert [x.kind for x in prompt.items] == ["image", "audio"] * (len(prompt.items) // 2)
            assert all(x.positions in (672, 2) for x in prompt.items)
            return sum(x.positions for x in prompt.items)

        async def generate(self, prompt, limit, *, result, **kw):
            n = limit if controlled else 2
            result.update(prompt_tokens=self.count(prompt), generated_tokens=n, finish_reason="stop")
            yield "x", n - 1
            yield "", 1

    class Socket:
        def __init__(self, ws):
            self.ws = ws

        async def accept(self):
            pass

        async def send_json(self, event):
            await self.ws.send(json.dumps(event))

        async def receive_json(self):
            try:
                return json.loads(await self.ws.recv())
            except ConnectionClosed as e:
                raise WebSocketDisconnect() from e

        async def close(self, **kw):
            await self.ws.close()

    live = Stub(None, None, 32768)
    plan, _ = make(tmp_path, solo=True, action=1)
    for i, e in enumerate(plan["calls"][0]["events"]):
        e["at_ms"] = 5 * (i + 1)

    async def check():
        async def handler(ws):
            await live.duplex(Socket(ws))

        async with serve(handler, "127.0.0.1", 0) as server:
            url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/duplex"

            def factory():
                return fixed(live) if controlled else remote(url)

            result = await drive(plan, tmp_path / "media", factory, args())
            assert summarize(result)["completed"] == 5, str(result)
            steps = result[0]["steps"]
            assert [s["prompt_tokens"] for s in steps] == [674, 1348, 2022, 674, 1348]
            assert all(s["generated_tokens"] == (s["target_tokens"] if controlled else 2) for s in steps)

    for controlled in [False, True]:  # noqa: B007
        asyncio.run(check())


def test_staggered_sessions_do_not_wait_for_a_slow_session(tmp_path):
    plan, _ = make(tmp_path, solo=True)
    first = plan["calls"][0]
    first["events"] = [dict(first["events"][0], at_ms=1)]
    plan["calls"].append(dict(first, id=1, at_ms=12))
    entered = []
    done = []

    async def play():
        second = asyncio.Event()

        @asynccontextmanager
        async def connect():
            index = len(entered)
            entered.append(index)

            async def infer(body, target):
                if index == 0:
                    await second.wait()
                else:
                    second.set()
                done.append(index)
                return {}

            yield infer

        reports = await drive(plan, tmp_path / "media", connect, args())
        assert summarize(reports)["completed"] == 2
        assert reports[1]["opens"][0]["at_ms"] >= 11
        assert done == [1, 0]

    asyncio.run(play())
