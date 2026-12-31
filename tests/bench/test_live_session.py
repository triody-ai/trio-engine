"""Exercise the public protocol without importing its server-side event definitions."""

import io
import json
import wave
from contextlib import contextmanager
from pathlib import Path

import pytest
from starlette.testclient import TestClient


@pytest.fixture()
def grid(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from bench.live_session import grid

    return grid


@pytest.fixture()
def client(grid):
    from bench.live_session.fixture import fixture

    with TestClient(fixture("test")) as app:
        app.headers["Authorization"] = "Bearer test"
        yield app


class Socket:
    def __init__(self, ws):
        self.ws = ws
        self.repeat = self.drop = None
        self.pending = None

    def send(self, packet):
        if isinstance(packet, bytes):
            self.ws.send_bytes(packet)
        else:
            self.ws.send_text(packet)

    def recv(self, timeout):
        if self.pending:
            packet, self.pending = self.pending, None
            return packet
        packet = self.ws.receive_text()
        kind = json.loads(packet)["type"]
        if kind == "response.done":
            self.terminal = packet
        if kind == self.drop:
            self.drop = None
            return self.ws.receive_text()
        if kind == self.repeat:
            self.pending = packet
        return packet


@contextmanager
def connection(client):
    with client.websocket_connect("/v1/live", headers={"Authorization": "Bearer test"}) as ws:
        yield Socket(ws)


def test_click_depends_on_current_pixels_and_reconnect_does_not_replay_actions(grid, client):
    baseline = grid.exercise(grid.Chat(client), 3, True)
    with connection(client) as socket:
        socket.repeat = "output.delta"
        live = grid.Session(socket)
        live.open()
        trial = grid.exercise(live, 3, True)
        assert trial["success"] and baseline["success"]
        assert trial["uplink_bytes"] < baseline["uplink_bytes"]
        assert trial["correct_clicks"] == 3
        assert [r["cell"] for r in trial["turns"]] == [(2, 2), (2, 2), (7, 9), (12, 4)]
        assert [r["answer"] for r in trial["turns"]] == [r["answer"] for r in baseline["turns"]]
        old = live.key
        stale = socket.terminal
    # The click already happened. Replay from before its completion, then duplicate a receipt.
    with connection(client) as socket:
        live.socket = socket
        live.send(
            "session.resume",
            session_id=live.ready["session_id"],
            resume_token=live.ready["resume_token"],
            event_id=live.cursor - 1,
            revision=live.revision,
            commit_ids=[old],
        )
        assert live.expect("session.ready")["settled_commit_ids"] == [old]
        body = dict(
            commit_id="receipt",
            window=1,
            base_revision=live.revision,
            through_seq=5,
            policy="none",
            items=[
                dict(seq=5, role="tool", parts=[dict(type="tool_result", action_id=old, status="done", text="clicked")])
            ],
        )
        live.send("input.commit", **body)
        live.expect("input.accepted")
        live.expect("input.committed")
        receipt = live.expect("input.applied")
        live.send("input.commit", **body)
        live.send(
            "window.rotate",
            commit_id="rotate",
            window=2,
            base_revision=receipt["revision"],
            instructions="next",
            items=[],
            through_seq=0,
        )
        ready = live.expect("window.ready")
        assert ready["window"] == 2 and ready["committed_seq"] == 0
        live.window, live.revision, live.seq = 2, ready["revision"], 0
        socket.pending = stale
        live.submit([dict(type="text", text="quiet")], "auto")
        result, done = live.settle()
        assert not result.text and done["outcome"] == "silent" and done["generated_tokens"] == 1
        assert done["first_eos_id"] is not None
        live.send("session.close")
        live.expect("session.closed")
    assert client.get("/metrics/live").json()["generations"] == 9


def test_missing_delta_never_dispatches(grid, client):
    with connection(client) as socket:
        socket.drop = "output.delta"
        live = grid.Session(socket)
        live.open()
        with pytest.raises(ValueError, match="missing event"):
            grid.exercise(live, 1, False)


def test_mixed_audio_and_empty_required(grid, client):
    with connection(client) as socket:
        live = grid.Session(socket)
        live.open()
        audio = io.BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            wav.writeframes(b"\x01\x00" * 16000)
        live.upload("wave", audio.getvalue(), "audio/wav")
        live.submit([dict(type="text", text="listen"), dict(type="audio", media_id="wave")])
        result, done = live.settle()
        assert done["outcome"] == "completed" and "你好" in result.text
        live.submit([dict(type="text", text="quiet")])
        result, done = live.settle()
        assert not result.text and done["outcome"] == "failed"


@pytest.mark.parametrize("cancel", [False, True])
def test_interrupted_pair_never_advances(grid, cancel):
    from bench.live_session.fixture import fixture

    with (
        TestClient(fixture("test", ["move157,210\nclick"], delay_ms=200 if cancel else 0)) as client,
        connection(client) as socket,
    ):
        live = grid.Session(socket)
        live.open(limit=40 if cancel else 12)
        live.submit([dict(type="text", text="act")])
        if cancel:
            live.send("response.cancel", response_id=live.response)
        result, done = live.settle()
        assert done["outcome"] == ("cancelled" if cancel else "truncated")
        assert result.executable is None


def test_desktop_scope_uses_current_image_pixels(grid):
    from bench.live_session.fixture import fixture

    with TestClient(fixture("test", pixels=True)) as client, connection(client) as socket:
        live = grid.Session(socket)
        live.open()
        first = live.step(dict(type="text", text='{"role":"user","text":"连续点击蓝色方格"}'), grid.screen(0)[0])
        assert first.text.startswith("request v1 蓝格\nmove")
        image, (x, y) = grid.screen(1)
        result = live.step(dict(type="text", text="click"), image)
        move = grid.ACTION.fullmatch(result.text)
        u, v = map(int, move.groups())
        assert (u // 64, v // 56) == (x, y)


def test_receipt_echo_is_not_a_greeting(grid, client):
    with connection(client) as socket:
        live = grid.Session(socket)
        live.open()
        for raw in ("你好", '{"role":"user","seq":2,"text":"你好"}'):
            live.submit([dict(type="text", text=raw)], "auto")
            reply, _ = live.settle()
            assert "你好" in reply.text
            echo = json.dumps(dict(role="computer", text=reply.text), ensure_ascii=False, separators=(",", ":"))
            live.submit([dict(type="text", text=echo)], "auto")
            result, done = live.settle()
            assert not result.text and done["outcome"] == "silent"


def test_text_interop_retry_after_gap(grid, client):
    from bench.live_session import interop, word_peer

    with connection(client) as socket:
        session = interop.TextSession(socket, grid.MODEL)
        session.rotate("r")
        interop.check_recovery(session)
        session.send(type="session.close")
        session.read("session.closed")
    with word_peer.loopback() as port:
        executor, events, words = interop.probe(port, word_peer.MODEL)
    assert executor == "word-pairs"
    assert words == ["east", "west"]
    assert events[-4:] == session.events[-4:]


def test_text_controls_over_websocket(grid):
    from bench.live_session import interop, word_peer

    with word_peer.loopback() as port:
        executor, events = interop.probe_controls(port, word_peer.MODEL)
    assert executor == "word-pairs"
    assert [kind for kind, *_ in events].count("response.started") == 1
    assert events[-1][0] == "input.applied"
