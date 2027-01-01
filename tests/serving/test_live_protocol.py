"""Live Session contract at the authenticated ASGI boundary. No model required."""

import asyncio
import hashlib
import io
import json
import threading
import time
import wave
import zlib
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
from PIL import Image
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from trio_engine.mimo import Live, application
from trio_engine.models.mimo_input import ANSWER, END, MODEL

URL = "/v1/live"
OPEN = {"type": "session.open", "version": "0.1", "model": MODEL}
AUTH = {"Authorization": "Bearer local"}


class Worker:
    def __init__(self):
        self.stats = {}
        self.calls = []
        self.gate = threading.Event()
        self.owner = None
        self.mode = "reply"

    async def generate(self, prompt, media, uuids, *, limit, request_id, prefill_only, owner):
        self.audio = media.get("audio", [])
        self.calls.append(("".join(map(chr, prompt)), uuids, owner, limit))
        self.owner = owner
        stats = self.stats[request_id] = dict(prompt_tokens=len(prompt), generated_tokens=0, cached_tokens=0)
        if self.mode == "block":
            while not self.gate.is_set():
                await asyncio.sleep(0.001)
        if prefill_only:
            return
        stats.update(generated_tokens=1, finish_reason="stop")
        if self.mode == "silent":
            stats.update(first_eos_id=151645)
            return
        if self.mode == "empty":
            stats.update(first_eos_id=5)
            return
        yield "hello", 1
        if self.mode == "cancel":
            await asyncio.sleep(10)
        if self.mode == "truncate":
            stats["finish_reason"] = "length"

    async def release(self, owner):
        assert owner == self.owner
        self.owner = None


@pytest.fixture
def client(request):
    worker = Worker()
    tokenizer = SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=list(map(ord, s))))
    live = Live(worker, tokenizer, 4096, sessions=1)
    with TestClient(application(live, api_key="local", jpeg_deflate=getattr(request, "param", False))) as http:
        http.worker = worker
        yield http
    assert live.active == 0


def read(ws, kind):
    event = ws.receive_json()
    while event["type"] == "flow.update":
        event = ws.receive_json()
    assert event["type"] == kind, event
    return event


def start(ws, msg=OPEN):
    ws.send_json(msg)
    return read(ws, "session.ready")


def item(n, text="request"):
    return dict(seq=n, role="user", parts=[dict(type="text", text=text)])


def commit(n=1, **fields):
    return dict(
        {
            "type": "input.commit",
            "commit_id": str(n),
            "window": 1,
            "through_seq": n,
            "base_revision": "r0",
            "items": [item(n)],
        },
        **fields,
    )


def resume(ready, cursor=0):
    return dict(
        type="session.resume",
        session_id=ready["session_id"],
        resume_token=ready["resume_token"],
        event_id=cursor,
        commit_ids=["1"],
    )


def test_negotiation_and_auth_before_admission(client):
    with pytest.raises(WebSocketDisconnect), client.websocket_connect(URL) as ws:
        ws.receive_json()
    for fields, code in [({"version": "1"}, "unsupported_session"), ({"required": ["tracks"]}, "missing_capabilities")]:
        with client.websocket_connect(URL, headers=AUTH) as ws:
            ws.send_json(dict(OPEN, **fields))
            assert read(ws, "error")["code"] == code


@pytest.mark.parametrize(
    ("mode", "policy", "outcome"),
    [
        ("silent", "auto", "silent"),
        ("silent", "required", "failed"),
        ("empty", "auto", "failed"),
        ("truncate", "auto", "truncated"),
        ("reply", "required", "completed"),
    ],
)
def test_policy_and_duplicate_replay(client, mode, policy, outcome):
    client.worker.mode = mode
    with client.websocket_connect(URL, headers=AUTH) as ws:
        ready = start(ws)
        msg = commit(policy=policy, max_tokens=1)
        ws.send_json(msg)
        trace = [read(ws, k) for k in ("input.accepted", "input.committed", "response.started", "input.applied")]
        assert trace[-1]["applied_seq"] == 1
        if mode in ("truncate", "reply"):
            trace.append(read(ws, "output.delta"))
        if outcome == "completed":
            trace.append(read(ws, "output.item_done"))
        done = read(ws, "response.done")
        assert done["outcome"] == outcome and done["revision"] == "r2"
        assert done["usage"]["generated_tokens"] == 1
        assert (done.get("first_eos_id") == 151645) == (outcome == "silent")
        assert [e["event_id"] for e in trace + [done]] == list(range(1, len(trace) + 2))
        ws.send_json(msg)
        assert read(ws, "response.done") == done
        ws.send_json(dict(msg, max_tokens=2))
        assert read(ws, "error")["code"] == "commit_conflict"
        assert len(client.worker.calls) == 1
        assert ready["writer_id"] == done["writer_id"]


def test_resume_fencing_and_rebuild_without_resident_kv(client):
    with client.websocket_connect(URL, headers=AUTH) as ws:
        ready = start(ws)
        ws.send_json(commit())
        for k in ("input.accepted", "input.committed", "response.started", "input.applied", "output.delta"):
            cursor = read(ws, k)["event_id"]
        client.worker.owner = None
        with client.websocket_connect(URL, headers=AUTH) as other:
            other.send_json(dict(resume(ready, cursor), resume_token="invalid"))
            assert read(other, "error")["code"] == "recovery_required"
        with client.websocket_connect(URL, headers=AUTH) as new:
            rebound = start(new, resume(ready, cursor))
            assert rebound["recovery"] == "history"
            assert rebound["writer_id"] != ready["writer_id"]
            assert read(new, "output.item_done")["writer_id"] == rebound["writer_id"]
            done = read(new, "response.done")
            assert done["event_id"] == cursor + 2
            new.send_json(commit(2, writer_id=ready["writer_id"]))
            assert read(new, "error")["code"] == "stale_writer"
            new.send_json(commit(2, base_revision="r2", policy="none"))
            for k in ("input.accepted", "input.committed", "input.applied"):
                read(new, k)
            assert len(client.worker.calls) == 2
            text = client.worker.calls[-1][0]
            assert text.count(ANSWER + "hello" + END) == 1 and not text.endswith(ANSWER)
            new.send_json({"type": "session.close"})
            read(new, "session.closed")
        with client.websocket_connect(URL, headers=AUTH) as gone:
            gone.send_json(resume(ready))
            assert read(gone, "error")["code"] == "recovery_required"


def test_cancel_after_delta_settles_once(client):
    client.worker.mode = "cancel"
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws)
        ws.send_json(commit())
        for k in ("input.accepted", "input.committed", "response.started", "input.applied", "output.delta"):
            event = read(ws, k)
        cancel = dict(type="response.cancel", response_id=event["response_id"])
        ws.send_json(cancel)
        done = read(ws, "response.done")
        assert done["outcome"] == "cancelled" and done["retained_chunks"] == 1
        ws.send_json(cancel)
        assert read(ws, "response.done") == done
        ws.send_json(commit(2, policy="none", base_revision=done["revision"]))
        for k in ("input.accepted", "input.committed", "input.applied"):
            read(ws, k)
        assert ANSWER + "hello" + END in client.worker.calls[-1][0]


def test_append_holes_versions_and_empty_decision(client):
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws)
        ws.send_json(dict(type="input.append", items=[item(2)]))
        assert read(ws, "input.accepted")["accepted_seq"] == 0
        ws.send_json(commit(2, items=[]))
        assert read(ws, "error")["expected_seq"] == 1
        for key, fields, code in [
            ("a", {"base_revision": "r3"}, "revision_conflict"),
            ("b", {"window": 2}, "stale_window"),
            ("c", {"items": [dict(item(1), role="assistant")]}, "invalid_role"),
            ("d", {"policy": "none", "trigger": "now"}, "invalid_policy"),
            ("e", {"items": [item(2, "different")], "through_seq": 2}, "sequence_conflict"),
        ]:
            ws.send_json(commit(commit_id=key, **fields))
            assert read(ws, "error")["code"] == code
        ws.send_json(commit(2, items=[item(1)], policy="none", commit_id="prefill"))
        for k in ("input.accepted", "input.committed", "input.applied"):
            assert read(ws, k)["accepted_seq"] == 2
        ws.send_json(commit(2, base_revision="r1", items=[], policy="required", commit_id="decision"))
        for k in (
            "input.committed",
            "response.started",
            "input.applied",
            "output.delta",
            "output.item_done",
            "response.done",
        ):
            read(ws, k)
        assert client.worker.calls[-1][0] == client.worker.calls[0][0] + ANSWER


def test_pending_capacity_deadlines_and_dependency_failure(client):
    client.worker.mode = "block"
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws)
        ws.send_json(commit(policy="none"))
        read(ws, "input.accepted")
        for n in range(2, 10):
            msg = commit(n, policy="none", after_commit_id=str(n - 1), max_queue_ms=10)
            del msg["base_revision"]
            ws.send_json(msg)
        assert read(ws, "error")["code"] == "backpressure"
        time.sleep(0.025)
        client.worker.gate.set()
        read(ws, "input.committed")
        read(ws, "input.applied")
        read(ws, "input.accepted")
        assert read(ws, "error")["code"] == "deadline_exceeded"
        for _ in range(3, 9):
            assert read(ws, "error")["code"] == "dependency_failed"
        assert len(client.worker.calls) == 1


def packet(raw, offset=0, end=None, key="a", digest=None, window=1, mime="image/png"):
    head = json.dumps(
        dict(
            type="media.put",
            offset=offset,
            total_bytes=len(raw),
            mime_type=mime,
            window=window,
            media_id=key,
            sha256=digest or hashlib.sha256(raw).hexdigest(),
        )
    ).encode()
    return len(head).to_bytes(4, "big") + head + raw[offset:end]


def jpeg_upload(raw, key, *, base=None, scope="view", window=1, **fields):
    msg = dict(
        type="media.put",
        offset=0,
        total_bytes=len(raw),
        mime_type="image/jpeg",
        window=window,
        media_id=key,
        sha256=hashlib.sha256(raw).hexdigest(),
        jpeg_scope=scope,
    )
    payload = raw
    if base is not None:
        msg.update(encoding="jpeg_deflate_v1", base_sha256=hashlib.sha256(base).hexdigest())
        payload = b""
        for i in range(0, len(raw), 12288):
            end = i + 12288 + 2048
            z = zlib.compressobj(3, wbits=-15, zdict=base[max(0, end - 32768) : end])
            block = z.compress(raw[i : i + 12288]) + z.flush()
            payload += len(block).to_bytes(2, "big") + block
    header = json.dumps(dict(msg, **fields)).encode()
    return len(header).to_bytes(4, "big") + header + payload


def jpeg(color):
    stream = io.BytesIO()
    Image.new("RGB", (192, 192), color).save(stream, format="JPEG")
    return stream.getvalue()


@pytest.mark.parametrize("client", [True], indirect=True)
def test_live_jpeg_delta_control_first_and_repair(client):
    a, b, c = map(jpeg, ["red", "blue", "green"])
    with client.websocket_connect(URL, headers=AUTH) as ws:
        assert "jpeg_deflate_v1" in start(ws, dict(OPEN, optional=["jpeg_deflate_v1"]))["capabilities"]
        ws.send_bytes(jpeg_upload(a, "a"))
        read(ws, "media.ready")
        prefill(ws, 1, dict(type="image", media_id="a"), "r0")
        for n, key, data, base in [(2, "b", b, a), (3, "c", c, b)]:
            image = dict(type="image", media_id=key)
            msg = commit(n, policy="none", items=[dict(item(n), parts=[image])], base_revision=f"r{n - 1}")
            ws.send_json(msg)
            read(ws, "input.accepted")
            delta = jpeg_upload(data, key, base=base)
            ws.send_bytes(delta if n == 2 else delta[:-1])
            if n == 3:
                missing = read(ws, "media.missing")
                assert missing["media_ids"] == [key] and missing["retryable"]
                ws.send_bytes(jpeg_upload(data, key))
                ws.send_json(msg)
            assert read(ws, "media.ready")["media_id"] == key
            if n == 3:
                read(ws, "input.accepted")
            read(ws, "input.committed")
            applied = read(ws, "input.applied")
            ws.send_json(msg)
            assert read(ws, "input.applied") == applied
        assert len(client.worker.calls) == 3


def test_live_jpeg_delta_server_opt_in(client):
    with client.websocket_connect(URL, headers=AUTH) as ws:
        assert "jpeg_deflate_v1" not in start(ws, dict(OPEN, optional=["jpeg_deflate_v1"]))["capabilities"]
        ws.send_bytes(jpeg_upload(jpeg("blue"), "a", base=jpeg("red")))
        assert read(ws, "error")["code"] == "invalid_media_encoding"
        ws.send_bytes(jpeg_upload(jpeg("blue"), "a"))
        read(ws, "media.ready")


@pytest.mark.parametrize("client", [True], indirect=True)
@pytest.mark.parametrize("boundary", ["resume", "rotate", "scope", "unapplied", "multiple"])
def test_live_jpeg_delta_needs_a_confirmed_local_base(client, boundary):
    a, b = jpeg("red"), jpeg("blue")
    first = dict(type="image", media_id="a")
    with ExitStack() as stack:
        ws = stack.enter_context(client.websocket_connect(URL, headers=AUTH))
        ready = start(ws, dict(OPEN, optional=["jpeg_deflate_v1"]))
        ws.send_bytes(jpeg_upload(a, "a"))
        read(ws, "media.ready")
        window, n, revision = 1, 1, "r0"
        if boundary != "unapplied":
            _, applied = prefill(ws, 1, first, revision)
            revision = applied["revision"]
            n += 1
        if boundary == "resume":
            ws = stack.enter_context(client.websocket_connect(URL, headers=AUTH))
            start(ws, resume(ready, applied["event_id"]))
        if boundary == "rotate":
            window, n = 2, 1
            ws.send_json(
                dict(
                    type="window.rotate",
                    commit_id="rotate",
                    window=2,
                    base_revision=revision,
                    through_seq=0,
                    items=[],
                    media_ids=["a"],
                )
            )
            revision = read(ws, "window.ready")["revision"]
        if boundary in ("resume", "rotate", "multiple"):
            # Referencing an old object cannot promote it into a new writer's dictionary.
            parts = [first, first] if boundary == "multiple" else [first]
            ws.send_json(
                commit(
                    n,
                    window=window,
                    commit_id="again",
                    policy="none",
                    base_revision=revision,
                    items=[dict(item(n), parts=parts)],
                )
            )
            read(ws, "input.accepted")
            read(ws, "input.committed")
            revision = read(ws, "input.applied")["revision"]
            n += 1
        scope = "other" if boundary == "scope" else "view"
        ws.send_bytes(jpeg_upload(b, "b", base=a, window=window, scope=scope))
        second = dict(item(n), parts=[dict(type="image", media_id="b")])
        ws.send_json(commit(n, window=window, items=[second], base_revision=revision))
        read(ws, "input.accepted")
        assert read(ws, "media.missing")["media_ids"] == ["b"]


def test_jpeg_delta_size_identity_and_quota(monkeypatch):
    from trio_engine import live_media

    a, b = jpeg("red"), jpeg("blue") + b"\0" * 130000
    media = live_media.Media()
    media.bind_writer(True)
    assert media.put(*live_media.parse(jpeg_upload(a, "a"))) == "a"
    media.applied([dict(item(1), parts=[dict(type="image", media_id="a")])])
    head, body = live_media.parse(jpeg_upload(b, "b", base=a))
    for fields, suffix in [
        ({"total_bytes": len(b) - 1}, b""),
        ({"sha256": "0" * 64}, b""),
        ({}, b"extra"),
        ({"base_sha256": "0" * 64}, b""),
    ]:
        assert media.put(dict(head, **fields), body + suffix) is None
        assert media.reserved == len(a) and set(media.uploads) == set(media.identities) == {"a"}
    with pytest.raises(live_media.Fault, match="invalid_media_encoding"):
        media.put(dict(head, total_bytes=262145), body)
    monkeypatch.setattr(live_media, "MAX_MEDIA", len(a) + len(b) - 1)
    with pytest.raises(live_media.Fault, match="media_capacity"):
        media.put(head, body)
    assert media.reserved == len(a)
    monkeypatch.setattr(live_media, "MAX_MEDIA", len(a) + len(b))
    for _ in range(2):
        assert media.put(head, body) == "b"
        assert media.data["b"] == b and media.reserved == len(a) + len(b)
    with pytest.raises(live_media.Fault, match="media_conflict"):
        media.put(dict(head, sha256="0" * 64), body)
    assert media.data["b"] == b


@pytest.mark.parametrize(
    "invalid",
    [
        {"width": 1},
        {"height": 1},
        {"byte_length": 1},
        {"width": 320.0},
        {"sample_rate": 48000},
        {"channels": 2},
        {"channels": True},
        {"sample_start": 10, "sample_end": 1},
        {"sample_end": 331},
        {"sample_start": -1, "sample_end": 159},
        {"sample_start": None},
        {"sample_start": 2**53, "sample_end": 2**53 + 160},
    ],
)
def test_live_media_descriptors_match_source_and_cached_references(client, invalid):
    picture, clip = io.BytesIO(), io.BytesIO()
    Image.new("RGB", (320, 192), "blue").save(picture, format="JPEG")
    with wave.open(clip, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(160 * 2))
    # Force both resize and audio padding. Coordinates refer to the original bytes.
    image = dict(type="image", media_id="a", width=320, height=192, max_patches=8, byte_length=len(picture.getvalue()))
    audio = dict(type="audio", media_id="b", sample_rate=16000, channels=1, sample_start=10, sample_end=170)
    bad = [dict(image, **invalid), audio] if invalid.keys() & image.keys() else [image, dict(audio, **invalid)]
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws)
        ws.send_bytes(packet(picture.getvalue(), mime="image/jpeg"))
        read(ws, "media.ready")
        ws.send_bytes(packet(clip.getvalue(), key="b", mime="audio/wav"))
        read(ws, "media.ready")
        ws.send_json(commit(items=[dict(item(1), parts=[image, audio])], policy="none"))
        read(ws, "input.accepted")
        read(ws, "input.committed")
        read(ws, "input.applied")
        ws.send_json(commit(2, items=[dict(item(2), parts=bad)], policy="none", base_revision="r1"))
        read(ws, "input.accepted")
        error = read(ws, "error")
        assert error["code"] == "invalid_input" and error["committed_seq"] == 1
        assert len(client.worker.calls) == 1


def test_live_media_descriptor_failure_replays_and_preserves_window(client):
    stream = io.BytesIO()
    Image.new("RGB", (96, 64)).save(stream, format="PNG")
    part = dict(type="image", media_id="a", width=96, height=64)
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws)
        ws.send_bytes(packet(stream.getvalue()))
        read(ws, "media.ready")
        rotate = dict(
            type="window.rotate",
            window=2,
            commit_id="bad",
            base_revision="r0",
            items=[dict(item(1), parts=[dict(part, height=96)])],
            through_seq=1,
            media_ids=["a"],
        )
        for _ in range(2):
            ws.send_json(rotate)
            error = read(ws, "error")
            assert error["code"] == "invalid_input" and error["revision"] == "r0" and error["window"] == 1
        assert not client.worker.calls
        ws.send_json(dict(rotate, commit_id="ok", items=[dict(item(1), parts=[part])]))
        assert read(ws, "window.ready")["window"] == 2
        assert len(client.worker.calls) == 1


def clip(ws, key, start, pcm, rate=16000, **fields):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        wav.writeframes(pcm)
    ws.send_bytes(packet(stream.getvalue(), key=key, mime="audio/wav"))
    read(ws, "media.ready")
    return dict(
        dict(
            type="audio",
            source="microphone",
            channels=1,
            sample_rate=rate,
            media_id=key,
            audio_lane="mic-7",
            sample_start=start,
            sample_end=start + len(pcm) // 2,
        ),
        **fields,
    )


def span(part, start=None):
    return dict(
        media_id=part["media_id"],
        sample_start=part["sample_start"] if start is None else start,
        sample_end=part["sample_end"],
    )


def prefill(ws, n, part, base):
    msg = commit(n, policy="none", items=[dict(item(n), parts=[part])], base_revision=base)
    ws.send_json(msg)
    read(ws, "input.accepted")
    read(ws, "input.committed")
    return msg, read(ws, "input.applied")


@pytest.mark.parametrize("mode", ["silent", "reply"])
def test_audio_lookback_after_deciding_on_prefilled_input(client, mode):
    client.worker.mode = mode
    with client.websocket_connect(URL, headers=AUTH) as ws:
        ready = start(ws, dict(OPEN, required=["audio_lookback"]))
        a = clip(ws, "a", 0, bytes(6400))
        _, applied = prefill(ws, 1, a, "r0")
    with client.websocket_connect(URL, headers=AUTH) as ws:
        current = start(ws, resume(ready, applied["event_id"]))
        ws.send_json(commit(1, commit_id="decide", items=[], base_revision=current["revision"]))
        read(ws, "input.committed")
        read(ws, "response.started")
        cursor = read(ws, "input.applied")["event_id"]
        if mode == "reply":
            read(ws, "output.delta")
            cursor = read(ws, "output.item_done")["event_id"]
    # Resume without acknowledging the decision. Replay must not resample it.
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws, dict(resume(ready, cursor), commit_ids=["decide"]))
        done = read(ws, "response.done")
        assert done["outcome"] == ("silent" if mode == "silent" else "completed")
        assert "audio_windows" not in done["usage"]
        b = clip(ws, "b", 3200, bytes(6400), audio_lookback=[span(a)])
        ws.send_json(commit(2, policy="none", items=[dict(item(2), parts=[b])], base_revision=done["revision"]))
        read(ws, "input.accepted")
        if mode == "reply":
            assert read(ws, "error")["code"] == "invalid_input"
            assert len(client.worker.calls) == 2
        else:
            read(ws, "input.committed")
            assert read(ws, "input.applied")["usage"]["audio_windows"] == [{"from": 0, "fresh": 3200, "end": 6400}]
            assert len(client.worker.calls) == 3


def test_audio_lookback_after_silence_and_resume(client):
    # A 10 ms clip gets padded internally. Its borrowed samples must not include that padding.
    pcm = bytes(range(256)) * 150
    with client.websocket_connect(URL, headers=AUTH) as ws:
        ready = start(ws, dict(OPEN, optional=["audio_lookback", "future"]))
        assert "audio_lookback" in ready["capabilities"] and "future" not in ready["capabilities"]
        a = clip(ws, "a", 0, pcm[:28_800])
        prefill(ws, 1, a, "r0")
        b = clip(ws, "b", 14400, pcm[28800:29120], audio_lookback=[span(a)])
        client.worker.mode = "silent"
        ws.send_json(commit(2, base_revision="r1", items=[dict(item(2), parts=[b])]))
        for name in ("input.accepted", "input.committed", "response.started", "input.applied"):
            read(ws, name)
        done = read(ws, "response.done")
        assert done["outcome"] == "silent"
        assert done["usage"]["audio_new_samples"] == 160
        assert done["usage"]["audio_lookback_samples"] == 14400
        with client.websocket_connect(URL, headers=AUTH) as new:
            rebound = start(new, resume(ready, done["event_id"]))
            assert "audio_lookback" in rebound["capabilities"]
            c = clip(new, "c", 14560, pcm[29120:], audio_lookback=[span(a, 3200), span(b)])
            msg, applied = prefill(new, 3, c, done["revision"])
            usage = applied["usage"]
            assert usage["audio_windows"] == [{"from": 3200, "fresh": 14560, "end": 19200}]
            assert usage["audio_positions"] == 7
            assert usage["audio_new_samples"] == 4640 and usage["audio_lookback_samples"] == 11360
            new.send_json(msg)
            assert read(new, "input.applied") == applied
            assert len(client.worker.calls) == 3
            originals = [((samples * 32768).astype("<i2").tobytes()) for samples, _ in client.worker.audio]
            assert originals == [pcm[:28800], pcm[:29120], pcm[6400:]]
            assert len(set(client.worker.calls[-1][1]["audio"])) == 3


@pytest.mark.parametrize(
    "failure",
    [
        "wrong_lane",
        "source",
        "gap",
        "overlap",
        "rate",
        "order",
        "slice",
        "bound",
        "action",
        "cancel",
        "upload",
        "missing",
        "same_commit",
    ],
)
def test_audio_lookback_requires_contiguous_committed_speech(client, failure):
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws, dict(OPEN, required=["audio_lookback"]))
        a = clip(ws, "a", 0, bytes(16_000))
        b = clip(ws, "b", 8000, bytes(8_000))
        prefill(ws, 1, a, "r0")
        revision = "r2"
        if failure in ("action", "cancel"):
            if failure == "cancel":
                client.worker.mode = "cancel"
            ws.send_json(commit(2, base_revision="r1", items=[dict(item(2), parts=[b])]))
            for event in (
                "input.accepted",
                "input.committed",
                "response.started",
                "input.applied",
                "output.delta",
            ):
                delta = read(ws, event)
            if failure == "cancel":
                ws.send_json(dict(type="response.cancel", response_id=delta["response_id"]))
            else:
                read(ws, "output.item_done")
            revision = read(ws, "response.done")["revision"]
        elif failure in ("upload", "same_commit"):
            revision = "r1"
        else:
            prefill(ws, 2, b, "r1")
        refs = [span(a), span(b)]
        first = {"gap": 12001, "overlap": 11999}.get(failure, 12000)
        c = clip(
            ws,
            "c",
            first,
            bytes(8002 if failure == "bound" else 8000),
            rate=24000 if failure == "rate" else 16000,
            audio_lookback=refs,
        )
        if failure == "wrong_lane":
            c["audio_lane"] = "other"
        if failure == "source":
            c["source"] = "other"
        if failure == "order":
            refs.reverse()
        if failure == "slice":
            refs[0]["sample_end"] -= 1
        if failure == "missing":
            refs[1]["media_id"] = "other"
        n = 2 if revision == "r1" else 3
        parts = [b, c] if failure == "same_commit" else [c]
        ws.send_json(commit(n, base_revision=revision, items=[dict(item(n), parts=parts)], policy="none"))
        read(ws, "input.accepted")
        error = read(ws, "error")
        assert error["code"] == "invalid_input" and error["revision"] == revision
        assert len(client.worker.calls) == n - 1


def test_audio_lookback_reused_id_is_bound_to_the_correct_interval(client):
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws, dict(OPEN, optional=["audio_lookback"]))
        a = clip(ws, "same", 0, bytes(3200))
        prefill(ws, 1, a, "r0")
        b = dict(a, sample_start=1600, sample_end=3200, audio_lookback=[span(a)])
        _, applied = prefill(ws, 2, b, "r1")
        assert applied["usage"]["audio_new_samples"] == 1600
        assert applied["usage"]["audio_lookback_samples"] == 1600
        assert len(set(client.worker.calls[-1][1]["audio"])) == 2
        c = dict(b, sample_start=3200, sample_end=4800)
        ws.send_json(commit(3, base_revision="r2", items=[dict(item(3), parts=[c])]))
        read(ws, "input.accepted")
        assert read(ws, "error")["code"] == "invalid_input"


def test_audio_lookback_must_be_negotiated_and_does_not_cross_rotation(client):
    with client.websocket_connect(URL, headers=AUTH) as ws:
        assert "audio_lookback" not in start(ws)["capabilities"]
        a = clip(ws, "a", 0, bytes(6400))
        ws.send_json(commit(items=[dict(item(1), parts=[a])]))
        read(ws, "input.accepted")
        assert read(ws, "error")["code"] == "invalid_input"
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws, dict(OPEN, optional=["audio_lookback"]))
        a = clip(ws, "a", 0, bytes(6400))
        prefill(ws, 1, a, "r0")
        b = clip(ws, "b", 3200, bytes(6400), audio_lookback=[span(a)])
        rotate = dict(
            type="window.rotate",
            window=2,
            commit_id="switch",
            base_revision="r1",
            items=[dict(item(1), parts=[b])],
            through_seq=1,
            media_ids=["a", "b"],
        )
        ws.send_json(rotate)
        assert read(ws, "error")["code"] == "invalid_input"
        ws.send_json(dict(rotate, commit_id="next", items=[dict(item(1), parts=[a])]))
        assert read(ws, "window.ready")["window"] == 2
        ws.send_json(commit(2, window=2, base_revision="r2", items=[dict(item(2), parts=[b])]))
        read(ws, "input.accepted")
        assert read(ws, "error")["code"] == "invalid_input"


def test_media_gap_repair_conflicts_rotation_and_isolation(client):
    stream = io.BytesIO()
    Image.new("RGB", (96, 96), "blue").save(stream, format="PNG")
    raw = stream.getvalue()
    visual = dict(item(1), parts=[dict(type="image", media_id="a")])
    with client.websocket_connect(URL, headers=AUTH) as ws:
        ready = start(ws)
        ws.send_bytes(packet(raw, digest="0" * 64))
        assert read(ws, "error")["code"] == "digest_mismatch"
        ws.send_bytes(packet(raw, 3))
        ws.send_bytes(packet(raw, 3))
        ws.send_bytes(packet(raw, 2))
        assert read(ws, "error")["code"] == "media_conflict"
        msg = commit(items=[visual], policy="none", max_queue_ms=500)
        ws.send_json(msg)
        read(ws, "input.accepted")
        assert read(ws, "media.missing")["ranges"] == {"a": [[0, 3]]}
        assert not client.worker.calls
        ws.send_json(msg)
        read(ws, "input.accepted")
        time.sleep(0.01)
        ws.send_bytes(packet(raw, 0, 3))
        read(ws, "media.ready")
        read(ws, "input.committed")
        read(ws, "input.applied")
        rotate = dict(
            type="window.rotate",
            window=2,
            commit_id="rot",
            base_revision="r1",
            items=[visual],
            through_seq=1,
            media_ids=["a"],
        )
        ws.send_json(dict(rotate, commit_id="large", instructions="x" * 5000))
        err = read(ws, "error")
        assert err["revision"] == "r1" and err["code"] == "context_exhausted"
        ws.send_json(rotate)
        switched = read(ws, "window.ready")
        assert switched["window"] == 2
        assert client.worker.calls[-1][1] == client.worker.calls[0][1]
        ws.send_json(commit(2, base_revision="r2"))
        assert read(ws, "error")["code"] == "stale_window"
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws, dict(resume(ready, switched["event_id"] - 1), commit_ids=["rot"]))
        assert read(ws, "window.ready")["revision"] == "r2"
        ws.send_json(rotate)
        assert read(ws, "window.ready")["event_id"] == switched["event_id"]
        assert len(client.worker.calls) == 2
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws)
        ws.send_json(commit(items=[visual]))
        read(ws, "input.accepted")
        assert read(ws, "media.missing")["media_ids"] == ["a"]


def test_rejected_resume_does_not_unbind_live_writer(client):
    with client.websocket_connect(URL, headers=AUTH) as ws:
        ready = start(ws)
        for fields, code in [
            ({"commit_ids": [None]}, "invalid_id"),
            ({"revision": "r99"}, "revision_conflict"),
            ({"event_id": 1}, "invalid_integer"),
        ]:
            with client.websocket_connect(URL, headers=AUTH) as rejected:
                rejected.send_json(dict(resume(ready), **fields))
                assert read(rejected, "error")["code"] == code
        ws.send_json(commit(policy="none"))
        for k in ("input.accepted", "input.committed", "input.applied"):
            assert read(ws, k)["writer_id"] == ready["writer_id"]


def test_retries_cannot_rewrite_input_after_deadline(client):
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws)
        msg = commit(max_queue_ms=0)
        ws.send_json(msg)
        read(ws, "input.accepted")
        error = read(ws, "error")
        assert error["code"] == "deadline_exceeded" and error["committed"] is False
        ws.send_json(dict(msg, max_queue_ms=100))
        assert read(ws, "error")["code"] == "commit_conflict"
        assert not client.worker.calls


def test_old_media_reupload_verifies_identity_after_rotation(client):
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws)
        ws.send_bytes(packet(b"original"))
        read(ws, "media.ready")
        ws.send_json(dict(type="window.rotate", base_revision="r0", window=2, commit_id="rot", items=[]))
        assert read(ws, "window.ready")["window"] == 2
        ws.send_bytes(packet(b"different", window=2))
        assert read(ws, "error")["code"] == "media_conflict"
        ws.send_bytes(packet(b"original", window=2))
        assert read(ws, "media.ready")["window"] == 2
        assert not client.worker.calls


WINDOWED = dict(OPEN, optional=["window_retention"])


def rotate(window, revision):
    return dict(type="window.rotate", commit_id=f"{window}:rotate", window=window + 1, base_revision=revision)


@pytest.mark.parametrize("client", [True], indirect=True)
@pytest.mark.parametrize("boundary", ["resume", "rotate"])
def test_windowed_jpeg_repair_after_cancel(client, boundary):
    client.worker.mode = "cancel"
    a, b, c = map(jpeg, ["red", "blue", "green"])
    first, second, third = ["image/jpeg:" + hashlib.sha256(raw).hexdigest() for raw in (a, b, c)]

    def visual(window, n, key, revision, policy="none"):
        image = dict(item(n), parts=[dict(type="image", media_id=key)])
        return commit(n, window=window, commit_id=f"{window}:{n}", base_revision=revision, items=[image], policy=policy)

    with ExitStack() as stack:
        ws = stack.enter_context(client.websocket_connect(URL, headers=AUTH))
        ready = start(ws, dict(OPEN, required=["window_retention", "jpeg_deflate_v1"]))
        ws.send_bytes(jpeg_upload(a, first))
        read(ws, "media.ready")
        credits = ws.receive_json()
        ws.send_json(visual(1, 1, first, "r0"))
        read(ws, "input.accepted")
        read(ws, "input.committed")
        applied = read(ws, "input.applied")

        ws.send_bytes(jpeg_upload(b, second, base=a))
        assert read(ws, "media.ready")["media_id"] == second
        flow = ws.receive_json()
        assert flow["available_bytes"] == credits["available_bytes"] - len(b)
        assert flow["available_objects"] == credits["available_objects"] - 1
        ws.send_json(visual(1, 2, second, applied["revision"], "required"))
        for kind in ("input.accepted", "input.committed", "response.started", "input.applied", "output.delta"):
            event = read(ws, kind)
        cancel = dict(type="response.cancel", response_id=event["response_id"])
        ws.send_json(cancel)
        done = read(ws, "response.done")
        assert done["outcome"] == "cancelled"

        window, n, revision = 1, 3, done["revision"]
        if boundary == "resume":
            ws = stack.enter_context(client.websocket_connect(URL, headers=AUTH))
            resumed = start(ws, dict(resume(ready, done["event_id"]), commit_ids=["1:2"]))
            assert resumed["settled_commit_ids"] == ["1:2"]
            done = dict(done, writer_id=resumed["writer_id"])
        else:
            ws.send_json(dict(rotate(1, revision), media_ids=[second]))
            window, n, revision = 2, 1, read(ws, "window.ready")["revision"]
        ws.send_json(cancel)
        assert read(ws, "response.done") == done

        request = visual(window, n, third, revision)
        ws.send_json(request)
        read(ws, "input.accepted")
        ws.send_bytes(jpeg_upload(c, third, base=b, window=window))
        assert read(ws, "media.missing")["media_ids"] == [third]
        ws.send_bytes(jpeg_upload(c, third, window=window))
        read(ws, "media.ready")
        ws.send_json(request)
        read(ws, "input.accepted")
        read(ws, "input.committed")
        result = read(ws, "input.applied")
        ws.send_json(request)
        assert read(ws, "input.applied") == result
        assert len(client.worker.calls) == 3


def test_window_retention_crosses_session_limits(client):
    with client.websocket_connect(URL, headers=AUTH) as ws:
        ready = start(ws, WINDOWED)
        assert "window_retention" in ready["capabilities"]
        assert ready["limits"]["max_commits"] == 8192
        revision = "r0"
        for window in range(1, 130):
            if window <= 8:
                for i in range(1024):
                    image = io.BytesIO()
                    Image.new("RGB", (8, 8), (window, i // 256, i % 256)).save(image, format="PNG")
                    raw = image.getvalue()
                    key = "image/png:" + hashlib.sha256(raw).hexdigest()
                    ws.send_bytes(packet(raw, key=key, window=window))
                    assert read(ws, "media.ready")["media_id"] == key
            for n in range(1, 64):
                ws.send_json(commit(n, commit_id=f"{window}:{n}", policy="none", window=window, base_revision=revision))
                read(ws, "input.accepted")
                read(ws, "input.committed")
                revision = read(ws, "input.applied")["revision"]
            ws.send_json(rotate(window, revision))
            revision = read(ws, "window.ready")["revision"]
        assert revision == "r8256"
        flow = ws.receive_json()
        assert flow["available_commits"] == 8192 and flow["available_objects"] == 1024
        image = io.BytesIO()
        Image.new("RGB", (96, 96), "blue").save(image, format="PNG")
        raw = image.getvalue()
        key = "image/png:" + hashlib.sha256(raw).hexdigest()
        ws.send_bytes(packet(raw, key=key, window=130))
        assert read(ws, "media.ready")["window"] == 130
        visual = dict(item(1), parts=[dict(type="image", media_id=key)])
        ws.send_json(commit(commit_id="130:1", window=130, policy="none", base_revision=revision, items=[visual]))
        read(ws, "input.accepted")
        read(ws, "input.committed")
        assert read(ws, "input.applied")["revision"] == "r8257"
        assert len(client.worker.calls) == 129 * 63 + 1


def test_window_retention_lost_rotation_and_expired_keys(client, monkeypatch):
    monkeypatch.setattr("trio_engine.live_protocol.MAX_ITEMS", 2)
    with client.websocket_connect(URL, headers=AUTH) as ws:
        ready = start(ws, dict(OPEN, required=["window_retention"]))
        msg = commit(commit_id="1:a")
        ws.send_json(msg)
        for kind in (
            "input.accepted",
            "input.committed",
            "response.started",
            "input.applied",
            "output.delta",
            "output.item_done",
        ):
            read(ws, kind)
        done = read(ws, "response.done")
        assert ws.receive_json()["available_commits"] == 1
        retry = commit(2, commit_id="1:b", base_revision="r2", max_queue_ms=0)
        ws.send_json(retry)
        cursor = read(ws, "input.accepted")["event_id"]
        assert read(ws, "error")["code"] == "deadline_exceeded"
        flow = ws.receive_json()
        assert flow["available_commits"] == 0 and flow["available_batches"] > 0
        ws.send_json(dict(retry, commit_id="1:c"))
        assert read(ws, "error")["code"] == "history_capacity"
        ws.send_json(dict(rotate(1, "r1"), commit_id="1:bad"))
        assert read(ws, "error")["code"] == "revision_conflict"
        rot = rotate(1, "r2")
        ws.send_json(rot)
        read(ws, "window.ready")  # Client lost this ACK before persisting its cursor.
        client.worker.owner = None
        with client.websocket_connect(URL, headers=AUTH) as other:
            resumed = start(other, dict(resume(ready, cursor), revision="r2", commit_ids=["1:a", "1:rotate"]))
            assert resumed["recovery"] == "history"
            assert resumed["settled_commit_ids"] == ["1:a", "1:rotate"]
            ack = read(other, "window.ready")
            assert ack["revision"] == "r3"
            for original, expected in [(rot, ack), (msg, done)]:
                other.send_json(original)
                assert read(other, expected["type"]) == dict(expected, writer_id=resumed["writer_id"])
                other.send_json(dict(original, max_tokens=5))
                assert read(other, "error")["code"] == "commit_conflict"
            other.send_json(dict(retry, max_queue_ms=10))
            assert read(other, "error")["code"] == "commit_conflict"
            other.send_json(dict(msg, writer_id=ready["writer_id"]))
            assert read(other, "error")["code"] == "stale_writer"
            other.send_json(rotate(2, "r3"))
            read(other, "window.ready")
            for stale in (
                msg,
                rot,
                retry,
                dict(msg, window=3, base_revision="r4"),
                dict(rot, window=4, base_revision="r4"),
            ):
                other.send_json(stale)
                assert read(other, "error")["code"] == "stale_window"
            omitted = dict(msg, base_revision="r4", commit_id="3:a")
            del omitted["window"]
            other.send_json(omitted)
            assert read(other, "error")["code"] == "stale_window"
            assert len(client.worker.calls) == 1
            other.send_json(dict(omitted, window=3, policy="none"))
            read(other, "input.accepted")
            read(other, "input.committed")
            assert read(other, "input.applied")["revision"] == "r5"


def test_window_retention_binds_id_to_mime_and_content(client, monkeypatch):
    monkeypatch.setattr("trio_engine.live_media.MAX_ITEMS", 1)
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws, WINDOWED)
        key = "image/png:" + hashlib.sha256(b"original").hexdigest()
        ws.send_bytes(packet(b"original", key=key))
        read(ws, "media.ready")
        ws.send_json(rotate(1, "r0"))
        read(ws, "window.ready")
        for raw, mime in [(b"different", "image/png"), (b"original", "image/jpeg")]:
            ws.send_bytes(packet(raw, key=key, window=2, mime=mime))
            assert read(ws, "error")["code"] == "media_conflict"
        ws.send_bytes(packet(b"original", key=key, window=2))
        read(ws, "media.ready")
        other = "image/png:" + hashlib.sha256(b"another").hexdigest()
        ws.send_bytes(packet(b"another", key=other, window=2))
        assert read(ws, "media.ready")["media_id"] == other


def test_legacy_exhaustion_reports_real_credits(client, monkeypatch):
    monkeypatch.setattr("trio_engine.live_protocol.MAX_ITEMS", 1)
    monkeypatch.setattr("trio_engine.live_media.MAX_ITEMS", 1)
    with client.websocket_connect(URL, headers=AUTH) as ws:
        ready = start(ws)
        assert "window_retention" not in ready["capabilities"]
        ws.send_bytes(packet(b"original"))
        read(ws, "media.ready")
        assert ws.receive_json()["available_objects"] == 0
        ws.send_json(dict(rotate(1, "r0"), commit_id="rot"))
        ack = read(ws, "window.ready")
        flow = ws.receive_json()
        assert flow["available_objects"] == flow["available_commits"] == flow["available_batches"] == 0
        ws.send_json(dict(rotate(1, "r0"), commit_id="rot"))
        assert read(ws, "window.ready") == ack
        ws.send_bytes(packet(b"original", window=2))
        read(ws, "media.ready")
        ws.send_bytes(packet(b"new", window=2, key="b"))
        assert read(ws, "error")["code"] == "media_capacity"


def test_window_retention_rotation_reserve_is_bounded_and_retryable(client, monkeypatch):
    monkeypatch.setattr("trio_engine.live_protocol.MAX_ITEMS", 1)
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws, WINDOWED)
        ws.send_json(commit(commit_id="1:a", policy="none"))
        read(ws, "input.accepted")
        read(ws, "input.committed")
        read(ws, "input.applied")
        assert ws.receive_json()["available_rotations"] == 8
        for n in range(12):
            ws.send_json(dict(rotate(1, "r0"), commit_id=f"1:bad{n}"))
            assert read(ws, "error")["code"] == "revision_conflict"
            assert ws.receive_json()["available_rotations"] == 8
        for n in range(7):
            ws.send_json(dict(rotate(1, "r1"), commit_id=f"1:expired{n}", max_queue_ms=0))
            assert read(ws, "error")["code"] == "deadline_exceeded"
            assert ws.receive_json()["available_rotations"] == 7 - n
        rot = dict(rotate(1, "r1"), media_ids=["image/png:" + hashlib.sha256(b"new").hexdigest()])
        ws.send_json(rot)
        assert read(ws, "media.missing")["media_ids"] == rot["media_ids"]
        assert ws.receive_json()["available_rotations"] == 0
        ws.send_json(dict(rot, commit_id="1:another"))
        assert read(ws, "error")["code"] == "history_capacity"
        ws.send_json(dict(rot, media_ids=[]))
        assert read(ws, "error")["code"] == "commit_conflict"
        ws.send_bytes(packet(b"new", key=rot["media_ids"][0]))
        read(ws, "media.ready")
        ws.send_json(rot)
        assert read(ws, "window.ready")["revision"] == "r2"
        flow = ws.receive_json()
        assert flow["available_commits"] == 1 and flow["available_rotations"] == 9


def test_window_retention_explicit_track_binding(client):
    stream = io.BytesIO()
    Image.new("RGB", (96, 96)).save(stream, format="PNG")
    raw = stream.getvalue()
    key = "1:track:selected-frame"
    with client.websocket_connect(URL, headers=AUTH) as ws:
        start(ws, WINDOWED)
        ws.send_bytes(packet(raw, key=key))
        read(ws, "media.ready")
        ws.send_bytes(packet(raw[::-1], key=key))
        assert read(ws, "error")["code"] == "media_conflict"
        ws.send_json(dict(rotate(1, "r0"), media_ids=[key]))
        read(ws, "window.ready")
        visual = dict(item(1), parts=[dict(type="image", media_id=key)])
        ws.send_json(commit(commit_id="2:view", window=2, base_revision="r1", items=[visual], policy="none"))
        read(ws, "input.accepted")
        read(ws, "input.committed")
        read(ws, "input.applied")
        ws.send_json(rotate(2, "r2"))
        read(ws, "window.ready")
        for data in (raw, raw[::-1]):
            ws.send_bytes(packet(data, key=key, window=3))
            assert read(ws, "error")["code"] == "stale_window"
        ws.send_bytes(packet(raw, key="3:track:selected-frame", window=3))
        assert read(ws, "media.ready")["window"] == 3
