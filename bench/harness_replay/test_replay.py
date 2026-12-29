"""CPU-only reader, native accounting and optional real Taco capture tests."""

import asyncio
import base64
import gzip
import io
import json
import os
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import Projection, load, native, ownership, replay

HERE = Path(__file__).resolve().parent


def miniature(path):
    events = [
        dict(seq=1, at_ms=0, role="user"),
        dict(seq=2, at_ms=1, role="assistant"),
        dict(seq=3, at_ms=2, role="computer"),
        dict(seq=4, at_ms=4, role="developer"),
        dict(seq=5, at_ms=4, role="user"),
    ]

    def user(*entries):
        return dict(role="user", content=[dict(type="text", text=json.dumps(e)) for e in entries])

    first = [dict(role="system", content="Wait or inspect."), user(events[0])]
    second = first + [dict(role="assistant", content="inspect"), user(events[2])]
    cuts = [
        dict(cut=1, at_ms=0, epoch=1, delta=[1], messages=first, limit=12, expected="inspect"),
        dict(cut=3, at_ms=2, epoch=1, delta=[3], messages=second, limit=12, expected="[]"),
        dict(cut=5, at_ms=4, epoch=2, delta=[4, 5], messages=[first[0], user(*events[3:])], limit=12, expected="[]"),
    ]
    path.write_bytes(gzip.compress(json.dumps(dict(revision="fixture", events=events, cuts=cuts)).encode()))
    return path


def test_cli_without_taco(tmp_path):
    path = miniature(tmp_path / "tiny.gz")
    trace, _, _ = load(path)
    jpeg, clip = io.BytesIO(), io.BytesIO()
    Image.new("RGB", (320, 180)).save(jpeg, "JPEG")
    with wave.open(clip, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        stream.writeframes(bytes(8000))
    for cut in trace["cuts"][:2]:
        cut["messages"][1]["content"].extend(
            [
                dict(
                    type="image_url",
                    image_url=dict(url="data:image/jpeg;base64," + base64.b64encode(jpeg.getvalue()).decode()),
                ),
                dict(
                    type="input_audio",
                    input_audio=dict(data="data:audio/wav;base64," + base64.b64encode(clip.getvalue()).decode()),
                ),
            ]
        )
    path.write_bytes(gzip.compress(json.dumps(trace).encode()))
    report = json.loads(subprocess.check_output([sys.executable, HERE / "replay.py", path]))
    assert report["mode"] == "offline" and "latency_ms" not in report
    assert report["offered"] == 3
    first, second, third = report["cuts"]
    assert [first["expected"], second["expected"]] == ["action", "silent"]
    assert first["images"] == second["images"] == [[320, 180]]
    assert first["audio_ms"] == second["audio_ms"] == [250]
    assert not third["images"] and not third["audio_ms"]
    assert second["trigger"] == {"computer": 1}
    assert second["rendered_utf8_bytes_by_role"]["assistant"] == len("inspect")
    assert third["epoch"] == 2 and "assistant" not in third["rendered_utf8_bytes_by_role"]
    assert third["trigger"] == {"user": 1, "developer": 1}


@pytest.mark.parametrize("fault", ["missing", "future", "order", "double"])
def test_bad_trace(tmp_path, fault):
    path = miniature(tmp_path / "bad.gz")
    trace, _, _ = load(path)
    if fault == "missing":
        trace["cuts"][-1]["delta"].pop()
    elif fault == "future":
        trace["events"][-1]["at_ms"] += 1
    elif fault == "order":
        trace["events"].reverse()
    else:
        trace["cuts"][-1]["delta"].append(4)
    path.write_bytes(gzip.compress(json.dumps(trace).encode()))
    with pytest.raises(ValueError):
        load(path)


def test_no_external_worker(monkeypatch):
    monkeypatch.setitem(sys.modules, "trio_engine.mimo_live", None)
    with pytest.raises(SystemExit, match="Native Trio MiMo worker unavailable"):
        native(Path("/missing"), 8192)


@pytest.mark.parametrize(
    "context,kwargs,expected", [(32768, {}, 512), (32768, {"batch": 1024}, 1024), (256, {"batch": 1024}, 256)]
)
def test_batch_limit(monkeypatch, context, kwargs, expected):
    def worker(path, tok, encoder, **options):
        return SimpleNamespace(backend="native", model=SimpleNamespace(encode=encoder), **options)

    tok = SimpleNamespace(from_file=lambda path: object())
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=tok))
    monkeypatch.setitem(sys.modules, "trio_engine.mimo_live", SimpleNamespace(NativeExecutor=worker))
    monkeypatch.setitem(sys.modules, "trio_engine.models.mimo_media", SimpleNamespace(Encoders=lambda path: object()))
    assert native(Path("/missing"), context, **kwargs).batch == expected


def test_invalid_batch_limit():
    with pytest.raises(ValueError, match="batch must be positive"):
        native(Path("/missing"), 32768, batch=0)


def test_media_roles_and_page_accounting():
    parts = [("template", "#"), ("developer", "d"), ("user", "<|image_pad|>"), ("computer", "done")]
    text = "".join(p for _, p in parts)
    encoding = SimpleNamespace(ids=[1, 2, 3, 4], offsets=[(0, 1), (1, 2), (2, 15), (15, 19)])
    probe = Projection()
    probe.advance([1, 2, 10, 11, 12, 4], 4)
    assert ownership(text, parts, encoding, probe.tokens, 10) == ["template", "developer", *["user"] * 3, "computer"]
    assert probe.compare([1, 2, 10, 11, 12, 6], 0) == dict(
        common=5, removed=1, added=1, partial=1, eligible=4, missed=4, extra_hit=0
    )
    with pytest.raises(ValueError, match="missing media"):
        ownership(text, parts, encoding, [1, 2, 3, 4], 10)


class CPUStub:
    backend = "test"

    def __init__(self):
        self.stats = {}
        self.model = SimpleNamespace(c={"vocab_size": 256}, tpp=4)
        self.tokenizer = self
        self.inputs = []

    def encode(self, text, add_special_tokens):
        return SimpleNamespace(ids=list(text.encode("ascii")), offsets=[(i, i + 1) for i in range(len(text))])

    async def generate(self, text, media, keys, *, limit, request_id, owner):
        self.inputs.append(text)
        self.tokens = self.encode(text, False).ids + [1, 2]
        self.stats[request_id] = dict(
            prompt_tokens=len(text),
            cached_tokens=4 if request_id == "3" else 0,
            generated_tokens=2,
            finish_reason="length" if request_id == "5" else "stop",
            engine_prefill_ms=1,
            first_token_ms=1,
            decode_ms=1,
        )
        yield "other" if request_id == "1" else "[]", 1
        yield "", 1


def test_generated_text_never_reenters_recorded_history(tmp_path):
    worker = CPUStub()
    result = asyncio.run(replay(miniature(tmp_path / "probe.gz"), worker))
    assert "other" not in worker.inputs[1] and worker.inputs[1].count("inspect") == 2
    assert result["exact_matches"] == 1 and result["truncated"] == 1
    for row in result["cuts"]:
        assert sum(row["uncached_by_role"].values()) == row["uncached_tokens"]
        assert sum(row["cached_by_role"].values()) == row["cached_tokens"]
        assert row["cached_tokens"] + row["uncached_tokens"] == row["prompt_tokens"]


@pytest.mark.skipif("TACO_TRACE" not in os.environ, reason="requires a locally captured fixture")
def test_taco_trace():
    report = asyncio.run(replay(Path(os.environ["TACO_TRACE"])))
    assert report["events"] == {"user": 12, "assistant": 5, "computer": 3, "developer": 1}
    rows = report["cuts"]
    assert rows[4]["audio_ms"] == [250, 500, 750, 1000, 1000]
    assert [r["fresh_audio_ms"] for r in rows[:5]] == [250] * 5
    assert rows[4]["images"] == [(1024, 662)]
    assert rows[6]["trigger"] == {"user": 2}
    assert rows[7]["trigger"] == {"computer": 1, "developer": 1, "user": 1}
    assert rows[8]["images"] == rows[7]["images"] + [(1334, 864)]
    assert [r["epoch"] for r in rows[-3:]] == [2, 3, 3]
    assert rows[-1]["trigger"] == {"computer": 1}


def test_live_eos_rewrites_only_the_silence_contract(tmp_path):
    path = miniature(tmp_path / "eos.gz")
    trace, _, _ = load(path)
    for cut in trace["cuts"]:
        cut["messages"][0]["content"] = "空回复必须用 [] 表示。无需操作只输出 []。静默只写 []。"
    trace["cuts"][1]["messages"][2]["content"] = "[]"
    trace["cuts"][1]["messages"][-1]["content"].append(dict(type="text", text="literal []"))
    path.write_bytes(gzip.compress(json.dumps(trace).encode()))

    class Quiet(CPUStub):
        def encode(self, text, add_special_tokens):
            return super().encode("x" * len(text), add_special_tokens)

        async def generate(self, text, media, keys, *, limit, request_id, owner):
            async for _ in super().generate(text, media, keys, limit=limit, request_id=request_id, owner=owner):
                pass
            self.tokens = self.tokens[:-2] + [151645]
            stats = self.stats[request_id]
            stats.update(generated_tokens=1, finish_reason="stop", decode_ms=0)
            if request_id != "5":
                stats["first_eos_id"] = 151645
            yield "", 1

    worker = Quiet()
    result = asyncio.run(replay(path, worker, live_eos=True))
    assert result["live_eos"] and result["silent_on_action"] == 1
    assert [row["exact_match"] for row in result["cuts"]] == [False, True, False]
    assert "只输出 []" not in worker.inputs[0] and "空回复必须用 []" not in worker.inputs[0]
    assert "<|im_start|>assistant\n<think></think><|im_end|>" in worker.inputs[1]
    assert "literal []" in worker.inputs[1]
    assert load(path)[0] == trace


@pytest.mark.parametrize(
    "mode,online,folded",
    [
        ("0", False, False),
        ("unknown", False, False),
        ("1", True, False),
        ("fold4", True, True),
        ("fold4-b3", True, True),
    ],
)
def test_native_prefill_metadata(tmp_path, monkeypatch, capsys, mode, online, folded):
    import replay as cli

    async def run(*args, **kwargs):
        return {}

    (tmp_path / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["replay", "unused", "--native", str(tmp_path)])
    monkeypatch.setenv("TRIO_MIMO_ONLINE_PREFILL", mode)
    monkeypatch.setattr(cli, "native", lambda *a, **kw: SimpleNamespace(batch=1024, shutdown=lambda: None))
    monkeypatch.setattr(cli, "replay", run)
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["online_prefill_requested"] is online and result["fold4_requested"] is folded
    assert result["fold4_b3_requested"] is (mode == "fold4-b3")
