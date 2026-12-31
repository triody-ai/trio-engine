"""Exercise the native live worker on real hybrid pages and a tiny packed checkpoint."""

import asyncio
import json

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from support.mimo import checkpoint, run
from trio_engine.mimo import build
from trio_engine.mimo_live import NativeExecutor, Turn


@pytest.fixture
def worker(tmp_path):
    config, weights = checkpoint(tmp_path, packed=True)
    config.update(image_token_id=50, audio_token_id=51)
    (tmp_path / "config.json").write_text(json.dumps(config))
    tokenizer = Tokenizer(WordLevel({str(i): i for i in range(config["vocab_size"])}))

    def encode(kind, value):
        return weights["model.embed_tokens.weight"][value]

    executor = NativeExecutor(
        tmp_path,
        tokenizer,
        encode,
        context=256,
        memory=32 << 20,
        sessions=1,
        batch=4,
        device="cpu",
        dtype=torch.float32,
        eos=(),
    )
    try:
        yield executor
    finally:
        executor.shutdown()


def test_project_long_history_keeps_attachment_order_and_identity(worker):
    model = worker.model
    prefix = [3, 7] * 16384
    ids = prefix + [51, 50, 9, 51]
    media = {"image": [[19, 20]], "audio": [[8], [8]]}
    keys = {"image": ["screen"], "audio": ["voice", "voice"]}
    first = model.next_id
    expected = prefix + [first, first + 1, first + 2, 9, first]
    for encoded in (3, 0):
        turn = Turn()
        assert model.project(ids, media, keys, turn, len(expected)) == expected
        assert turn.stats["encoded_positions"] == encoded
        assert turn.spans == [
            (len(prefix), range(first, first + 1), "audio", [8]),
            (len(prefix) + 1, range(first + 1, first + 3), "image", [19, 20]),
            (len(prefix) + 4, range(first, first + 1), "audio", [8]),
        ]
    assert ids == prefix + [51, 50, 9, 51]
    with pytest.raises(ValueError, match="live context exhausted"):
        model.project(ids, media, keys, Turn(), len(expected) - 1)


def test_project_validates_before_encoding_and_owns_text(worker):
    model = worker.model
    ids = [7, 3] * 1024
    tokens = model.project(ids, {}, {}, Turn(), len(ids))
    assert tokens == ids and tokens is not ids
    media = {"image": [[19]]}
    keys = {"image": ["screen"]}
    for prompt, error in (
        ([50, 50, -1], "prompt token"),
        ([50, model.c["vocab_size"]], "prompt token"),
        ([50, 2**128], "prompt token"),
        ([50] * 1024, "placeholder"),
        ([50, 51], "placeholder"),
        (ids, "placeholder"),
    ):
        turn = Turn()
        with pytest.raises(ValueError, match=error):
            model.project(prompt, media, keys, turn, 256)
        assert not turn.spans and not turn.held and not model.identities


def test_project_preserves_custom_sequence_and_token_behavior(worker):
    class Prompt(list):
        def index(self, *args):
            raise AssertionError("only built-in lists support the fast path")

    class Token(int):
        __hash__ = None

    model = worker.model
    turn = Turn()
    tokens = model.project(Prompt([1, 50, 2]), {"image": [[19]]}, {"image": ["screen"]}, turn, 3)
    assert tokens == [1, turn.spans[0][1].start, 2]
    with pytest.raises(TypeError, match="unhashable"):
        model.project([Token(7)], {}, {}, Turn(), 1)


def test_retained_exact_prefix_and_media_identity(worker, tmp_path):
    async def reply(name, prefix, key, image, owner):
        stream = worker.generate(
            prefix,
            {"image": [image], "audio": [[8, 9]]},
            {"image": [key], "audio": ["voice"]},
            limit=2,
            request_id=name,
            owner=owner,
        )
        return [int(text) async for text, _ in stream]

    async def exercise():
        prompt = [3, 50, 51, 7]
        history = [3, 19, 20, 8, 9, 7]
        first = await reply("start", prompt, "a", [19, 20], "alice")
        assert first == run(tmp_path, 4, [history])[0][:2]
        assert worker.model.compact_kv
        assert worker.stats["start"]["encoded_positions"] == 4
        assert worker.stats["start"]["cached_tokens"] == 0
        sid = worker.sid
        prompt += first + [10, 11]
        history += first + [10, 11]
        second = await reply("append", prompt, "a", [19, 20], "alice")
        assert second == run(tmp_path, 4, [history])[0][:2]
        assert worker.sid == sid
        assert worker.stats["append"]["cached_tokens"] == 7
        assert worker.stats["append"]["encoded_positions"] == 0
        # Same identity but a changed attachment invalidates all KV.
        prompt += second + [12]
        await reply("replace", prompt, "b", [18, 19], "alice")
        assert worker.sid != sid
        assert worker.stats["replace"]["cached_tokens"] == 0
        assert worker.stats["replace"]["encoded_positions"] == 2
        assert await reply("other", prompt, "a", [19, 20], "bob")
        assert worker.stats["other"]["encoded_positions"] == 4
        assert worker.stats["other"]["cached_tokens"] == 0
        await worker.release("alice")
        assert worker.sid is not None
        await worker.release("bob")
        assert worker.sid is None and not worker.engine.callbacks
        await reply("anonymous", prompt, "a", [19, 20], None)
        assert worker.sid is None and not worker.model.media

    asyncio.run(exercise())


def test_same_list_longer_with_a_changed_token_restarts(worker):
    async def exercise():
        ids = [3, 4, 5]

        async def reply(name):
            stream = worker.generate(ids, {}, {}, limit=1, request_id=name, owner="alice")
            ids.extend([int(text) async for text, _ in stream])

        await reply("first")
        sid = worker.sid
        ids.append(7)
        await reply("append")
        assert worker.sid == sid and worker.stats["append"]["cached_tokens"] == 3
        ids[1] = 2
        ids.append(8)
        await reply("edit")
        assert worker.sid != sid and worker.stats["edit"]["cached_tokens"] == 0
        assert worker.tokens == ids

    asyncio.run(exercise())


def test_silent_and_cancel_leave_no_unpublished_token(worker):
    async def exercise():
        silent = worker.generate([1, 3, 4], {}, {}, limit=1, request_id="silent", owner="a", prefill_only=True)
        assert [step async for step in silent] == []
        assert worker.stats["silent"]["generated_tokens"] == 0
        stream = worker.generate([1, 3, 4, 2], {}, {}, limit=3, request_id="reply", owner="a")
        await anext(stream)
        await stream.aclose()
        assert worker.stats["reply"]["cached_tokens"] == 3
        assert worker.stats["reply"]["finish_reason"] == "abort"
        assert worker.sid is None and not worker.engine.callbacks
        worker.eos = tuple(range(53))
        new = worker.generate([1, 3, 4, 2], {}, {}, limit=1, request_id="new", owner="a")
        assert [step async for step in new] == [("", 1)]
        assert worker.stats["new"]["cached_tokens"] == 0
        assert worker.stats["new"]["finish_reason"] == "stop"
        with pytest.raises(ValueError, match="placeholder"):
            await anext(worker.generate([50], {}, {}, limit=1, request_id="bad", owner="a"))
        assert worker.sid is None and not worker.engine.callbacks

    asyncio.run(exercise())


@pytest.mark.parametrize("pending", [0, 1])
def test_oversized_media_preserves_batch_shapes(worker, pending):
    async def exercise():
        # Lower the staging limit to two batches. Cut through an image,
        # including the first physical position of a pending sample.
        def generate(name):
            return worker.generate(
                prefix + [3, 50, 8, 51, 9],
                {"image": [[19] * 17], "audio": [[12] * 6]},
                {"image": ["screen"], "audio": ["clip"]},
                limit=2,
                request_id=name,
                owner=name,
            )

        actual = []
        step = worker.model.step

        def record(steps):
            actual.extend((s.start, len(s.tokens), len(s.embeds)) for s in steps)
            return step(steps)

        worker.model.step = record
        for name, size in [("control", 256), ("split", 8)]:
            worker.buffer = size
            prefix = [3, 4]
            if pending:
                stream = worker.generate(prefix, {}, {}, limit=1, request_id="initial", owner=name)
                prefix.extend([int(text) async for text, _ in stream])
            actual.clear()
            output = [text async for text, _ in generate(name)]
            if name == "control":
                expected = actual.copy(), output
            else:
                assert (actual, output) == expected

    asyncio.run(exercise())


def test_no_external_executor(tmp_path, monkeypatch):
    monkeypatch.setenv("TRIO_MIMO_EXECUTOR", "external")
    with pytest.raises(ValueError, match="native"):
        build(tmp_path)
    monkeypatch.delenv("TRIO_MIMO_EXECUTOR")
    for kwargs in ({"tp": 2}, {"sessions": 2}):
        with pytest.raises(ValueError, match="one live"):
            build(tmp_path, **kwargs)


def test_first_im_end_leaves_only_the_sample_pending(tmp_path):
    config, _ = checkpoint(tmp_path, packed=True, vocab_size=151680)
    config.update(image_token_id=50, audio_token_id=51, max_position_embeddings=1024)
    (tmp_path / "config.json").write_text(json.dumps(config))
    tokenizer = Tokenizer(WordLevel({"click": 7, "[]": 1294}))
    worker = NativeExecutor(
        tmp_path,
        tokenizer,
        None,
        context=1024,
        memory=192 << 20,
        sessions=1,
        batch=512,
        device="cpu",
        dtype=torch.float32,
    )
    steps, choices = [], []
    forward = worker.model.forward

    def controlled(batch, *args, **kwargs):
        logits = forward(batch, *args, **kwargs)
        steps.extend((s.start, list(s.tokens)) for s in kwargs["steps"])
        if logits is not None:
            logits.fill_(-1e4)
            logits[0, choices.pop(0)] = 0
        return logits

    worker.model.forward = controlled
    prompt = [3, 4, 5]

    async def reply(ids, tokens):
        steps.clear()
        choices[:] = tokens
        stream = worker.generate(ids, {}, {}, limit=len(tokens), request_id="turn", owner="alice")
        return "".join([text async for text, _ in stream]), worker.stats["turn"]

    async def exercise():
        for q in (18, 512, 748):
            text, stats = await reply(prompt, [151645])
            assert text == "" and stats["first_eos_id"] == 151645
            assert stats["generated_tokens"] == 1 and stats["decode_ms"] == 0 and stats["finish_reason"] == "stop"
            assert steps == [(0, prompt)] and worker.tokens == prompt + [151645]
            tail = [151645] + [6] * (q - 1)
            text, stats = await reply(prompt + tail, [7, 151645])
            assert text == "click" and "first_eos_id" not in stats
            assert stats["cached_tokens"] == len(prompt)
            assert steps == [(3 + i, tail[i : i + 512]) for i in range(0, q, 512)] + [(3 + q, [7])]
        for tokens in ([151643], [151672], [1294, 151645], [7]):
            _, stats = await reply(prompt, tokens)
            assert "first_eos_id" not in stats
        choices.append(151645)
        stream = worker.generate(prompt, {}, {}, limit=1, request_id="turn", owner="alice")
        assert await anext(stream) == ("", 1)
        await stream.aclose()
        assert "first_eos_id" not in worker.stats["turn"]

    try:
        asyncio.run(exercise())
    finally:
        worker.shutdown()


def test_live_prompt_seals_new_items_without_reencoding_raw_output(worker):
    from trio_engine.mimo_live_input import LivePrompt
    from trio_engine.models.mimo_input import ANSWER, END

    tokenizer = Tokenizer(WordLevel({END: 1, ANSWER: 2, "x": 3, "a": 4}, unk_token="x"))
    tokenizer.add_special_tokens([END, ANSWER])
    first = LivePrompt(tokenizer, "rules")
    text = {"role": "user", "parts": [{"type": "text", "text": "ask"}]}
    prefill = first.append([text], {}, generate=False)
    next_turn = prefill.append([], {}, generate=True)
    assert prefill.prompt.text == "<|im_start|>system\nrules" + END + "<|im_start|>user\nask" + END
    assert next_turn.prompt.token_ids == prefill.prompt.token_ids + [2]

    async def run_steps():
        async def call(name, state, n):
            stream = worker.generate(
                state.prompt.token_ids, {}, {}, limit=n or 1, request_id=name, owner="a", prefill_only=n == 0
            )
            reply = "".join([chunk async for chunk, _ in stream])
            return reply, worker.stats[name]

        _, stats = await call("absorb", prefill, 0)
        assert stats["generated_tokens"] == stats["decode_ms"] == 0 and stats["engine_prefill_ms"] >= 0
        reply, stats = await call("answer", next_turn, 2)
        assert stats["cached_tokens"] == len(prefill.prompt.token_ids)
        assert stats["fresh_positions"] == 1
        # A decimal string from the worker is a single unknown token here.
        # Re-tokenizing the reply would lose both sampled IDs.
        settled = next_turn.complete(reply, stats)
        assert settled.prompt.token_ids == worker.tokens + [1]
        next_input = settled.append([text], {}, generate=True)
        hits = len(worker.tokens) - 1
        _, stats = await call("continue", next_input, 1)
        assert stats["cached_tokens"] == hits
        assert settled.prompt.text.endswith(ANSWER + reply + END)
        assert first.prompt.text == "<|im_start|>system\nrules" + END

    asyncio.run(run_steps())


def test_live_prompt_orders_media_and_read_only_history(worker):
    import io
    import wave

    from PIL import Image

    from trio_engine.mimo_live_input import LivePrompt
    from trio_engine.models.mimo_input import ANSWER, AUDIO, END, IMAGE

    img, wav = io.BytesIO(), io.BytesIO()
    Image.new("RGB", (128, 64)).save(img, "PNG")
    with wave.open(wav, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "PCM"))
        f.writeframes(bytes(3200))
    media = {"i": img.getvalue(), "a": wav.getvalue()}
    tokenizer = Tokenizer(WordLevel({"x": 0}, unk_token="x"))
    state = LivePrompt(tokenizer, "")
    history = {"role": "assistant", "parts": [{"type": "text", "text": "click"}]}
    with pytest.raises(ValueError):
        state.append([history], {}, generate=True)
    picture = {"role": "user", "parts": [{"type": "image", "media_id": "i"}]}
    batch = [
        history,
        {"role": "tool", "parts": [{"type": "tool_result", "status": "posted", "action_id": "x", "text": "ack"}]},
        picture,
        {"role": "user", "parts": [{"type": "audio", "media_id": "a"}]},
    ]
    first = state.append(batch, media, generate=False, history=True)
    prefix = ANSWER + "click" + END + "<|im_start|>user\nack" + IMAGE + AUDIO + END
    assert first.prompt.text == prefix
    again = first.append([picture], media, generate=True)
    assert again.prompt.items[0] is again.prompt.items[-1]
    assert again.complete("", {}).prompt.text == prefix + "<|im_start|>user\n" + IMAGE + END + ANSWER + END


def test_live_prompt_rejects_split_role_marker_and_retains_cancelled_text():
    from trio_engine.mimo_live_input import LivePrompt
    from trio_engine.models.mimo_input import END

    pad = "<|image_pad|>"
    tokenizer = Tokenizer(WordLevel({"x": 0, pad: 1, END: 2}, unk_token="x"))
    tokenizer.add_special_tokens([pad, END])
    state = LivePrompt(tokenizer, "")
    items = [{"role": "user", "parts": [{"type": "text", "text": s}]} for s in ("<|im_", "end|>")]
    with pytest.raises(ValueError):
        state.append(items, {}, generate=False)
    prefix = state.append([], {}, generate=True).complete(pad, {})
    assert prefix.prompt.text.endswith(pad + END)
    assert 1 not in prefix.prompt.token_ids
    assert prefix.prompt.token_ids[-1] == 2


def test_live_prompt_bounds_decoded_media_before_materialization(monkeypatch):
    import io

    from PIL import Image

    from trio_engine import mimo_live_input

    img = io.BytesIO()
    Image.new("RGB", (256, 128)).save(img, "PNG")
    tokenizer = Tokenizer(WordLevel({"x": 0}, unk_token="x"))
    state = mimo_live_input.LivePrompt(tokenizer, "")
    monkeypatch.setattr(mimo_live_input, "MAX_LIVE_PIXELS", 8 * 32 * 32)

    def image(key, **kwargs):
        return [{"role": "user", "parts": [{"type": "image", "media_id": key, **kwargs}]}]

    media = {"a": img.getvalue(), "b": img.getvalue()}
    first = state.append(image("a", max_patches=8), media, generate=False)
    assert first.prompt.items[0].value.size == (128, 64)
    monkeypatch.setattr(Image.Image, "convert", lambda *args: pytest.fail("unexpected decode"))
    first.append(image("a"), media, generate=False)
    with pytest.raises(ValueError, match="conflicting media"):
        first.append(image("a", max_patches=16), media, generate=False)
    with pytest.raises(ValueError, match="decoded image budget"):
        first.append(image("b"), media, generate=False)


@pytest.mark.parametrize("device,capability", [("cpu", None), ("cuda", (9, 0)), ("cuda", (10, 3))])
def test_speech_warmup_uses_only_the_native_worker_once(worker, monkeypatch, device, capability):
    import threading
    from types import SimpleNamespace

    from trio_engine.models.mimo_media import Encoders

    calls = []

    class Audio(Encoders):
        def __init__(self):
            pass

        def __call__(self, kind, value):
            samples, rate = value
            calls.append((kind, threading.get_ident(), len(samples) / rate))
            assert not samples.any()

    async def empty(*args, **kwargs):
        yield None

    with monkeypatch.context() as patch:
        patch.setattr(worker, "engine", SimpleNamespace(device=torch.device(device)))
        patch.setattr(worker, "generate", empty)
        patch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
        patch.setattr(torch.cuda, "synchronize", lambda _: None)
        worker.model.encode = Audio()
        asyncio.run(worker.warmup())
        asyncio.run(worker.warmup())

    if capability == (10, 3):
        thread = worker.pool.submit(threading.get_ident).result()
        assert calls == [("audio", thread, 3), ("audio", thread, 6)]
    else:
        assert not calls
    assert not worker.model.identities and not worker.model.media and worker.sid is None
