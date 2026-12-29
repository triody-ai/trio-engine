"""Replay complete, immutable Taco provider requests. No desktop commands are executed."""

import argparse
import asyncio
import gzip
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

from trio_engine.models.mimo_input import ANSWER, AUDIO, END, IMAGE, fragment


def load(path):
    raw = path.read_bytes()
    trace = json.loads(gzip.decompress(raw))
    events = {e["seq"]: e for e in trace["events"]}
    seqs = [e["seq"] for e in trace["events"]]
    if not seqs or seqs != sorted(events) or not trace["cuts"]:
        raise ValueError("missing cuts or unordered events")
    times = [e["at_ms"] for e in trace["events"]]
    if times != sorted(times) or trace["cuts"][0]["epoch"] != 1:
        raise ValueError("unordered event clock or invalid first epoch")
    previous = start = epoch = 0
    for cut in trace["cuts"]:
        if cut["cut"] <= previous or cut["at_ms"] < start or cut["epoch"] not in (epoch, epoch + 1):
            raise ValueError("unordered decision")
        pending = [n for n in events if previous < n <= cut["cut"] and events[n]["role"] != "assistant"]
        if not pending or pending != cut["delta"] or any(events[n]["at_ms"] > cut["at_ms"] for n in pending):
            raise ValueError("missing, duplicate or future input")
        previous, start, epoch = cut["cut"], cut["at_ms"], cut["epoch"]
    if seqs[-1] > previous:
        raise ValueError("unconsumed events")
    return trace, events, hashlib.sha256(raw).hexdigest()


def render(cut):
    """Keep Taco's logical roles inside user parts. Convert only the WAV envelope."""
    messages = []
    parts = []
    for message in cut["messages"]:
        role, content = message["role"], message["content"]
        parts.append(("template", ANSWER if role == "assistant" else f"<|im_start|>{role}\n"))
        if role != "user":
            messages.append(message)
            parts.extend([(role, content), ("template", END)])
            continue
        wire = []
        for p in content:
            if p["type"] == "input_audio":
                data = p["input_audio"]["data"].removeprefix("data:audio/wav;base64,")
                p = {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}
                value = AUDIO
            elif p["type"] == "image_url":
                value = IMAGE
            else:
                value = p["text"]
                if value.startswith('{"role":'):
                    role = json.loads(value)["role"]
            parts.append((role, value))
            wire.append(p)
        messages.append({"role": "user", "content": wire})
        parts.append(("template", END))
    parts.append(("template", ANSWER))
    prompt, _ = fragment({"messages": messages}, True, False)
    if "".join(value for _, value in parts) != prompt.text:
        raise ValueError("MiMo template changed, check role spans")
    return prompt, parts


def ownership(text, parts, encoding, expanded, vocab):
    """Attribute tokenizer offsets, expanding pad positions with actual native media IDs."""
    labels = [role for role, value in parts for _ in value]
    result = []
    for token, (start, end) in zip(encoding.ids, encoding.offsets, strict=True):
        owners = set(labels[start:end])
        owner = owners.pop() if len(owners) == 1 else "unattributed"
        if text[start:end] in ("<|image_pad|>", "<|audio_pad|>"):
            position = len(result)
            while len(result) < len(expanded) and expanded[len(result)] >= vocab:
                result.append(owner)
            if len(result) == position:
                raise ValueError("missing media span")
        else:
            if len(result) >= len(expanded) or token != expanded[len(result)]:
                raise ValueError("tokenizer and worker disagree")
            result.append(owner)
    if len(result) != len(expanded):
        raise ValueError("unattributed prompt suffix")
    return result


class Projection:
    """NativeExecutor probe. Keep expanded IDs in memory for one comparison only."""

    def __init__(self):
        self.tokens = []

    def advance(self, tokens, page):
        self.tokens, self.page = tokens, page

    def compare(self, previous, cached):
        n = min(len(previous), len(self.tokens))
        common = next((i for i in range(n) if self.tokens[i] != previous[i]), n)
        eligible = min(common, len(self.tokens) - 1)
        whole = eligible - eligible % self.page
        return dict(
            common=common,
            removed=len(previous) - common,
            added=len(self.tokens) - common,
            partial=eligible - whole,
            eligible=whole,
            missed=max(0, whole - cached),
            extra_hit=max(0, cached - whole),
        )


def native(path, context):
    # Never call the generic service builder. Some revisions select an external executor there.
    try:
        from tokenizers import Tokenizer

        from trio_engine.mimo_live import NativeExecutor
        from trio_engine.models.mimo_media import Encoders
    except ImportError as exc:
        raise SystemExit(f"Native Trio MiMo worker unavailable (#83): {exc}") from exc
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    encoder = Encoders(path)
    worker = NativeExecutor(path, tokenizer, encoder, context=context, memory=0.8, sessions=1, batch=min(512, context))
    if worker.backend != "native" or worker.model.encode is not encoder:
        worker.shutdown()
        raise SystemExit("Expected native Trio model and media encoder")
    return worker


async def generate(worker, prompt, parts, cut, previous, owner):
    probe = Projection()
    key = str(cut["cut"])
    started = time.perf_counter()
    chunks = []
    async for value, _ in worker.generate(
        prompt.text, *prompt.inputs(), limit=cut["limit"], request_id=key, owner=owner
    ):
        chunks.append(value)
    elapsed = (time.perf_counter() - started) * 1000
    metrics = worker.stats[key].copy()
    total, cached = metrics["prompt_tokens"], metrics["cached_tokens"]
    # The resident stream also holds sampled IDs. Compare prompts alone.
    probe.advance(worker.tokens[:total], worker.model.tpp)
    if metrics["finish_reason"] not in ("stop", "length"):
        raise ValueError("incomplete generation")
    if not 0 <= cached < total == len(probe.tokens) or not metrics["generated_tokens"]:
        raise ValueError("invalid native counters")
    encoding = worker.tokenizer.encode(prompt.text, add_special_tokens=False)
    roles = ownership(prompt.text, parts, encoding, probe.tokens, worker.model.c["vocab_size"])
    metrics.update(
        service_ms=elapsed,
        uncached_tokens=total - cached,
        cached_by_role=Counter(roles[:cached]),
        uncached_by_role=Counter(roles[cached:]),
        prefix=probe.compare(previous, cached),
        exact_match=metrics["finish_reason"] == "stop" and "".join(chunks).strip() == cut["expected"],
    )
    return metrics, probe.tokens


def percentiles(values):
    values = sorted(values)
    return dict(n=len(values), **{f"p{p}": round(values[math.ceil(len(values) * p / 100) - 1], 3) for p in (50, 95)})


async def replay(path, worker=None):
    trace, events, digest = load(path)
    result = dict(
        trace_sha256=digest,
        taco=trace["revision"],
        mode="offline" if worker is None else worker.backend,
        events=Counter(e["role"] for e in events.values()),
        offered=len(trace["cuts"]),
        cuts=[],
    )
    duration = trace["cuts"][-1]["at_ms"] / 1000
    if duration > 0:
        result.update(scripted_events_hz=len(events) / duration, scripted_cuts_hz=len(trace["cuts"]) / duration)
    owner = object()
    previous = []
    origin = time.perf_counter()
    for cut in trace["cuts"]:
        row = {k: v for k, v in cut.items() if k not in ("messages", "expected")}
        row["oldest_event_ms"] = events[cut["delta"][0]]["at_ms"]
        row["trigger"] = Counter(events[n]["role"] for n in cut["delta"])
        row["expected"] = "silent" if cut["expected"] == "[]" else "action"
        prompt, parts = render(cut)
        row["images"] = [i.value.size for i in prompt.items if i.kind == "image"]
        row["audio_ms"] = [len(i.value[0]) * 1000 / i.value[1] for i in prompt.items if i.kind == "audio"]
        row["rendered_utf8_bytes_by_role"] = Counter()
        for role, value in parts:
            row["rendered_utf8_bytes_by_role"][role] += len(value.encode())
        if worker is not None:
            due = origin + cut["at_ms"] / 1000
            await asyncio.sleep(max(0, due - time.perf_counter()))
            row["late_ms"] = (time.perf_counter() - due) * 1000
            metrics, previous = await generate(worker, prompt, parts, cut, previous, owner)
            row.update(metrics)
        result["cuts"].append(row)
    if worker is not None:
        rows = result["cuts"]
        by_load = {}
        for row in rows:
            bucket = "<=8k" if row["prompt_tokens"] <= 8192 else ">8k"
            label = (bucket, row["expected"], "+".join(sorted(row["trigger"])))
            by_load.setdefault(" ".join(label), []).append(row["engine_prefill_ms"])
        result.update(
            prefill_ms_by_load={k: percentiles(v) for k, v in by_load.items()},
            executor=type(worker).__module__ + "." + type(worker).__name__,
            exact_matches=sum(row["exact_match"] for row in rows),
            truncated=sum(row["finish_reason"] == "length" for row in rows),
            latency_ms={
                key: percentiles(r[key] for r in rows)
                for key in ("engine_prefill_ms", "first_token_ms", "decode_ms", "service_ms")
            },
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--native", type=Path, metavar="CHECKPOINT", help="run local Trio instead of offline audit")
    parser.add_argument("--context", type=int, default=32768)
    args = parser.parse_args()
    worker = native(args.native, args.context) if args.native is not None else None
    try:
        result = asyncio.run(replay(args.trace, worker))
        if worker is not None:
            result["tokenizer_sha256"] = hashlib.sha256((args.native / "tokenizer.json").read_bytes()).hexdigest()
            result["context"] = args.context
        print(json.dumps(result, indent=2, allow_nan=False))
        if result.get("truncated"):
            raise SystemExit(1)
    finally:
        if worker is not None:
            worker.shutdown()


if __name__ == "__main__":
    main()
