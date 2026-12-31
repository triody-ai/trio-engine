"""Play an immutable trace, preserving offered deadlines even when a decoder falls behind."""

import argparse
import asyncio
import base64
import inspect
import json
import math
import os
import platform
import time
from contextlib import asynccontextmanager
from pathlib import Path

from workload import digest

from trio_engine.models.mimo_input import ANSWER, END, MODEL, Prompt, fragment


# MiMo text-only padding approximates 2469 positions with the checkpoint's
# numeric tokenizer. Always report actual input and generated positions too.
def text(s):
    return {"type": "text", "text": s}


def event(folder, obs, index, initial, limit):
    def encode(key):
        data = (folder / obs[key]).read_bytes()
        return base64.b64encode(data).decode()

    # 672 vision + 2 audio positions; the rest is metadata and framing.
    meta = f"Frame time {obs['at_ms']} ms. Screen 1024x662. State"
    meta += " 1" * max(0, (obs["input_target"] - 674 - 36) // 2)
    parts = [
        text(meta),
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encode("image")}},
        {"type": "input_audio", "input_audio": {"format": "wav", "data": encode("audio")}},
    ]
    if index:
        return dict(type="append", input_id=index, content=[text("<|im_start|>user\n"), *parts, text(END + ANSWER)])
    system = "Observe the desktop. Output [] to wait or a short computer command. Reference numbers:" + " 1" * (
        (initial - 26) // 2
    )
    return dict(
        type="start",
        model=MODEL,
        retain=True,
        pause_on_eos=True,
        max_tokens=limit,
        messages=[dict(role="system", content=system), dict(role="user", content=parts)],
    )


def verify(folder, trace):
    checked = set()
    for call in trace["calls"]:
        last = 0
        for obs in call["events"]:
            if obs["at_ms"] <= last:
                raise ValueError("non-monotone schedule")
            last = obs["at_ms"]
            for key, ext in [("image", ".jpg"), ("audio", ".wav")]:
                name = obs[key]
                if (key, name) in checked:
                    continue
                path = folder / name
                if path.name != name or digest(path.read_bytes()) + ext != name:
                    raise ValueError("media digest mismatch")
                checked.add((key, name))


@asynccontextmanager
async def remote(url):
    from websockets.asyncio.client import connect

    key = os.getenv("TRIO_API_KEY")
    headers = {"Authorization": "Bearer " + key} if key else {}
    options = {"proxy": None} if "proxy" in inspect.signature(connect).parameters else {}
    async with connect(url, additional_headers=headers, compression=None, ping_timeout=120, **options) as ws:

        async def infer(body, target):
            await ws.send(json.dumps(body))
            while True:
                msg = json.loads(await ws.recv())
                if msg.get("input_id") != body.get("input_id", 0):
                    raise ValueError("wrong sequence")
                if msg["type"] == "paused":
                    return {k: v for k, v in msg.items() if k.endswith(("_tokens", "_ms"))}
                if msg["type"] not in ("delta", "input.accepted"):
                    raise RuntimeError("unexpected response or exhausted generation budget")

        yield infer


@asynccontextmanager
async def fixed(live):
    # Each logical window has its own retained prompt. The loaded worker is
    # shared. No hooks into the production server and no DSL execution.
    prefix = Prompt()

    async def infer(body, target):
        nonlocal prefix
        addition, _ = await asyncio.to_thread(fragment, body, body["type"] == "start", False)
        prompt = prefix + addition
        if await asyncio.to_thread(live.count, prompt) + target > live.context:
            raise ValueError("context budget exceeded")
        metrics = {}
        chunks = []
        async for piece, _ in live.generate(prompt, target, result=metrics):
            chunks.append(piece)
        if metrics.get("generated_tokens") != target:
            raise RuntimeError("worker failed to emit requested token count")
        # A one-token decision has no visible output. Preserve sampled text
        # for longer turns so that subsequent prefills still see the history.
        prefix = prompt + Prompt(("".join(chunks) if target > 1 else "") + END)
        return metrics

    yield infer


@asynccontextmanager
async def worker(args):
    if args.local is None:
        yield lambda: remote(args.url)
        return
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    from trio_engine.mimo import build

    app, live = build(args.local, context=args.context, sessions=args.sessions)
    async with app.router.lifespan_context(app):
        # Only this benchmark's private worker has fixed-length decoding.
        live.worker.sampling = lambda n: SamplingParams(
            temperature=0, max_tokens=n, ignore_eos=True, skip_special_tokens=True, output_kind=RequestOutputKind.DELTA
        )
        yield lambda: fixed(live)


def quantile(xs, p):
    return round(sorted(xs)[math.ceil(len(xs) * p) - 1], 3) if xs else None


def summarize(records):
    calls = [c for c in records if c["measured"]]
    steps = [x for c in calls for x in c["steps"]]
    offered = sum(c["offered"] for c in calls)

    def dist(key, group=steps):
        xs = [r[key] for r in group if isinstance(r.get(key), (float, int))]
        return dict(n=len(xs), p50=quantile(xs, 0.5), p95=quantile(xs, 0.95), p99=quantile(xs, 0.99))

    wake = [v for c in calls for v in c["wake_ms"]]
    p99, p999 = quantile(wake, 0.99), quantile(wake, 0.999)
    return dict(
        arrival_clock=dict(p99_ms=p99, p999_ms=p999, ok=p99 <= 5 and p999 <= 20),
        measured=len(calls),
        failed=sum("error" in c for c in calls),
        offered=offered,
        completed=len(steps),
        unserved=offered - len(steps),
        on_time=sum(x["on_time"] for x in steps),
        on_time_ratio=sum(x["on_time"] for x in steps) / offered,
        good_sessions=sum(c["good"] for c in calls),
        good_ratio=sum(c["good"] for c in calls) / len(calls),
        opens=sum(len(c["opens"]) for c in calls),
        metrics={
            k: dist(k)
            for k in (
                "lag_ms",
                "service_ms",
                "dispatch_lag_ms",
                "prepare_ms",
                "first_token_ms",
                "engine_queue_ms",
                "engine_prefill_ms",
                "decode_ms",
                "uncached_tokens",
                "prompt_growth_tokens",
                "prompt_tokens",
                "cached_tokens",
                "generated_tokens",
                "target_tokens",
            )
        },
        by_target={
            key: dist("lag_ms", [x for x in steps if predicate(x["target_tokens"])])
            for key, predicate in [
                ("wait", lambda n: n == 1),
                ("short", lambda n: 1 < n <= 21),
                ("long", lambda n: n > 21),
            ]
        },
    )


async def drive(plan, folder, factory, args):
    origin = time.perf_counter()

    def elapsed():
        return (time.perf_counter() - origin) * 1000

    async def wait(due):
        await asyncio.sleep(max(0, (due - elapsed()) / 1000))

    async def probe(c):
        # Independent of socket backpressure. Check that the load generator
        # itself can observe each scheduled arrival on time, even under stalls.
        delays = []
        for obs in c["events"]:
            due = c["at_ms"] + obs["at_ms"]
            await wait(due)
            delays.append(elapsed() - due)
        return delays

    async def session(c):
        start = c["at_ms"]
        await wait(start)
        events = c["events"]
        out = dict(id=c["id"], at_ms=start, measured=c["measured"], offered=len(events), steps=[], opens=[])
        try:
            for lo in range(0, len(events), args.rotate):
                batch = events[lo : lo + args.rotate]
                if lo:
                    await wait(start + batch[0]["at_ms"])
                connect = elapsed()
                async with factory() as infer:
                    out["opens"].append(dict(at_ms=connect, open_ms=elapsed() - connect))
                    prev = None
                    for j, obs in enumerate(batch):
                        due = start + obs["at_ms"]
                        await wait(due)
                        ready = elapsed()
                        body = await asyncio.to_thread(event, folder, obs, j, plan["initial_tokens"], args.max_tokens)
                        sent = elapsed()
                        target = obs["action_tokens"] + 1
                        result = await asyncio.wait_for(infer(body, target), args.timeout)
                        done = elapsed()
                        lag = done - due
                        n = result.get("prompt_tokens")
                        new = n - prev if n is not None and prev is not None else None
                        prev = n
                        row = dict(
                            index=lo + j,
                            due_ms=due,
                            lag_ms=lag,
                            dispatch_lag_ms=sent - due,
                            prepare_ms=sent - ready,
                            service_ms=done - sent,
                            exact=obs["exact"],
                            target_tokens=target,
                            prompt_growth_tokens=new,
                            on_time=lag <= args.slo,
                        )
                        if n is not None and result.get("cached_tokens") is not None:
                            row["uncached_tokens"] = n - result["cached_tokens"]
                        row.update(result)
                        out["steps"].append(row)
        except Exception as exc:  # noqa: BLE001 - count every failed session in the denominator
            out["error"] = type(exc).__name__
        out["good"] = (
            "error" not in out
            and len(out["steps"]) == len(events)
            and sum(x["on_time"] for x in out["steps"]) >= 0.95 * len(events)
        )
        return out

    # Absolute due times are independent of prior completions. One writer per
    # connection, since appending mid-decode would abort the current request.
    calls, wakes = await asyncio.gather(
        asyncio.gather(*(session(c) for c in plan["calls"])), asyncio.gather(*(probe(c) for c in plan["calls"]))
    )
    for c, delays in zip(calls, wakes, strict=True):
        c["wake_ms"] = delays
    return calls


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", help="Trio MiMo ws://.../v1/duplex (natural lengths)")
    group.add_argument("--local", help="path to Flash-RL weights for controlled lengths")
    p.add_argument("--sessions", type=int, default=8)
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--rotate", type=int, default=24, help="observations per connection (current MiMo cap: 24 WAVs)")
    p.add_argument("--max-tokens", type=int, default=4096, help="duplex generation budget per connection")
    p.add_argument("--slo", type=float, default=300, help="ms from scheduled input to complete response")
    p.add_argument("--timeout", type=float, default=60)
    a = p.parse_args()
    if not 1 <= a.rotate <= 24 or not 0 < a.timeout < math.inf or not 0 < a.slo < math.inf or a.max_tokens < 1:
        p.error("invalid timeout, SLO, rotation or output budget")
    if a.report.exists():
        p.error("report already exists")
    raw = (a.folder / "trace.json").read_bytes()
    plan = json.loads(raw)
    if plan["schema"] != 1:
        raise ValueError("unknown schema")
    folder = a.folder / "media"
    verify(folder, plan)
    async with worker(a) as factory:
        records = await drive(plan, folder, factory, a)
    meta = dict(
        trace=digest(raw),
        mode="fixed" if a.local else "natural",
        python=platform.python_version(),
        options={k: v for k, v in vars(a).items() if k not in ("url", "local", "folder", "report")},
    )
    summary = summarize(records)
    if plan["load"] is not None:
        summary["good_sessions_per_minute"] = 60 * summary["good_sessions"] / plan["window"]
    meta.update(seed=plan["seed"], load=plan["load"], tick_ms=plan["tick_ms"], profile=plan["profile"])
    with a.report.open("x") as f:
        json.dump(dict(meta=meta, calls=records, summary=summary), f)
    print(json.dumps(summary, indent=2))
    if summary["unserved"] or summary["failed"] or any("error" in c for c in records):
        raise SystemExit(1)
    if not summary["arrival_clock"]["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    asyncio.run(main())
