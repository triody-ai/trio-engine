"""Local contract fixture. Serve real Trio transports with an explicitly scripted worker."""

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import uvicorn

from trio_engine.mimo import Live, application
from trio_engine.models.mimo_input import AUDIO, IM_END_ID, IMAGE


def requested(turn, prefix):
    # Taco renders tool receipts and typed input together. Ignore quoted commands.
    if turn.lstrip().startswith(prefix):
        return True
    for start in re.finditer(r'\{"role":"user",', turn):
        try:
            item, _ = json.JSONDecoder().raw_decode(turn, start.start())
        except json.JSONDecodeError:
            continue
        if not item.get("resultOf") and str(item.get("text", "")).strip().startswith(prefix):
            return True
    return False


def decide(prompt, media, pixels):
    # A receipt without fresh pixels never authorizes clicking the last image again.
    turn = prompt.rsplit("<|im_start|>user\n", 1)[-1]
    if requested(turn, "你好") or (
        AUDIO in turn and any(samples.any() for samples, _ in media["audio"][-turn.count(AUDIO) :])
    ):
        return "text1 white 12 42,60:你好"
    if IMAGE in turn:
        image = media["image"][-1]
        r, g, b = np.asarray(image, dtype=np.int16).transpose(2, 0, 1)
        y, x = np.nonzero((b > 160) & (b - r > 85) & (b - g > 45))
        if x.size > 100:
            if pixels:
                task = "request v1 蓝格\n" if requested(turn, "连续点击蓝色方格") else ""
                return task + f"move{round(x.mean())},{round(y.mean())}\nclick"
            u = round((x.mean() + 0.5) * 999 / image.width)
            v = round((y.mean() + 0.5) * 999 / image.height)
            return f"move{u},{v}\nclick"
    return ""


class Scripted:
    backend = "scripted"
    owner = None

    def __init__(self, responses=None, delay_ms=0, pixels=False):
        self.stats = {}
        self.pixels = pixels
        self.responses = iter(responses) if responses is not None else None
        self.delay_ms = delay_ms

    async def release(self, owner):
        pass

    async def generate(self, prompt, media, uuids, *, limit, request_id, prefill_only, owner=None):
        if prefill_only:
            return
        raw = prompt if isinstance(prompt, str) else "".join(map(chr, prompt))
        reply = decide(raw, media, self.pixels) if self.responses is None else next(self.responses)
        count = min(limit, len(reply) + 1)
        stats = {"generated_tokens": count, "finish_reason": "stop" if count > len(reply) else "length"}
        if not reply:
            stats["first_eos_id"] = IM_END_ID
        self.stats[request_id] = stats
        for line in reply[:limit].splitlines(keepends=True):
            if self.delay_ms:
                await asyncio.sleep(self.delay_ms / 1000)
            yield line, len(line)
        if count > len(reply):
            yield "", 1


def fixture(key, responses=None, delay_ms=0, pixels=False):
    tokenizer = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=list(map(ord, text))))
    return application(Live(Scripted(responses, delay_ms, pixels), tokenizer, 524288), api_key=key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8127)
    parser.add_argument("--responses", type=Path, help="JSON array of DSL strings in generation order")
    parser.add_argument("--delay-ms", type=int, default=0, help="Pause before each DSL line to allow cancellation")
    parser.add_argument("--pixels", action="store_true", help="Use image pixel coordinates for Taco desktop sessions")
    args = parser.parse_args()
    replies = json.loads(args.responses.read_text()) if args.responses else None
    uvicorn.run(
        fixture(os.environ["TRIO_API_KEY"], replies, args.delay_ms, args.pixels), host="127.0.0.1", port=args.port
    )
