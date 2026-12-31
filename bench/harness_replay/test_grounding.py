"""Score the native worker without sending commands to a desktop (#95)."""

import asyncio
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import load, native, render

ASK = "Click the blue square once in this latest image. Return only the two DSL lines for moving and clicking."
# Zero-based cut and part in its last user message. Never put target coordinates in a request.
FRAMES = [(6, 5), (5, 2), (0, 5), (10, 28), (6, 2)]


def point(answer, finish):
    match = re.fullmatch(r"move([0-9]{1,4}),([0-9]{1,4})\nclick", answer.strip())
    if match and finish == "stop":
        return tuple(map(int, match.groups()))


def inside(xy, box):
    left, top, right, bottom = box
    return xy is not None and left <= xy[0] < right and top <= xy[1] < bottom


def test_pixel_commands():
    box = (95, 90, 155, 150)
    assert inside((95, 90), box) and inside((154, 149), box)
    assert not inside((155, 120), box) and not inside((125, 150), box)
    assert not inside(point("move664,104\nclick", "stop"), box)
    assert point("move125,120\nclick\n", "stop") == (125, 120)
    assert point("move125,120\nclick", "length") is None
    assert point("move125,120\nclick\nclick", "stop") is None
    assert point("move+125,+120\nclick", "stop") is None


def line(value):
    return dict(type="text", text=json.dumps(value, separators=(",", ":")) + "\n")


def screens():
    trace, _, _ = load(Path(os.environ["TACO_TRACE"]))
    cuts = trace["cuts"]
    system = cuts[0]["messages"][0]
    for seq, (cut, index) in enumerate(FRAMES, 100):
        parts = cuts[cut]["messages"][-1]["content"]
        meta = json.loads(parts[index - 1]["text"])
        meta["Frame time"] = seq * 250
        user = [line(dict(role="user", seq=seq, text=ASK)), line(meta), parts[index]]
        prompt, _ = render(dict(messages=[system, dict(role="user", content=user)]))
        (image,) = prompt.items
        assert image.positions == 672 and image.value.size == (1024, 662)
        pixels = np.asarray(image.value, dtype=np.int16)
        y, x = np.nonzero(pixels[:, :, 2] - pixels[:, :, 0] > 75)
        box = (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1)
        yield prompt, box


@pytest.mark.skipif("TACO_TRACE" not in os.environ, reason="requires a locally captured fixture")
def test_screen_targets():
    assert [box for _, box in screens()] == [(x - 30, 90, x + 30, 150) for x in (125, 480, 200, 750, 300)]


async def locate(worker, prompt, key):
    owner = object()
    try:
        parts = worker.generate(prompt.text, *prompt.inputs(), limit=32, request_id=key, owner=owner)
        answer = "".join([text async for text, _ in parts])
        stats = worker.stats[key]
        assert stats["prompt_tokens"] == 4618 and stats["cached_tokens"] == 0
        assert stats["encoded_images"] == 1 and stats["encoded_positions"] == 672
        return point(answer, stats["finish_reason"])
    finally:
        await worker.release(owner)


@pytest.mark.skipif(
    not {"TACO_TRACE", "TRIO_MIMO"} <= os.environ.keys(), reason="requires fixture and native GPU model"
)
def test_native_grounding():
    cases = list(screens())

    async def run():
        rows = []
        worker = native(Path(os.environ["TRIO_MIMO"]), 8192)
        try:
            for i, (prompt, box) in enumerate(cases):
                xy = await locate(worker, prompt, f"grid-{i}")
                rows.append((box, xy, inside(xy, box)))
        finally:
            worker.shutdown()
        return rows

    results = asyncio.run(run())
    assert len(results) == 5 and all(hit for _, _, hit in results), results
