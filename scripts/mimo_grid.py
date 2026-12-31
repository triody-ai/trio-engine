"""Measure a causal blue-cell feedback loop on one live native MiMo socket.

A click advances the simulated board only after a complete, valid reply.
No desktop input, capture, or GPU provisioning is performed by this client.
"""

import argparse
import asyncio
import base64
import io
import json
import os
import re
from pathlib import Path
from time import perf_counter

import httpx
from PIL import Image, ImageDraw
from websockets.asyncio.client import connect

from trio_engine.models.mimo_input import MODEL, REVISION

SYSTEM = (
    "Control the cursor. Return exactly two lines using normalized 0 to 1000 screen coordinates. "
    "First line moveX,Y using integer X and Y. Second line click. No additional text."
)
ACTION = re.compile(r"move([0-9]{1,4}),([0-9]{1,4})\nclick")


def screen(i):
    image = Image.new("RGB", (1024, 672), "#191e29")
    draw = ImageDraw.Draw(image)
    for x in range(0, 1024, 64):
        draw.line((x, 0, x, 672), fill="#526277", width=2)
    for y in range(0, 672, 56):
        draw.line((0, y, 1024, y), fill="#526277", width=2)
    x, y = (5 * i + 2) % 16, (7 * i + 2) % 12
    draw.rectangle((64 * x + 2, 56 * y + 2, 64 * x + 63, 56 * y + 55), fill="#389fff")
    buf = io.BytesIO()
    image.save(buf, "PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": uri}}, (x, y)


def hit(answer, cell):
    action = ACTION.fullmatch(answer.strip())
    if action is None:
        return False
    x, y = map(int, action.groups())
    return (x * 16 // 1000, y * 12 // 1000) == cell


async def measure(ws, messages, index, cell):
    body = dict(type="project", model=MODEL, messages=messages, input_id=index, temperature=0, max_tokens=40)
    payload = json.dumps(body)
    start = perf_counter()
    await ws.send(payload)
    answer = ""
    first = move = pair = None
    while True:
        event = json.loads(await asyncio.wait_for(ws.recv(), timeout=240))
        elapsed = round(1000 * (perf_counter() - start), 3)
        kind = event["type"]
        if kind == "error" or event.get("input_id") != index:
            raise RuntimeError(f"invalid response to turn {index}: {event}")
        if kind == "input.accepted":
            continue
        if kind == "delta":
            answer += event["text"]
            if first is None:
                first = elapsed
            if move is None and re.match(r"^move[0-9]{1,4},[0-9]{1,4}\n", answer.lstrip()):
                move = elapsed
            if pair is None and ACTION.fullmatch(answer.strip()):
                pair = elapsed
            continue
        if kind not in ("paused", "done"):
            raise RuntimeError(f"unexpected event {kind}")
        correct = kind == "paused" and hit(answer, cell)
        return dict(
            turn=index,
            cell=cell,
            answer=answer,
            hit=correct,
            first_ms=first,
            move_ms=move if correct else None,
            action_ms=pair if correct else None,
            complete_ms=elapsed,
            terminal=event,
        )


async def exercise(ws, turns, audio=None):
    messages = [dict(role="system", content=SYSTEM)]
    refs = 0
    for i in range(turns):
        image, cell = screen(i)
        instruction = "Click the blue square in this new image." if i else "Click the blue square."
        cue = audio or {"type": "text", "text": instruction}
        parts = [cue, image]
        messages.append(dict(role="user", content=parts))
        result = await measure(ws, messages, i, cell)
        print(json.dumps(result), flush=True)
        if not result["hit"]:
            return False
        for j, part in enumerate(parts):
            if part["type"] in ("input_audio", "image_url"):
                parts[j] = dict(type="media_ref", index=refs)
                refs += 1
        messages.append(dict(role="assistant", content=result["answer"]))
    await ws.send(json.dumps(dict(type="finish", input_id=turns - 1)))
    final = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
    return final["type"] == "done" and final["input_id"] == turns - 1


async def run(base, turns, wav):
    if turns < 1:
        raise ValueError("expected at least one turn")
    key = os.getenv("TRIO_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with httpx.AsyncClient(base_url=base, headers=headers, trust_env=False) as client:
        response = await client.get("/v1/models")
        response.raise_for_status()
        identity = response.json()["data"][0]
    if (
        identity.get("id") != MODEL
        or identity.get("trio_executor") != "native"
        or not identity.get("trio_compact_kv")
        or identity.get("trio_revision") != REVISION
    ):
        raise ValueError("expected the pinned native MiMo snapshot with compact KV")
    print(json.dumps(identity), flush=True)
    audio = None
    if wav:
        data = base64.b64encode(wav.read_bytes()).decode()
        audio = dict(type="input_audio", input_audio=dict(format="wav", data=data))
    url = base.rstrip("/").replace("http", "ws", 1) + "/v1/duplex"
    async with connect(url, additional_headers=headers, compression=None, ping_interval=None) as ws:
        return await exercise(ws, turns, audio)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--wav", type=Path, help="mono PCM16 WAV saying 'Click the blue square.'")
    args = parser.parse_args()
    if not asyncio.run(run(args.base, args.turns, args.wav)):
        raise SystemExit("expected exactly one successful move and click per turn")
