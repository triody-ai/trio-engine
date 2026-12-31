"""Compile a portable, seedable real-time desktop workload, without a GPU or any user files."""

import argparse
import hashlib
import io
import json
import math
import random
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "python"))
from trio_engine.bench.arrivals import Durations, poisson, serial  # noqa: E402


def digest(data):
    return hashlib.sha256(data).hexdigest()


def asset(folder, data, ext):
    name = digest(data) + "." + ext
    path = folder / name
    if not path.exists() or digest(path.read_bytes()) != digest(data):
        path.write_bytes(data)
    return name


def sound(seed, ms, db):
    """Separate envelope-matched PCM fragments, not speech or a silence token."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(ms * 16)
    signal = np.convolve(noise, [0.25, 0.5, 0.25], mode="same")
    samples = np.rint(signal * 32768 * 10 ** (db / 20) / np.sqrt(np.mean(signal**2)))
    data = np.clip(samples, -32768, 32767).astype("<i2").tobytes()
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        w.writeframes(data)
    return out.getvalue()


class Screen:
    """Persistent desktop; repaint a dirty rectangle or use exactly the last JPEG."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.image = Image.new("RGB", (1024, 662), "#f9fafb")
        self.draw = ImageDraw.Draw(self.image)
        self.draw.rectangle((0, 0, 204, 661), fill="#e5e9f2")
        self.draw.rectangle((0, 0, 1023, 38), fill="#293444")
        for y in range(55, 650, 25):
            self.draw.rectangle((15, y, 25, y + 10), fill=self.color())
            self.draw.rectangle((37, y, self.rng.randint(110, 181), y + 7), fill="#9ca9bd")
            self.line(226, y, self.rng.randint(370, 760))
        self.last = None

    def color(self):
        return self.rng.choice(["#385aa3", "#31516b", "#493968", "#455f63", "#363e4c"])

    def line(self, x, y, end):
        while x + 12 < end:
            w = self.rng.randint(5, 10)
            self.draw.rectangle((x, y, x + w - 2, y + self.rng.randint(5, 11)), fill=self.color())
            x += w + self.rng.randint(1, 6)

    def update(self, pixels, folder):
        if self.last and pixels < 0:
            return self.last
        if self.last:
            # Sparse edits retain the rest of the canvas. Ensure a different
            # value even for a tiny update over a previously painted pixel.
            w = min(1024, max(4, round(math.sqrt(max(1, pixels) * 1.55))))
            h = min(662, max(4, math.ceil(pixels / w)))
            x = self.rng.randrange(1025 - w)
            y = self.rng.randrange(663 - h)
            box = (x, y, x + w, y + h)
            patch = np.asarray(self.image.crop(box)).copy()
            patch ^= self.rng.choice([63, 127, 191, 255])
            self.image.paste(Image.fromarray(patch), box)
        buf = io.BytesIO()
        self.image.save(buf, "JPEG", quality=86, subsampling=2)
        self.last = asset(folder, buf.getvalue(), "jpg")
        return self.last


def compile_trace(folder, *, seed, load, warm, window, seconds, hz, repeat, action, solo):
    raw = (HERE / "profile.json").read_bytes()
    profile = json.loads(raw)
    ms = profile["tick_ms"] if hz is None else round(1000 / hz)
    # Bounded lengths follow the existing Goodcall convention. A recording's
    # end isn't a disconnect, so these durations are experimental knobs.
    durations = Durations(seconds, 0.45, seconds * 0.5, seconds * 2)
    calls = serial(1, seconds, 0) if solo else poisson(load, durations, warm, window, seed)
    if not any(c.measured for c in calls):
        raise ValueError("no measured arrivals; use a wider window or greater load")
    media = folder / "media"
    media.mkdir(parents=True, exist_ok=True)
    result = dict(
        schema=1,
        seed=seed,
        profile=digest(raw),
        tick_ms=ms,
        initial_tokens=profile["initial_tokens"],
        load=None if solo else load,
        rate=None if solo else load / durations.mean(),
        warm=0 if solo else warm,
        window=seconds if solo else window,
        median_seconds=seconds,
        repeat=repeat,
        action=action,
        calls=[],
    )
    end = math.inf if solo else warm + window + durations.longest
    for i, c in enumerate(calls):
        key = f"{seed}/{i}"
        rng = random.Random(key + "/activity")
        lengths = random.Random(key + "/lengths")
        reuse = random.Random(key + "/reuse")
        acts = random.Random(key + "/acts")
        screen = Screen(key + "/screen")
        events = []
        last = None
        limit = round(min(c.seconds, end - c.at) * 1000)
        block = []
        for j, at in enumerate(range(ms, limit + 1, ms)):
            if not block:
                block = list(rng.choice(profile["blocks"]))
            pixels, db, count = block.pop(0)
            if repeat is not None:
                pixels = -1 if reuse.random() < repeat else max(0, pixels)
            if action is not None:
                count = int(acts.random() < action)
            image = screen.update(pixels, media)
            wav = asset(media, sound(int(digest(f"{key}/{j}".encode())[:16], 16), ms, db), "wav")
            target = lengths.choice(profile["input_samples"])
            output = sum(lengths.choice(profile["action_samples"]) for _ in range(count))
            events.append(
                dict(
                    at_ms=at,
                    image=image,
                    audio=wav,
                    exact=image == last,
                    dirty_px=pixels,
                    db=db,
                    input_target=target,
                    action_tokens=output,
                )
            )
            last = image
        if c.measured and not events:
            raise ValueError("duration too short to offer one observation")
        if events:
            result["calls"].append(
                dict(id=i, at_ms=round(c.at * 1000), duration_ms=limit, measured=c.measured, events=events)
            )
    data = json.dumps(result, separators=(",", ":"), sort_keys=True).encode()
    (folder / "trace.json").write_bytes(data)
    return result, digest(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--load", type=float, default=2, help="mean offered concurrent sessions")
    p.add_argument("--seconds", type=float, default=45, help="median lifetime, or exact length with --solo")
    p.add_argument("--warm", type=float, default=60)
    p.add_argument("--window", type=float, default=120)
    p.add_argument("--solo", action="store_true")
    p.add_argument("--hz", type=int, choices=(3, 4, 5))
    p.add_argument("--repeat", type=float, help="exact JPEG reuse probability")
    p.add_argument("--action", type=float, help="Bernoulli control instead of trace-driven command proxy")
    a = p.parse_args()
    if any(not math.isfinite(x) or x <= 0 for x in [a.load, a.window, a.seconds]) or not 0 <= a.warm < math.inf:
        p.error("invalid workload time or load")
    if any(x is not None and not 0 <= x <= 1 for x in [a.action, a.repeat]):
        p.error("probabilities must be in [0,1]")
    plan, sha = compile_trace(**vars(a))
    events = [e for c in plan["calls"] for e in c["events"]]
    print(
        json.dumps(
            dict(
                sha256=sha,
                calls=len(plan["calls"]),
                measured=sum(c["measured"] for c in plan["calls"]),
                observations=len(events),
                unique_images=len({e["image"] for e in events}),
                actions=sum(e["action_tokens"] > 0 for e in events),
            )
        )
    )


if __name__ == "__main__":
    main()
