"""Optional calibration. Reads local measurements; emits only numeric distributions."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def fit(root, trials):
    cuts = rows(root / "split/cuts.jsonl")
    history = json.loads((root / "evidence/S50.json").read_text())["history"]
    commands = [x["ms"] for x in history if x["kind"] == "command"]
    # Retain correlation within 8s blocks, not private times, filenames or payloads.
    blocks = []
    prev = None
    for i, c in enumerate(cuts):
        if i % 32 == 0:
            blocks.append([])
        image = hashlib.sha256((root / c["image"]).read_bytes()).digest()
        changed = c["changed"] or 0
        pixels = -1 if image == prev else round(1024 * 662 * changed)
        prev = image
        start = cuts[i - 1]["at"] if i else 0
        count = sum(start < t <= c["at"] for t in commands)
        blocks[-1].append([pixels, round(c["db"]), count])
    assert sum(r[2] for block in blocks for r in block) == len(commands)
    outputs = []
    increments = []
    first = []
    for run, cases in [
        ("rerun", "z"),
        ("repeat", "z"),
        ("scoped", "c"),
        ("revised", "gxs"),
        ("verify", "d"),
        ("confirm", "p"),
    ]:
        prior = {}
        for x in rows(trials / (run + ".jsonl")):
            k = x["key"]
            if k not in cases or x.get("feedback") or not x.get("ok") or not x.get("usage"):
                continue
            u = x["usage"]
            if x["raw"].strip():
                outputs.append(max(1, u["completionTokens"] - u["reasoningTokens"]))
            if k in prior:
                old = prior[k]
                if not old["raw"].strip() and x["end"] - old["end"] == 0.25:
                    increments.append(u["promptTokens"] - old["usage"]["promptTokens"])
            elif k == "z":
                first.append(u["promptTokens"])
            prior[k] = x
    assert min(increments) > 0
    # No command payloads. Output lengths here are observed *non-reasoning* usage.
    return dict(
        version=1,
        observations=len(cuts),
        commands=len(commands),
        tick_ms=round(median(b["at"] - a["at"] for a, b in zip(cuts, cuts[1:]))),
        initial_tokens=int(median(first) - median(increments)),
        input_samples=sorted(increments),
        action_samples=sorted(outputs),
        blocks=blocks,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("trials", type=Path)
    a = p.parse_args()
    print(json.dumps(fit(a.capture, a.trials), separators=(",", ":")))
