"""Measure rendered assets, not just the intended distribution."""

import json
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image
from run import quantile, verify


def audit(root):
    trace = json.loads((root / "trace.json").read_text())
    media = root / "media"
    verify(media, trace)
    sizes = []
    dirty = []
    db = []
    inputs = []
    outputs = []
    exact = 0
    for call in trace["calls"]:
        prev = None
        prior = None
        for obs in call["events"]:
            path = media / obs["image"]
            assert obs["exact"] == (prior == obs["image"])
            prior = obs["image"]
            sizes.append(path.stat().st_size)
            with Image.open(path) as pic:
                assert pic.size == (1024, 662)
                img = np.asarray(pic.convert("L"), dtype=np.int16)
            if prev is not None:
                dirty.append(float(np.mean(np.abs(img - prev) > 12)))
                exact += obs["exact"]
            prev = img
            with wave.open(str(media / obs["audio"])) as w:
                assert (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (
                    16000,
                    1,
                    2,
                    trace["tick_ms"] * 16,
                )
                samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float)
                db.append(float(20 * np.log10(max(1, np.sqrt(np.mean(samples**2))) / 32768)))
            inputs.append(obs["input_target"])
            if obs["action_tokens"]:
                outputs.append(obs["action_tokens"])

    def dist(xs):
        return [quantile(xs, p) for p in (0.5, 0.95, 0.99)]

    return dict(
        calls=len(trace["calls"]),
        observations=len(sizes),
        exact_pairs=exact,
        pairs=len(dirty),
        near_static=sum(d < 0.01 for d in dirty) / len(dirty) if dirty else None,
        low_energy=sum(x < -45 for x in db) / len(db),
        jpeg_bytes=dist(sizes),
        action_fraction=len(outputs) / len(sizes),
        input_estimate=dist(inputs),
        action_estimate=dist(outputs),
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
