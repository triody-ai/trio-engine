# Native single-stream click decode on B300

[Five synthetic screens](../../harness_replay/README.md#check-pixel-grounding-independently-of-replay-timing)
from Taco cf3953d, MiMo-V2.6-Flash-RL 9ab15d2 on one B300, PyTorch
2.14.0+cu130. The model ran natively with compact KV, four tokens per page,
512-position chunks and a 32,768-position limit. Each independent owner
requested a move and a click. Each input had 4,618 positions including
672 newly encoded image positions. All commands were generated greedily
on the same loaded worker. None were sent to a desktop.

A used the 47 expert graphs from 4bb4503. B replayed eight runs of
sliding-window layers and eight individual expert graphs. Both arms ran
the exact global attention path for the current length. Both used the
same block function and resident allocations. We warmed both, then
alternated AB and BA. Each answer took 11 tokens including stop. The
first sample came from prefill. We divided the remaining time by ten.

| Five pairs before profiling, median [range] in ms | A | B |
| --- | ---: | ---: |
| First token | 855.73 [852.76, 866.48] | 859.04 [851.81, 870.92] |
| Decode per step | 25.56 [25.20, 26.21] | 17.06 [17.01, 17.16] |
| Complete click text from submission | 1085.91 [1079.43, 1102.90] | 1013.13 [1005.21, 1024.68] |
| Worker through stop and stream close | 1111.45 [1104.91, 1128.78] | 1030.07 [1022.05, 1041.49] |

[All paired observations](active.csv) include five more pairs after
profiling. The median step time drifted to 31.81 ms for A and 17.51 ms
for B. We excluded these from the table. Every pair agreed on all token
IDs and hit the target. An independent check restored the original state
before comparing each of ten positions from 4,619 to 4,628. All vocabulary
logits, 39 local rings and nine global writes matched exactly.

In a separate ABBA trace of the same one-token step, graph launches fell
from 47 to 16. GPU work covered 15.96 ms for A and 15.86 ms for B.
The profiler amplified host gaps, so the table uses uninstrumented runs.
Replaying a single fixed position without scheduling took 15.23 ms
(median of seven CUDA event intervals). That diagnostic cannot serve
a changing history. The active decode measurement excludes startup,
network and desktop execution, and does not establish long-window latency.

## Reproduce the paired worker comparison

Follow the linked grounding setup to export TACO_TRACE and set CHECKPOINT.
Install the native package and leave the reference and media graph overrides
unset. From the repository root on the GPU host run the following.

```sh
PYTHONPATH="$PWD/python:$PWD/bench/harness_replay" TRIO_MIMO="${CHECKPOINT:?Set CHECKPOINT}" python - <<'PY'
import asyncio, os
from pathlib import Path
from replay import native
from test_grounding import screens, locate, inside

async def compare():
    rows = list(screens())
    w = native(Path(os.environ["TRIO_MIMO"]), 32768)
    try:
        windows = w.model.windows
        assert len(w.model.expert_graphs) == 47 and len(windows.runs) == 8
        for j in range(-1, 5):
            prompt, box = rows[max(0, j)]
            for arm in ("AB" if j < 0 or j % 2 == 0 else "BA"):
                key = f"{j}-{arm}"
                w.model.windows = None if arm == "A" else windows
                xy = await locate(w, prompt, key)
                m = w.stats[key]
                assert inside(xy, box)
                if j >= 0:
                    print(key, xy, m["decode_ms"] / (m["generated_tokens"] - 1), m["elapsed_ms"])
    finally:
        w.shutdown()

asyncio.run(compare())
PY
```
