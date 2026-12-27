# Bulk weight transfers for native MiMo experts

The [previous pass](README.md) put decoded weight rows on the M axis. Gate, up and down projections still consumed more than 1.38 ms of the 1.53 ms expert call at 945 queries. This pass changes how each projection fetches the same packed bytes.

## What changed

- Pass a three-dimensional Triton tensor descriptor to the projection kernel. Its axes are expert, weight row and 32-bit word. Each bulk load fetches one expert, 128 rows and 16 words per row. The eight BF16 values decoded from each word, scaling, activations, accumulation and output order stay unchanged.
- Use bulk loads on the 128-wide K tile for 672 to 2,048 tokens. Require the existing SM103 BF16 fast path, dense inner weight rows, and 16-byte alignment of the projection start and expert stride. Keep the prior load for other layouts. This is a view of the same packed storage, with no persistent repacking.
- In screening, forcing bulk loads on the smaller 64-wide K tile at 2,486 rows slowed grouped MoE from 2.130 to 2.165 ms. Keeping ordinary loads there measured 2.131 ms. At 945 rows the PTX for each kernel contained Blackwell `tcgen05.mma` instructions. The compiler reported 167 registers and 66,576 shared bytes before, 159 and 66,592 after. Neither reported spills. The register counts alone do not establish a cause for the speedup.

## Measurements

One NVIDIA B300 SXM6 AC, driver 620.70.10, torch 2.14.0+cu130, Triton 3.8.0. The [raw samples](bulk.jsonl) use `prior` for `9fe46bd` and `candidate` for bulk loading. Both include descriptor setup when applicable. Each entry below gives the median of 17 warm interleaved CUDA-event samples in milliseconds. The qualification target is a repeatable win above 3% on the affected operator with equivalent results.

### One grouped layer, preselected routes

| Queries | Routes | Seed 831, prior → bulk (ms) | Seed 1729, prior → bulk (ms) |
|---:|---|---:|---:|
| 928 | regular | 1.469 → 1.357 | 1.475 → 1.367 |
| 928 | skewed | 1.710 → 1.596 | 1.727 → 1.615 |
| 672 | regular | 1.439 → 1.335 | 1.456 → 1.349 |
| 1,739 | regular | 1.642 → 1.530 | 1.647 → 1.537 |
| 2,486 | regular | 2.120 → 2.120 | 2.139 → 2.138 |
| 4,096 | regular | 3.119 → 3.120 | 3.110 → 3.108 |
| 945 | regular | 1.477 → 1.365 | 1.479 → 1.371 |
| 945 | skewed | 1.727 → 1.611 | 1.726 → 1.609 |
| 1,686 | regular | 1.617 → 1.510 | 1.606 → 1.497 |
| 1,888 | regular | 1.819 → 1.702 | 1.933 → 1.813 |
| 1,920 | regular | 1.886 → 1.765 | 1.927 → 1.808 |
| 1,984 | regular | 2.023 → 1.907 | 2.008 → 1.886 |
| 2,048 | regular | 2.130 → 1.999 | 2.147 → 2.023 |
| 2,049 | regular | 2.111 → 2.110 | 2.112 → 2.112 |
| 2,486 | skewed | 2.669 → 2.670 | 2.663 → 2.664 |

All 22 comparisons in the dispatch range saved 5.75–7.59% versus `9fe46bd`. The eight controls above 2,048 rows moved by less than 0.08% in either direction. Every tested row had zero relative L2 against that version. On seed 831 at 945 rows CUPTI gate / up / down times were 458 / 459 / 424 µs before and 407 / 407 / 404 µs after. Peak temporary allocation equaled the control in this run at 88.69 MiB for 945 rows and 234.47 MiB for 2,486. Both also matched after CUDA graph capture and replay. All 16 MoE CUDA tests passed, including a new identity projection through a nonzero-offset descriptor.

### Eager sequence, fixed inputs

Use the [same 48-layer workload](README.md) with three implementations in each run. Each cell gives `eae2f78`, `9fe46bd` and the bulk kernel in that order. The right column compares the last two on each seed. Long global attention remains the main cost at 2,486 queries. This replay covers cache preparation, attention and grouped experts only. No full model, production caller or media stream is involved.

| Queries | Positions | Seed 831 (ms) | Seed 1729 (ms) | Bulk time change |
|---:|---:|---:|---:|---:|
| 945 | 32,499 | 121.05 / 80.92 / 76.33 | 121.08 / 81.56 / 76.86 | -5.67% / -5.76% |
| 928 | 163,840 | 169.65 / 135.15 / 129.78 | 169.79 / 135.34 / 130.35 | -3.98% / -3.69% |
| 1,686 | 133,429 | 208.91 / 174.09 / 168.72 | 211.23 / 175.62 / 169.31 | -3.09% / -3.60% |
| 2,486 | 171,168 | 314.05 / 285.28 / 284.97 | 313.61 / 285.65 / 285.51 | -0.11% / -0.05% |
| 947 | 64,760 | 131.53 / 95.76 / 90.11 | 131.45 / 95.52 / 90.31 | -5.90% / -5.45% |
| 1,061 | 40,715 | 124.63 / 88.02 / 83.21 | 124.50 / 88.09 / 83.01 | -5.47% / -5.78% |
| 672 | 4,291 | 104.12 / 67.71 / 62.12 | 104.31 / 67.78 / 62.12 | -8.26% / -8.35% |

At 945 queries the selected calls took 5.67–5.76% less time than `9fe46bd`, a 1.58–1.59× speedup over `eae2f78`. At 928 queries and 163,840 positions, bulk loads reduced this time by 3.69–3.98%, reaching 1.30–1.31× over `eae2f78`. The 2,486-row differences are noise in the unchanged path.

The three additional single-container B300 runs cost an estimated $0.922965 using the same conservative lifetime and resource calculation as the previous pass. The cumulative estimate is $8.319603. All 50 apps were stopped with zero tasks at the final check.

## Reproduce

Use the checkout that includes this report. The sequence calls all three versions in alternating order for each measurement. The individual timing includes ordinary eager setup and returns the mixed output.

```bash
export PYTHONPATH=python:scripts
export D=$(mktemp -d)
git show eae2f78:python/trio_engine/kernels/mimo_attention.py > "$D/original.py"
git show eae2f78:python/trio_engine/kernels/mimo_moe.py > "$D/baseline.py"
git show 9fe46bd:python/trio_engine/kernels/mimo_moe.py > "$D/before.py"
python -m pytest -q tests/kernels/test_mimo_moe.py
(
cd "$D" || exit 1
PYTHONPATH="$OLDPWD/python:$OLDPWD/scripts" python - <<'PY'
import json
from functools import partial
from pathlib import Path

import torch
from mimo_moe_bench import compare, inputs, layer, load, profile
from mimo_prefill_bench import bench, load_baseline, original, replay, sample
from trio_engine.kernels.mimo_attention import attention, prepare_qkv
from trio_engine.kernels.mimo_moe import grouped

ops = dict(prior=load(Path("before.py")), candidate=grouped)
with torch.inference_mode():
    for seed in (831, 1729):
        torch.manual_seed(seed)
        weights = layer()
        for rows, skew in [
            (928, False),
            (928, True),
            (672, False),
            (1739, False),
            (2486, False),
            (4096, False),
            (945, False),
            (945, True),
            (1686, False),
            (1888, False),
            (1920, False),
            (1984, False),
            (2048, False),
            (2049, False),
            (2486, True),
        ]:
            args = inputs(rows, skew, weights)
            result = compare(ops, args, 17)
            result.update(seed=seed, skew=skew, gpu=torch.cuda.get_device_name(), torch=torch.__version__)
            if seed == 831 and rows in (945, 2486) and not skew:
                result["profiles"] = {k: profile(fn, args) for k, fn in ops.items()}
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        y = grouped(*args)
                    graph.replay()
                torch.cuda.current_stream().wait_stream(stream)
                assert torch.equal(y, ops["prior"](*args))
                result["captured_equal"] = True
                del graph, y
            print(json.dumps(result), flush=True)
        del args, weights
    frozen = (original, load_baseline(Path("original.py")), load(Path("baseline.py")))
    for seed in (831, 1729):
        torch.manual_seed(seed)
        weights = layer()
        for rows, length in [
            (945, 32499),
            (928, 163840),
            (1686, 133429),
            (2486, 171168),
            (947, 64760),
            (1061, 40715),
            (672, 4291),
        ]:
            layers, tensors = sample(rows, length)
            experts = inputs(rows, False, weights)
            calls = {
                name: partial(replay, layers, tensors, experts, prepare_qkv, attention, fn) for name, fn in ops.items()
            }
            calls["eae2f78"] = partial(replay, layers, tensors, experts, *frozen)
            result = bench(calls, 17)
            print(json.dumps(dict(seed=seed, rows=rows, length=length, **result)), flush=True)
            del layers, tensors, experts, calls
        del weights
PY
)
```
