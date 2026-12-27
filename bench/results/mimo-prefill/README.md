# MiMo Flash prefill on B300, fourth pass

At 945 queries and 32,499 positions, the selected operations across 48 layers dropped from 120.9 to 81.3 ms. The largest gain came from decoding packed expert weights during matrix multiplication. At 2,486 queries and 171,168 positions, dense global attention still dominates and the gain shrinks to 1.10×.

The [bulk transfer pass](bulk.md) improved aligned expert loads. The [direct conversion pass](direct.md) compares original and current timings on the same inputs.

## Workload and scope

The 945-row case represents a common shape in a 5 Hz trace. Of 81 prefills, 71 had 889–1,024 queries and accounted for 88.36% of recorded prefill time. A separate 4 Hz trace had 40 of 205 requests above 1,024 queries, accounting for 37.29% of prefill time. Those traces informed shape selection only. Their timings and media never entered the benchmark.

[Replay](../../../scripts/mimo_prefill_bench.py) runs synthetic, fixed inputs on one 148-SM NVIDIA B300 SXM6 AC with driver 620.70.10, PyTorch 2.14.0+cu130 and Triton 3.8.0. Both paths restore the same fused projection at each layer. In order they perform 48 RoPE, scaling and KV writes, 39 sliding and nine dense attention calls, and 47 native grouped MoE calls. Each invocation reads its own layer of a 48-layer cache, with shuffled 32-token pages and 111,360 BF16 values per token. Global layers are numbered 0, 5, 11, 17, 23, 29, 35, 41 and 47. The first layer has no expert call. Staging uses locally reproduced native operations with int64 slot triples. The cache views share one backing allocation.

The baseline uses `eae2f78` kernels and the staging sequence from the native development tree reproduced in `original()`. This branch lacks the full native MiMo executor. Its serving path is unchanged. The harness reuses synthetic expert weights, inputs and selected routes. It discards layer outputs instead of propagating them. It omits embeddings, QKV and output projections, normalization, router scoring and top-k, the dense MLP, media, scheduling and decoding. This measures the selected calls only. It cannot establish service latency, task quality or sustained frame rate.

## Same-input eager sequence

Each entry is the median of 17 warm CUDA-event samples in milliseconds. Prior and new versions alternate order after two preliminary iterations per version. Input restore copies are inside this timing. [Raw samples and profiles](replay.jsonl) contain both seeds. The right column shows the lower of the two speedups.

| Queries | Positions | Seed 831, prior → new | Seed 1729, prior → new | Speedup |
|---:|---:|---:|---:|---:|
| 945 | 32,499 | 120.89 → 81.31 | 120.92 → 81.31 | 1.49× |
| 928 | 163,840 | 170.21 → 133.34 | 170.19 → 133.37 | 1.28× |
| 1,686 | 133,429 | 207.84 → 171.34 | 210.41 → 173.41 | 1.21× |
| 2,486 | 171,168 | 313.32 → 283.31 | 313.66 → 284.12 | 1.10× |
| 947 | 64,760 | 131.08 → 94.18 | 131.12 → 94.26 | 1.39× |
| 1,061 | 40,715 | 123.56 → 86.59 | 123.58 → 86.65 | 1.43× |
| 672 | 4,291 | 104.82 → 68.35 | 104.80 → 68.35 | 1.53× |

## Attention and cache writes

For these short individual calls, measure CUDA graph replay separately. Each entry averages the two seed medians. Do not add these values to the eager timings. Each preparation graph contains eight independent projection buffers restored outside the timed region. Times are per invocation.

| Queries | Global prep (µs) | Sliding prep (µs) | Sliding (µs) | Global (ms) |
|---:|---:|---:|---:|---:|
| 945 | 51.14 → 8.45 | 60.41 → 7.81 | 60.43 → 34.96 | 1.813 → 1.503 |
| 928 | 50.56 → 8.45 | 59.53 → 7.68 | 59.23 → 34.96 | 7.298 → 7.299 |
| 1,686 | 82.30 → 10.50 | 101.64 → 11.52 | 93.81 → 50.48 | 10.557 → 10.553 |
| 2,486 | 118.02 → 12.16 | 144.64 → 14.28 | 139.22 → 82.59 | 20.068 → 20.014 |
| 947 | 52.86 → 10.74 | 60.29 → 7.55 | 58.59 → 33.98 | 2.944 → 2.943 |
| 1,061 | 54.92 → 8.58 | 65.66 → 7.94 | 60.64 → 33.30 | 2.035 → 2.034 |
| 672 | 40.45 → 7.68 | 46.21 → 6.91 | 45.41 → 31.84 | 0.202 → 0.201 |

- **Prepare.** Rotate the first 64 of each query and key head’s 192 dimensions, with explicit FP32 FMA order to preserve BF16 rounding. Write rotated K and scaled V directly to unique cache slots. The native operation uses two rotary calls, in-place V × 0.707 and indexed assignment. CUPTI measured 32.51 + 5.31 + 3.75 + 16.23 µs on the 945-row sliding layer versus 4.64 µs fused. The Q view aliases the temporary projection. Only cache copies of K and V are updated. Each tested query and cache value matched the old output exactly. The staging source was the native development snapshot of `mimo_native.py` with SHA-256 `ea0f0920af1f031d8fcbdcc7d4f9761182f7afdbbc55ee7c39ffdc52202e28fe`.
- **Sliding.** A tile spanning 16 positions and eight query heads per KV head needs at most 143 keys. Load 128 plus a masked 16, compute one maximum including the zero-value sink, and normalize once. The 945-row CUPTI kernel fell from 53.15 to 26.81 µs. Gate this path on BF16, SM103, window 128, group eight, a sink and at least 672 queries in the longest row.
- **Global.** The old table-capacity threshold of 32,768 misses 945/32,499. At 16,384–32,767 capacity on 148-SM B300, consider one to three splits for one BF16 sequence of 256–1,024 queries without a sink. Choose the fewest predicted waves per split with ties going to fewer splits. At 945/32,499 CUPTI recorded 1,805 µs before and 1,475 µs in attention plus 19 µs to merge and 1.4 µs for metadata after. The new three-way split adds 89.29 MiB of temporary memory at this shape. The previous maximum of 129 MiB plus 4 KiB is unchanged. Capacity comes from the host-side table width, so overprovisioning can trigger unnecessary splitting. The long-context kernel and schedule are unchanged. In a [separate sweep](waves.csv) over 28 query counts, two lengths and two seeds (nine interleaved samples per point), 4-way splitting at 790 queries and 16,353 positions regressed by 0.9% on seed 91. Restricting the choice to one through three splits kept that shape on the single pass and reduced latency by at least 4.6% at each changed sweep point. The small increases at 928 and on one 1,061 seed were below 0.04%.
- **Checks.** The maximum relative L2 against FP32 across sampled heads was 0.355%. This checks all heads in the first, middle and last query of each replay shape. Separate dense tests compare every head and row at causal, sink, page, multiple-request and tile boundaries. The 928/163,840 arithmetic floor of 2.760 ms from the [global study](../mimo-global/README.md) still leaves about 2.64× theoretical headroom over this run, before softmax, addressing or memory traffic.

## Packed experts

The [expert samples](experts.jsonl) list every timing and separate CUPTI profiles. Times below run from selected IDs and scores through alignment, three projections, SwiGLU and weighted reduction. Each cell gives milliseconds in order of original `627a1de`, prior `eae2f78` and new implementation. These are individual eager calls with independently generated weights and routes.

| Queries | Routes | Seed 831 | Seed 1729 |
|---:|---|---:|---:|
| 928 | regular | 3.069 / 2.195 / 1.502 | 3.158 / 2.202 / 1.515 |
| 928 | skewed | 3.403 / 2.610 / 1.752 | 3.453 / 2.618 / 1.763 |
| 672 | regular | 2.471 / 2.189 / 1.478 | 2.582 / 2.208 / 1.497 |
| 1,739 | regular | 3.173 / 2.433 / 1.683 | 3.269 / 2.437 / 1.689 |
| 2,486 | regular | 5.080 / 2.658 / 2.157 | 5.250 / 2.669 / 2.178 |
| 4,096 | regular | 6.734 / 3.852 / 3.164 | 6.702 / 3.779 / 3.116 |
| 945 | regular | 3.119 / 2.220 / 1.526 | 3.165 / 2.210 / 1.511 |
| 945 | skewed | 3.506 / 2.622 / 1.769 | 3.491 / 2.618 / 1.769 |
| 1,686 | regular | 3.213 / 2.398 / 1.667 | 3.186 / 2.381 / 1.651 |
| 1,888 | regular | 3.614 / 2.728 / 1.872 | 3.695 / 2.788 / 1.904 |
| 1,920 | regular | 3.676 / 2.661 / 1.891 | 3.721 / 2.662 / 1.921 |
| 1,984 | regular | 3.969 / 2.666 / 2.053 | 3.872 / 2.658 / 2.005 |
| 2,048 | regular | 4.194 / 2.674 / 2.170 | 4.133 / 2.671 / 2.138 |
| 2,049 | regular | 4.125 / 2.666 / 2.156 | 4.143 / 2.667 / 2.153 |
| 2,486 | skewed | 4.516 / 3.343 / 2.715 | 4.520 / 3.339 / 2.709 |

Move decoded weight rows to the M axis of the matrix multiply. Read each aligned word as eight E2M1 nibbles and emit explicit BF16 lanes, preserving scale-code handling and avoiding assumptions about inline assembly pack order. At 945 rows, CUPTI gate, up and down projections fell from 701, 701 and 637 µs to 473, 473 and 437 µs. Peak scratch remained 89.15 MiB versus 214.69 MiB originally. At 2,486 rows scratch remained 233.26 MiB.

Across 30 cases, every final output row had zero relative L2 against `eae2f78`. All showed more than a 3% win. Tests additionally cover independent unpacking, identity rows with random nibble positions, all E2M1 values crossed with all 256 E8M0 codes, skew and the 2,048 / 2,049 dispatch boundary. The projection crossover moved from 59 to 64 pairs per expert on average. At 2,048 rows the 64-row and 128-row variants measured 2.12 and 2.14 ms during screening. At 2,112 they measured 2.25 and 2.14 ms. The 64-row variant uses a 128-column K tile and three stages, the 128-row variant a 64-column K tile and four stages.

## Verification and cost

All 64 CUDA tests passed on the final kernels (49 attention and preparation, 15 experts). The first integrated sliding kernel failed four compile checks when a 128-column local score reused a variable from the 64-column shared loop. Distinct variable names fixed the conflict. Ten targeted window tests passed before the final full run.

This pass used 14 single-container Modal apps. Charging the full app lifetime plus three seconds per app at B300 plus maximum configured CPU and memory rates gives a conservative $2.541383 for this pass and $7.396639 across all 47 apps. Each app stopped with zero tasks. These estimates include startup, shutdown and unsuccessful candidates. They are separate from the provider invoice.

## Reproduce

From commit `9fe46bd` on a B300 with CUPTI, without model weights, run the following. The eager replay deliberately includes no model loader or production backend.

```bash
export PYTHONPATH=python:scripts
export D=$(mktemp -d)
git show eae2f78:python/trio_engine/kernels/mimo_attention.py > "$D/attention.py"
git show eae2f78:python/trio_engine/kernels/mimo_moe.py > "$D/baseline.py"
git show 627a1de:python/trio_engine/kernels/mimo_moe.py > "$D/pre_moe.py"
python -m pytest -q tests/kernels/test_mimo_global.py tests/kernels/test_mimo_moe.py
python scripts/mimo_prefill_bench.py --prior-attention "$D/attention.py" --prior-moe "$D/baseline.py" --runs 17 --profile
(
cd "$D" || exit 1
PYTHONPATH="$OLDPWD/python:$OLDPWD/scripts" python - <<'PY'
import json
from pathlib import Path

import torch
from mimo_moe_bench import compare, inputs, layer, load, profile
from trio_engine.kernels.mimo_moe import grouped

ops = {"eae2f78": load(Path("baseline.py")), "627a1de": load(Path("pre_moe.py")), "native": grouped}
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
            print(json.dumps(result), flush=True)
            del args
        del weights
PY
)
```
