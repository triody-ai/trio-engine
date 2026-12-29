# Second B300 pass on global prefill

The [first pass](README.md) measured the original native operator in `5205b37` and the split implementation in `493c3fc`. This pass compares both with the new implementation on the same device and synthetic data. Every call includes workspace allocation and the split reduction. This branch still lacks the native MiMo executor.

## Measurements

Each cell is the median of 17 warm CUDA-event samples, in milliseconds. We reverse the three-way order after each sample. We check the first, middle and last query against FP32 per row and per head before timing. The [raw samples](second-pass.jsonl) include the full distributions and CUDA profiles. All measurements use 32-position shuffled pages, a stride of 111,360 BF16 elements, 64 query heads and four KV heads.

| Seed | Context | Queries | Original ms | Previous ms | New ms | Speedup over original | Time saved vs previous | Worst sampled head error |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 91 | 163,840 | 928 | 20.577 | 7.885 | 7.265 | 2.832× | 7.87% | 0.275% |
| 91 | 49,152 | 928 | 6.198 | 2.550 | 2.292 | 2.704× | 10.11% | 0.269% |
| 91 | 180,177 | 957 | 22.637 | 8.730 | 7.974 | 2.839× | 8.67% | 0.268% |
| 91 | 4,291 | 672 | 0.449 | 0.287 | 0.240 | 1.874× | 16.58% | 0.281% |
| 1729 | 163,840 | 928 | 20.586 | 7.888 | 7.272 | 2.831× | 7.82% | 0.297% |
| 1729 | 49,152 | 928 | 6.198 | 2.552 | 2.296 | 2.700× | 10.04% | 0.268% |
| 1729 | 180,177 | 957 | 22.631 | 8.732 | 7.973 | 2.839× | 8.69% | 0.280% |
| 1729 | 4,291 | 672 | 0.448 | 0.288 | 0.238 | 1.882× | 17.30% | 0.284% |

- Seed 91 ranged from 20.569 to 20.874 ms originally, 7.875 to 7.934 ms previously and 7.220 to 7.293 ms now.
- Seed 1729 ranged from 20.573 to 20.602 ms originally, 7.873 to 7.909 ms previously and 7.210 to 7.301 ms now.

For seed 91 at 163,840 positions, a separate CUDA profiler pass recorded 20.528, 7.809 and 7.200 ms for the three versions. The new attention kernel itself took 7.173 ms. The remaining 26.8 µs cover the index vector and reduction. Extra peak allocation excluding output stayed at 116.91 MiB.

At 928 queries, the two dense products still require 6.210 TFLOPs. Relative to the [2.760 ms arithmetic floor](README.md#why-the-kernel-changed), additional speedup is bounded by 2.63× on this GPU even if memory and softmax took no time.

## Evidence behind the change

The first pass spent 7.840 ms of 7.868 ms in the paged attention kernel. We screened changes to that loop with the same inputs and numerical checks. The acceptance threshold was a reduction above 3% on both seeds, outside timing noise.

- The first screen used 11 alternating samples per seed. At seed 91 the control took 7.862 ms. Turning off accumulator buffering reduced the compiler spill count from 78 to zero while raising latency to 11.165 ms. The compiler count alone cannot establish dynamic spill cost. Independent tile normalization took 9.596 ms. Broadcasting each page entry took 7.738 ms, below our improvement threshold.
- The second screen paired page broadcasting with individual changes. At seed 91 the control took 7.926 ms. Delaying each value product until the next iteration took 9.998 ms. Compiling page strides as constants took 7.585 ms. Changing the order within a fully visible tile took 7.565 ms on the single-page chunk workload. That prototype assumed a specific layout, so the next screen kept the original general address calculation for masked tiles and other page sizes.
- The third screen used nine samples per seed. On seed 91 the control took 8.122 ms. Compiling constant strides alone took 8.046 ms. Interleaving four complete pages at the same token offset took 7.618 ms, or 7.453 ms with constant strides. Limiting the masked tail to a single pipeline stage brought this to 7.370 ms. Seed 1729 moved from 8.065 to 7.383 ms.

A full 128-key tile covers four aligned pages at 32 keys per page. We form four 64-bit base addresses and combine them with 32 token offsets. This changes the reduction order but preserves every key and its paired value. The causal frontier uses the original order and mask. A three-stage pipeline covers the long visible prefix. One stage handles the last one or two masked tiles. Other attention paths retain their launch defaults. Specializing the three physical strides can cause extra compilation when the KV layout changes.

The 19 CUDA regression cases check every query and head against FP32, including nonaligned ends, packed requests, sink bias, sliding windows, decode and split prefill with three padded 32-position pages per chunk.

Both passes together used 14 single-use Modal apps, all stopped with zero remaining tasks. The conservative cost estimate was $2.736. It charges every second from creation through shutdown, including setup, plus three seconds per app, at the full B300, four-core and 16 GiB rates. Total time was 1,016 seconds before that margin.

## Reproduce

Use the CUDA environment from the [first pass](README.md#scope). Run from the repository root.

```sh
export PYTHONPATH=python:scripts
git show 5205b37:python/trio_engine/kernels/mimo_attention.py > /tmp/original.py
git show 493c3fc:python/trio_engine/kernels/mimo_attention.py > /tmp/previous.py
python -m pytest -q tests/kernels/test_mimo_global.py
python - <<'PYTHON'
from pathlib import Path

import torch
from mimo_global_bench import compare, inputs, load_baseline, profile_cuda
from trio_engine.kernels.mimo_attention import attention

ops = {
    "original": load_baseline(Path("/tmp/original.py")),
    "previous": load_baseline(Path("/tmp/previous.py")),
    "native": attention,
}
with torch.inference_mode():
    for seed in (91, 1729):
        for length, count in [(163840, 928), (49152, 928), (180177, 957), (4291, 672)]:
            args = inputs(length, count, seed)
            print(seed, compare(ops, args, length, 17))
            if seed == 91:
                print({k: profile_cuda(fn, args) for k, fn in ops.items()})
            del args
PYTHON
```
