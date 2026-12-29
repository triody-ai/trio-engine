# Third B300 pass on global prefill

At 928 queries and 163,840 positions, this pass matched [the previous operator](second-pass.md) within noise. The original-to-current speedup remains 2.83×. At 1,061, 1,686 and 2,486 queries the new schedule reduced operator time by 5.0% to 10.0% on both seeds. No model or service ran.

## Where the time went

A one-layer profile of `bd13e09` spent 7.187 ms inside the paged kernel at 928 queries. Each block used 213,584 bytes of shared memory. At 888 queries, 1,776 blocks fill 12 waves on 148 SMs. At 889 queries 1,792 blocks need a thirteenth wave. Median time rose from 6.745 to 7.289 ms. At 928 queries we had 1,856 of 1,924 slots occupied, so perfect wave balancing alone could recover only about 3.5% of wall time.

We tested alternate KV stripes, page orderings, mappings of heads to blocks, warp specialization, accumulator buffering and decompositions of both matrix products. No change at 928 queries cleared the 3% threshold on both seeds. Two-CTA compilation failed in Triton's CTA planner. The GPU kernel stays unchanged.

The previous dispatcher disabled KV splitting beyond 1,024 queries to bound scratch memory. The new schedule applies only on 148-SM compute capability 10.3, for one sink-free BF16 global sequence with 1,025 to 4,096 queries and page table capacity of at least 32,768 positions.

- A slice of 888 queries covers three groups of 37 tiles, each tile spanning eight queries. Four KV heads fill 148 SMs for each group per split.
- Leave 478 to 1,365 queries for the last slice. This avoids launching a tiny remainder. A fixed 888-row cut left eight queries at 1,784 rows and made that case 14% slower.
- For the final slice choose between two and four splits to minimize the estimated number of waves divided by the split count. Keep at most 4,096 query and split pairs live. Reuse the same partial buffers and row index for all slices.
- Trim only the pending suffix from the sequence length on the GPU. Earlier slices remain fully visible through the original page table. Views of Q and the output need no concatenation.

## Measurements

We used the [same input layout and software](README.md#scope) on one B300. The table compares the original operator (`5205b37`), the previous version (`bd13e09`) and this one. Medians use 17 warmed CUDA-event samples per version, reversing call order each iteration. Percentage change compares this pass to the previous one. The [raw samples](third-pass.jsonl) include first, middle and last query checks against FP32. All checked row and per-head relative L2 errors were below 0.3%.

| Seed | Context | Queries | Original ms | Previous ms | Current ms | Time change | Worst head error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 91 | 163,840 | 928 | 20.542 | 7.255 | 7.258 | +0.04% | 0.275% |
| 91 | 40,715 | 1061 | 5.124 | 2.285 | 2.060 | -9.82% | 0.280% |
| 91 | 133,429 | 1686 | 25.060 | 11.004 | 10.452 | -5.02% | 0.281% |
| 91 | 171,168 | 2486 | 48.062 | 21.099 | 19.668 | -6.78% | 0.281% |
| 91 | 180,177 | 957 | 22.597 | 7.963 | 7.968 | +0.05% | 0.268% |
| 91 | 49,152 | 928 | 6.165 | 2.262 | 2.266 | +0.20% | 0.269% |
| 91 | 4,291 | 672 | 0.422 | 0.214 | 0.214 | +0.43% | 0.281% |
| 91 | 133,429 | 1784 | 29.129 | 12.848 | 11.389 | -11.36% | 0.295% |
| 1729 | 163,840 | 928 | 20.542 | 7.261 | 7.266 | +0.07% | 0.297% |
| 1729 | 40,715 | 1061 | 5.121 | 2.285 | 2.057 | -9.95% | 0.285% |
| 1729 | 133,429 | 1686 | 25.058 | 11.008 | 10.450 | -5.07% | 0.278% |
| 1729 | 171,168 | 2486 | 48.063 | 21.090 | 19.666 | -6.75% | 0.286% |
| 1729 | 180,177 | 957 | 22.598 | 7.958 | 7.963 | +0.05% | 0.280% |
| 1729 | 49,152 | 928 | 6.166 | 2.264 | 2.268 | +0.18% | 0.268% |
| 1729 | 4,291 | 672 | 0.422 | 0.213 | 0.214 | +0.32% | 0.284% |
| 1729 | 133,429 | 1784 | 29.130 | 12.853 | 11.395 | -11.34% | 0.288% |

The time ranges for the previous and current versions overlap at 928 queries. With seed 91 they span 7.246–7.270 and 7.230–7.276 ms. At 2,486 queries they span 21.079–21.140 and 19.605–19.703 ms.

### CUDA profiles and memory

Separate profiler runs at seed 91 include the metadata kernels, all slices and all reductions. Workspace is the peak allocated memory minus the allocation remaining while the output is live. This excludes output padding. The raw profiler field `scratch_bytes` subtracts only the logical output size, so it can include allocator padding.

| Context | Queries | Previous GPU ms | Current GPU ms | Workspace MiB |
|---:|---:|---:|---:|---:|
| 163,840 | 928 | 7.234 | 7.227 | 116.91 |
| 40,715 | 1061 | 2.264 | 2.022 | 100.25 |
| 133,429 | 1686 | 10.991 | 10.402 | 111.87 |
| 171,168 | 2486 | 21.073 | 19.598 | 111.87 |
| 180,177 | 957 | 7.959 | 7.958 | 120.56 |
| 49,152 | 928 | 2.240 | 2.235 | 116.91 |
| 4,291 | 672 | 0.195 | 0.194 | 0.00 |
| 133,429 | 1784 | 12.821 | 11.335 | 112.88 |

At 32,771 positions, the measured workspace was 135,270,400 bytes at 1,024 queries, 135,239,168 at 1,365 and 117,306,368 at 1,366. It was 117,306,880 at 1,912 queries and 117,306,368 at both 2,486 and 4,096. The original limit of 129 MiB plus 4 KiB holds. Above 4,096 queries, execution returns to the original unsplit path.

### Longer input shapes

We replayed only the query counts and context lengths above 1,024 queries from two earlier workloads, with new synthetic inputs at seed 91. The [47 shape records](long-prefill.jsonl) include seven samples per side. The sums of per-shape medians fell from 486.821 to 458.458 ms (5.83%) across 40 holdout inputs and from 14.494 to 13.369 ms (7.76%) across seven fresh inputs. These are operator totals. The allocator retried several large synthetic inputs during setup, outside the timed region. All 47 comparisons completed.

## Reproduce

Run from the repository root in the environment linked above. The 27 CUDA cases verify every query and every head, including noncontiguous Q, shuffled padded chunks, split and slice boundaries, decode, sinks, windows and packed requests.

```sh
export PYTHONPATH=python:scripts
git show 5205b37:python/trio_engine/kernels/mimo_attention.py > /tmp/original.py
git show bd13e09:python/trio_engine/kernels/mimo_attention.py > /tmp/previous.py
python -m pytest -q tests/kernels/test_mimo_global.py
python - <<'PYTHON'
import json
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
    for file in ("third-pass", "long-prefill"):
        for line in Path(f"bench/results/mimo-global/{file}.jsonl").read_text().splitlines():
            row = json.loads(line)
            torch.cuda.empty_cache()
            args = inputs(row["length"], row["rows"], row.get("seed", 91))
            if file == "third-pass":
                print(compare(ops, args, row["length"], 17))
                if row["seed"] == 91:
                    print({k: profile_cuda(fn, args) for k, fn in ops.items()})
            else:
                pair = {"control": ops["previous"], "native": attention}
                print(compare(pair, args, row["length"], 7))
            del args
PYTHON
```
