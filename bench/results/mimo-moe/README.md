# MiMo packed experts on one B300

Commit `d92032d` accelerates a standalone native expert layer relative to the original grouped operator in `627a1de`. At 928 rows the entire operation takes 2.18–2.19 ms on synthetic regular routes and 2.59–2.60 ms under skew. The branch lacks the full native MiMo executor. These measurements establish operator performance only. The historical FlashInfer MXFP8 experiment used a different activation format and is outside this comparison.

## Workload

On 2026-12-27 we ran PyTorch 2.14.0+cu130, Triton 3.8.0 and driver 620.70.10 on an NVIDIA B300 SXM6 AC with 148 SMs. The benchmark generates one TP1 layer with 256 experts, width 4096, intermediate width 2048 and eight selected experts per row. Packed E2M1 weights and one E8M0 scale per 32 elements share an arena with nonzero offsets and strides that place later experts beyond 2 GiB. Activations and outputs are BF16. Accumulation and mixing use FP32.

Inputs are synthetic. Regular routing uses sigmoid scores from random hidden states and a random gate. Skewed routing adds 0.4 to the last eight experts for selection only. The timed call starts with selected IDs and normalized scores. It includes alignment, all three projections, SiLU, multiplication, temporary allocations and weighted reduction. It excludes gate scoring, top-k, input generation, JIT, verification and profiling. Each table entry is a median of 17 warm CUDA-event samples per implementation with alternating call order. [Raw measurements](samples.jsonl) include every time and a separate CUPTI profile.

| Seed | Rows | Routing | Busiest expert | Baseline (ms) | Native (ms) | Speedup | Max row relative L2 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 831 | 928 | regular | 51 | 2.993 | 2.181 | 1.37× | 0.0158% |
| 831 | 928 | skewed | 510 | 3.387 | 2.594 | 1.31× | 0.0164% |
| 831 | 672 | regular | 33 | 2.463 | 2.185 | 1.13× | 0.0154% |
| 831 | 1739 | regular | 74 | 3.175 | 2.431 | 1.31× | 0.0308% |
| 831 | 2486 | regular | 109 | 5.061 | 2.653 | 1.91× | 0.0161% |
| 831 | 4096 | regular | 163 | 6.620 | 3.833 | 1.73× | 0.0179% |
| 1729 | 928 | regular | 44 | 3.048 | 2.188 | 1.39× | 0.0313% |
| 1729 | 928 | skewed | 495 | 3.335 | 2.601 | 1.28× | 0.0151% |
| 1729 | 672 | regular | 33 | 2.472 | 2.186 | 1.13× | 0.0167% |
| 1729 | 1739 | regular | 82 | 3.164 | 2.426 | 1.30× | 0.0156% |
| 1729 | 2486 | regular | 96 | 5.131 | 2.649 | 1.94× | 0.0328% |
| 1729 | 4096 | regular | 168 | 6.590 | 3.765 | 1.75× | 0.0306% |

## Decisions and verification

At 928 regular rows, seed 831, baseline times ranged from 2.890 to 3.071 ms and native times from 2.166 to 2.243 ms. CUPTI recorded 53 CUDA activities totaling 2.875 ms for the baseline and 10 totaling 2.126 ms for the optimized version. PyTorch peak temporary allocation excluding the returned output fell from 211.37 to 88.09 MiB. Gate, up and down projections still accounted for 713, 714 and 649 µs respectively. The next bottleneck remains the projections.

- A single-block histogram and prefix sum assign padded expert ranges. Atomic scatter may reorder pairs within an expert. Each result goes back to its original pair index before the weighted reduction. Fusing the latter removes the full-size FP32 product buffer.
- At 928 rows the original three projections took about 854 µs each. A 64-row tile avoids reading and decoding the same weights again for experts with 33 to 64 pairs. Direct integer unpack and a fused gate/up projection lost in screening. The selected implementation looks up BF16 bytes with PTX permutations, joins low and high nibbles explicitly and multiplies BF16 pairs by their block scales. All expert base offsets stay 64-bit.
- A tile sweep favored 64 rows at 1,856 tokens (2.56 vs 2.62 ms) and 128 at 1,920 (2.63 vs 2.71 ms). Switch above 59 pairs per expert on average. Dispatch covers contiguous SM103 TP1 prefill inputs with 672 to 4,096 rows and FP32 mixing weights. Explicit tile overrides and other workloads keep the original path.
- Every output row must have relative L2 below 2% against the frozen operator with a norm floor of 1e-8. All 12 cases also cleared a 3% timing improvement. Eleven GPU tests passed. Independent dense references cover every row on smaller inputs and the first, middle and last rows at 928 and 2,486 tokens, including expert 255. Additional checks cover heavy route skew and all 16 E2M1 values crossed with all 256 scale bytes. To match the frozen SM103 implementation, scale code 0 yields zero and 255 yields NaN. Scale code 1 times 0.5 preserves the BF16 subnormal 2^-127.

## Reproduce

Run from the checkout with CUDA and CUPTI available. The frozen file comes from the native MiMo development checkout and has SHA-256 `a6c6549bd869e893d5e7501a0904d6d939d67c0e7a4df1fd4175df16327d2f61`.

```bash
baseline=$(mktemp -d)/baseline.py
git show 627a1de:python/trio_engine/kernels/mimo_moe.py > "$baseline"
PYTHONPATH=python python -m pytest -q tests/kernels/test_mimo_moe.py
PYTHONPATH=python python scripts/mimo_moe_bench.py --baseline "$baseline" --runs 17 --profile
```
