# MiMo global prefill on live chunks

The 672-position preview in the replay fixture reaches the native model in
two chunks of 512 and 160 positions. In [the capacity test](https://github.com/triody-ai/trio-engine/pull/88),
one dense attention layer with 512 queries and 524,288 visible positions
took 220.89 ms on B300. This was a two-call mean on synthetic BF16 inputs.
The nine global layers retain the full prefix.

[The standalone kernel](https://github.com/triody-ai/trio-engine/pull/80)
used 32-position pages. Compact KV in the capacity test uses four positions
per page. The initial screen below ruled out that online reduction because
it changed downstream synthetic logits. Subsequent tests use the original
BF16 attention output as the target, including rounding in intermediate steps.

## Current implementation

Use one CUDA block with 256 threads per score row. Preserve the BF16
rounding after scaling, then reproduce the large-row FP32 reduction order
of [PyTorch 2.14.0](https://github.com/pytorch/pytorch/blob/v2.14.0/aten/src/ATen/native/cuda/SoftMax.cu).
Compute visibility from the causal suffix. Write BF16 probabilities back
in place. The kernel includes the entire history and masks future keys.

For the two live chunk sizes with at least 32,000 keys, physically pad
the key count to a multiple of eight for QK. On odd widths, also pair
each eight input features with eight zeros. This retains the product
grouping observed on the pinned stack. The softmax uses the original
logical row length and emulates the alignment of each unpadded row for
FP32 summation. The PV product preserves the original reduction order,
including the leading partial tile, and transposes the small output.
Transposing the probabilities would move up to 32 GiB per layer for
one preview chunk.

Even key counts with an unaligned stride use left padding to a multiple
of 16. After normalization, move the first `K % 64` weights to the front
and insert zeros after them. Insert the same zeros in V. This avoids
moving any other weights. Odd counts use a Triton kernel that widens
each group of eight terms to sixteen in registers after accounting for
the leading `K % 32` inputs. This avoids materializing a second matrix
of up to 64 GiB. Missing Triton leaves the odd PV step on PyTorch.

## Dispatch and fallback

This path serves single-device native MiMo inference with a causal suffix
from `_rows`. The CUDA kernel reconstructs that suffix from its lengths.
It cannot represent arbitrary user-supplied attention masks.

| Condition | Dispatch |
|---|---|
| B300 SM103, PyTorch `2.14.0+cu130`, BF16, 64 query heads, 4 KV groups, 192 key and 128 value channels | Eligible hardware and layout |
| Global causal mask, no sink, 128–512 queries, 16,384–524,288 keys inclusive | NVRTC normalization and output-order optimization |
| 160 or 512 queries, at least 32,000 keys, key count not divisible by 8 | Additional QK alignment and PV layout handling |
| Odd key count in the previous row, V stride `(1280, 1)`, Triton import succeeds | In-register PV expansion |
| 235 or 236 queries, at least 32,000 keys, even key count not divisible by 8 | [Live preview](../mimo-prefill-stalls/README.md) QK alignment and PV zero gap |
| No Triton import or a different V stride | PyTorch PV contraction |
| Other device, version, dtype or shape, sliding window, sink, no mask or nonempty `TRIO_REFERENCE_KERNELS` | Original native attention |
| CUDA stream capture, missing NVRTC or private PyTorch loader, failed NVRTC compilation, unaligned score pointer | Original native attention |

The CUDA 13.0 wheel supplies the optional NVRTC bindings. A private
PyTorch API loads the compiled module, so the exact version check is
intentional. The first call may compile CUDA or Triton code. Launch errors
propagate. The original native PyTorch path still requires enough memory
for its intermediates. This PR alone does not provide compact KV capacity.

## Revisions and integration

The [packed comparison](packed.jsonl) used Python 3.12 on one B300 SXM6
AC with the PyTorch CUDA 13.0 build above. The base was `41ea997` on
`mimo-flash-duplex`. The combined worker used the following native paths.

| Source | Revision | Role |
|---|---|---|
| [#86](https://github.com/triody-ai/trio-engine/pull/86) | `e449d46` | Single-token decode |
| [#88](https://github.com/triody-ai/trio-engine/pull/88) | `3d3381d` | Four-position compact pages and bounded softmax fallback |
| [#89](https://github.com/triody-ai/trio-engine/pull/89) | `193f8d3` | Grouped experts |
| [#90](https://github.com/triody-ai/trio-engine/pull/90) | `5cbc16a` vs `a44cb53` | Global prefill before and after packed conversion |

Both #86 and #88 conflict with #90 in `models/mimo_native.py` when
merged from this base. Write #88's compact KV slots before gathering
the live prefix. Keep both keyword arguments on the combined
`_attend(..., *, bounded=False, pv=None)`. Dispatch global prefill
after splitting KV and reshaping Q. On fallback preserve #88's bounded
normalization above 2³¹ scores. Keep #86's optional PV callback after
the fallback, with the original einsum last. Preserve local attention
and single-token decode. The combined timing uses this resolved layout.

Restore the same resident history before each comparison. With seed 831,
append 512 and 160 positions and then ten teacher-forced tokens. The
full-window case ends at 524,288 positions with 524,118 and 524,278 keys
during prefill. Check 18 global prefill calls, 94 grouped expert calls and
470 decode graph replays. Compare each output byte at all 12 positions.
The synthetic decoder omits checkpoint loading, vision, audio, networks,
client input and task quality.

## Cost before the thread-count change

In [a separate CUDA-event profile](packed-profile.jsonl) of `a44cb53` at
capacity, the two appends took 740 ms. Across all nine global layers,
QK took 106 ms, normalization 335 ms and PV 86 ms. Global attention
including gather and other overhead took 611 ms. These spans are nested.

For this materialized algorithm, nine layers process 202,886,148,096
scores across both appends. Three BF16 reads and one write during
normalization alone move 1.62 TB if each pass streams the whole matrix.
At an assumed 8 TB/s, that would take 203 ms. Including score writes
and probability reads in QK and PV raises the traffic estimate to 304 ms.
These are estimates for this layout. They ignore cache effects, other
tensors and the possibility of eliminating the score matrix.

The [guarded reciprocal trial](guarded-screen.jsonl) retained all
14,647,296 sampled logits in two warm pairs per length. At 90% the mean
turn changed from 1,249 to 1,240 ms and at capacity from 1,119 to
1,109 ms. The long-window gains were below 1%. Keep the original FP32
division to avoid the extra midpoint handling and its rounding assumptions.

## Preserving the FP32 sum with fewer physical threads

One CUDA block handles one row. Each of 256 threads tracks four FP32
sums. For thread t, sum u visits the same values, in the same order, as
logical lane t + 256u of the 1,024-thread PyTorch reduction. The first
partial load remains 1,024 lanes wide. The main loop still covers 4,096
columns per step. The last partial loop advances by 1,024 positions.
The warp tree uses distances 16, 8, 4, 2 and 1. Lane zero stores each
partial sum at its original warp index. A second warp reduction in the
same order combines all 32 partial sums. This exposes independent additions
while keeping rounding and division unchanged.

The maximum and probability writeback use 256 physical threads. For
unaligned rows the initial scalar segment spans 256 positions. The
vector loop starts after that segment, so it cannot write the preceding
row. The causal mask loop covers up to 511 positions in two iterations.
This change retains three reads and one write per score in the normalization
step. It optimizes latency hiding and cache behavior without reducing
the size of the materialized score matrix.

The [B300 comparison](lanes.jsonl) used the same `a44cb53` global
attention control and native model in both arms, changing only
normalization in the candidate. Decode used #86 `2f2538d`. Compact
KV and grouped prefill used #88 `3d3381d` and #89 `193f8d3`.
Each length had one excluded warm-up and five alternating pairs.
The table reports median milliseconds and percent reductions. All
36,618,240 sampled logits matched byte for byte across 240 positions.

| Positions | Prior prefill | New prefill | Reduction | Prior turn | New turn | Reduction |
|---:|---:|---:|---:|---:|---:|---:|
| 32,499 | 182.41 | 176.50 | 3.2% | 449.22 | 442.80 | 1.4% |
| 163,840 | 311.46 | 307.29 | 1.3% | 585.16 | 580.33 | 0.8% |
| 471,859 | 892.23 | 870.32 | 2.5% | 1,213.19 | 1,190.69 | 1.9% |
| 524,288 | 744.50 | 718.01 | 3.6% | 1,082.72 | 1,056.40 | 2.4% |

In the separate CUDA-event profile, normalization took 276 ms at 90%
and 305 ms at capacity across both chunks. All 31 combined kernel tests
and all 98 random and cancellation-sensitive PV checks passed. These
measurements use a resident prefix and synthetic weights. The earlier
layout measurements below refer to the 1,024-thread implementation.

## Packed conversion

Use the two-lane BF16 conversion instruction for scaling and writing
adjacent values. [Two alternating pairs](packed.jsonl) at 90% lowered
mean prefill from 911 to 891 ms and the synthetic turn from 1,277 to
1,257 ms. At capacity, prefill fell from 759 to 737 ms and the turn fell
from 1,142 to 1,120 ms. All 7,323,648 sampled logits matched.

## Odd-width accumulation

The [odd-width decoder check](odd-pv.jsonl) compares two ways to add
zero terms in registers. The new kernel reads contiguous groups from
the probability row and inserts zeros with a register permutation.
Both paths use 16-wide products with eight real inputs. Three warm
alternating pairs at 471,859 positions lowered mean prefill from 978 ms
to 905 ms and the turn from 1,339 to 1,267 ms. At 32,499 positions the
change was 185 to 180 ms for prefill and 397 to 394 ms for the turn.
All 10,985,472 sampled logits matched. This check also repeated all 98
random and cancellation-sensitive PV cases with no differences.

## Causal masking

The normalized row has at most 511 future columns. Initialize only those
to negative infinity before computing the maximum. The three scans then
run without checking a causal predicate on every value. With [two warm
alternating pairs](mask.jsonl) per length and single-token decode held
fixed, the mean full-window prefill fell from 810 ms to 762 ms. At 90%,
it fell from 1,023 ms to 981 ms. All 14,647,296 sampled logits matched.

## PV and occupancy experiments

[A launch-configuration comparison](occupancy.jsonl) tested the original
single-row kernel against an eightfold unroll and a launch bound of two
1,024-thread blocks per SM. Two alternating pairs at capacity lowered
mean prefill from 993 to 963 ms. At 90%, it fell from 1,264 to 1,236 ms.
All 7,323,648 sampled logits matched byte for byte.

[The PV screen](value-screen.jsonl) includes 62 normalization and output
comparisons on even widths and ten odd-width cases that compare five Triton
tile shapes. The screen also exercises the integrated contraction on 98
combinations of chunk size and key count. Half the rows of each case use
large, cancelling values. All output bits matched the PyTorch comparison.
For 512 queries and 471,689 keys, the median of three warm PV samples
fell from 33.24 ms to 20.13 ms with a 128 by 128 tile. For 160 queries
and 471,849 keys, a 64 by 128 tile lowered it from 26.08 ms to 15.82 ms.
The expanded timing excludes allocating and populating the expanded
matrix, so it cannot measure the cost of that alternative.

[Two alternating native decoder pairs](value.jsonl) per length compared
the PV layout with the previous revision, holding single-token decode
fixed. Both `q1` and `candidate` checked all logits against a common
baseline. At each length, 24 sampled tensors of 152,576 logits per
variant were byte-identical. Times below are means in milliseconds.

| Positions | Prior prefill | New prefill | Prior whole | New whole |
|---:|---:|---:|---:|---:|
| 32,499 | 200 | 189 | — | — |
| 163,840 | 388 | 338 | 606 | 555 |
| 471,859 | 1,233 | 1,018 | 1,584 | 1,369 |
| 524,288 | 961 | 805 | 1,328 | 1,172 |

The short case had a large first-use decode outlier. Its full turn
is omitted. A B300 run also passed the 30 tests of the combined kernel
suite. The script at the bottom reproduces the single-layer checks
without requiring the other PRs.

## Earlier layout experiments

[Single-layer checks](layouts.jsonl) include random values at seed 831
and cancellation stress at seed 1729. Each measured pair alternates
execution order over five samples. The checks and timings below come
from separate experiments on the same target stack.

* `even` compares each element after QK, softmax and PV with and without
  aligned QK writes on even key counts. All 54 cases matched. On 512
  queries and 524,118 keys the median layer time fell from 125.47 ms to
  101.62 ms. In [the paired decoder check](pitch.jsonl), the full-window
  turn fell from 3,059 ms to 2,832 ms. Odd widths were a control.
* `pv` compares contraction output order across 32 cases. Variant 0
  requests query-major output directly, 1 transposes the result after
  einsum and 2 does the same with bmm. All matched. With 512 queries
  and 471,689 keys, variant 1 lowered temporary peak allocation from
  30.92 GB to 16.78 MB and PV time from 64.03 ms to 30.15 ms. In
  [the paired decoder check](transpose.jsonl), times fell from 3,414 ms
  to 3,001 ms at 90% of the window and from 2,788 ms to 2,391 ms at capacity.
* `shift` compares QK, softmax and PV at 60 widths, chunk sizes and
  seeds, including odd key counts. The three mismatch counts were zero
  for every case. With 512 queries and 471,689 keys, median layer time
  fell from 119.10 ms to 76.42 ms. The [decoder check](shift.jsonl)
  holds single-token decode fixed between `q1` and `candidate`.
  At 90%, the turn fell from 2,214 ms to 1,738 ms. At capacity, an even
  width, it rose from 1,464 ms to 1,471 ms. The separate `baseline`
  entry has a different decode path.

These are single warm decoder pairs on synthetic inputs. Each run
checked all 152,576 logits at each sampled position. Compare variants
within each run. Differences between runs also include the other
optimizations described below.

## Earlier normalization experiments

[Direct normalization checks](normalization.jsonl) span 22 key counts and
four input distributions. In this screen, nv used scalar stores and mode1
used vector stores. Both agreed with the Triton implementation below on
776,527,552 BF16 elements. The final kernel uses four-value loads and
stores. On 512 queries at 524,118 keys, median normalization time fell
from 75.42 ms for Triton to 36.29 ms for mode1 across five alternating calls.

The [prototype decoder check](cuda-screen.jsonl) compared mode1 with Triton.
The [integrated CUDA run](cuda.jsonl) compared the final implementation
against the original torch operator with the same grouped MLP on both sides.
The two experiments ran separately. Each used a single warm pair per context.
The integrated check counted exactly 18 calls for every preview, zero for
the baseline, and compared every byte in 48 output-logit tensors.
A recoverable allocation retry occurred on the full-window pair.

| Final positions | Torch global ms | CUDA global ms | Torch whole ms | CUDA whole ms |
|---:|---:|---:|---:|---:|
| 32,499 | 241 | 143 | 574 | 475 |
| 163,840 | 1,003 | 521 | 1,648 | 1,181 |
| 471,859 | 3,480 | 2,018 | 4,851 | 3,389 |
| 524,288 | 3,213 | 1,661 | 4,687 | 3,130 |

The integrated runner used #86, #88 and the updated grouped experts from #89.
The control and treatment differ only in the global prefill dispatch.
The model process took 19.64 ms to load the kernel after tests had already
warmed the compiler cache. Cold compilation is excluded. The model used
synthetic weights and a populated prefix. The timing limits below apply.

## Earlier synthetic B300 screen

[Five separate profiles](profile.jsonl) per shape on the native BF16 path
include allocation and gather from compact pages. With 512 queries and
524,118 keys, median kernel times in milliseconds were 4.68 for gather,
34.62 for QK, 10.25 for scaling, 61.79 for masking, 102.87 for the casts
and softmax, and 55.32 for PV. Long rows repeatedly read and write the entire
score matrix just to mask a small causal tail.

The [paged kernel experiment](pager.jsonl) used #80 at b6274bc for global
prefill only. It changed 35 of 48 greedy choices across four synthetic
sequences. We rejected it. Random weights can amplify rounding errors.
These counts do not measure real-model task quality.

The [Triton screen](screen.jsonl) combines scaling, BF16 rounding, causal
masking and FP32 expansion. It keeps the original shapes of both matrix
products and calls the same PyTorch FP32 softmax for four heads at a time.
This preserves row alignment even at odd key counts. Each of the 51 tested
shape, seed, head-count and block-size combinations matched all reference
output values. A tuple in the timing data denotes heads and block size.
The baseline, labeled None, is the dense implementation from #88.

For 512 queries at 524,118 keys the median of three warm alternating
CUDA-event samples fell from 264.76 to 165.26 ms at seed 831. At seed 1729
it fell from 264.76 to 165.26 ms. The candidate used four heads and 1,024
elements per block. Increasing to eight heads saved under 1% on this shape.
The sweep excludes gather, allocation of inputs, and compilation.

## Earlier Triton decoder check

[One exploratory pair per length](triton.jsonl) compares #86, #88 and #89
together with and without the Triton variant on one B300. The native
48-layer stepper used synthetic packed weights, shuffled BF16 KV, and
teacher-forced inputs. For both variants each trial restores the same
sliding state, appends 512 and 160 positions, then runs ten single-token
steps. All 48 logits tensors of 152,576 elements matched byte for byte.

| Final position count | Global baseline ms | Global Triton ms | Whole baseline ms | Whole Triton ms |
|---:|---:|---:|---:|---:|
| 32,499 | 251 | 170 | 2,138 | 1,969 |
| 163,840 | 1,023 | 722 | 3,370 | 2,801 |
| 471,859 | 3,544 | 2,472 | 6,366 | 5,287 |
| 524,288 | 3,272 | 2,184 | 6,051 | 5,085 |

Global times sum event spans on nine prefill layers. Whole times add the
wall times for the two appends and ten decode steps. They exclude ingesting
the initial history, media encoding, client operations and network.
The single pairs include profiling and host noise. Only compare rows across
columns within this run.

## Reproduce the single-layer comparison

Use one B300, PyTorch 2.14.0+cu130 and native Trio. From the repository root,
run the following commands. The script checks every output byte and records
seven warm samples for each implementation. The compact KV layout for
whole-model runs requires #88 separately.

```sh
PYTHONPATH=python python -m pytest -q tests/kernels/test_mimo_global_prefill.py
PYTHONPATH=python python scripts/mimo_global_live_bench.py
```

## Experimental tail chunks

[Unaligned tails](tails.md) reports a separate single-layer screen and
provides a two-seed replay. The experiment leaves the dispatch table and
all measurements above unchanged.
