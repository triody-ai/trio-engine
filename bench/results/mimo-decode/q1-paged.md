# Single-stream global attention at long context

At 512 Ki positions the median of five paired frame means fell from
37.52 to 25.27 ms per model step. All five improved. Set
`TRIO_MIMO_PAGED_DECODE=1` to opt in. Leave it unset to keep the previous
BF16 reduction order. This experiment covers a narrow desktop task.

## Measurements

[Paired rows](q1/pairs.csv) include batch construction, all 48 layers and
sampling. A is the original path. B reads K and V directly from the
page table in four groups and combines the partial outputs in FP32.

| Prefix tier | A median (range), ms | B median (range), ms | Top-1 agreement |
| --- | ---: | ---: | ---: |
| 64 Ki | 12.009 (11.886–12.057) | 10.492 (10.393–10.525) | 49/50 |
| 512 Ki | 37.518 (37.106–38.400) | 25.269 (24.990–25.737) | 50/50 |

[Free generation](q1/live.csv) used separate sessions in A then B order.
Both hit all ten targets and generated the same coordinates, click and EOS.
Each frame produced 11 tokens, including the first token from prefill.
For 512 Ki the mean of the ten decode intervals per frame fell from
37.49 to 26.10 ms. Mean frame time including rendering and prefill fell
from 602.22 to 488.10 ms. The four warm 64 Ki frames averaged 244.86
and 233.14 ms. The first 64 Ki frame on each path includes startup work.
The CSV retains both first frames.

In fixed-input replay the disagreement at K=63,141 was the last digit
of the x coordinate (480 vs 481, inside [450, 510)). Both paths on
their own histories generated 481. Each also retrieved 7319 instead
of the distractor 4062 from the first user message at the end of the
long session. Both returned raw digits despite a request for a say
command. This checks recall only. The five images share a target row.
Broader task quality remains unmeasured.

## Attribution

[Kineto ranges](q1/trace.csv) cover the second image's ten decode steps
per tier and path, separately from timing. Match GPU operations to CPU
annotations by launch correlation, clip to each step and count overlapping
GPU time once. Gaps are wall time without traced GPU work. Build is the
CPU interval in ArBatch.build. Overlap is GPU work during that interval.
The profiler changes host timing, particularly at 64 Ki.

| Tier | Path | Wall ms | GPU busy ms | Gaps ms | Build ms | Overlap ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 64 Ki | A | 14.174 | 9.355 | 4.820 | 1.881 | 0.023 |
| 64 Ki | B | 12.025 | 7.806 | 4.220 | 1.640 | 0.022 |
| 512 Ki | A | 37.218 | 21.998 | 15.220 | 13.453 | 0.029 |
| 512 Ki | B | 25.585 | 9.526 | 16.059 | 14.095 | 0.029 |

Each B step ran nine split and nine merge kernels, including odd, even
and eight-aligned lengths. At 512 Ki those kernels averaged 2.025 and
0.031 ms total per step. Reading 521,683 positions × 9 layers × 4 KV
groups × 320 BF16 elements once at 7.7 TB/s takes 1.561 ms. This is
about 76% of the ideal useful bandwidth, without HBM counters.
[CUDA event ranges](q1/events.csv) include launch gaps. The full global
attention ranges including surrounding projections went from 15.716 to
3.245 ms. The subranges nest, so do not add them to their parent.

[Page-table diagnostic](q1/page-cost.csv) replaces only the Rust Step's
pages getter with an already packed int32 array, outside timing. Run
packed, original, original, packed with the same KV. At 512 Ki the
original averaged 37.07 ms and the prepacked version 23.53 ms. At 64 Ki
the figures were 11.55 and 10.53 ms. A separate probe times the three
pages accesses and assignment to NumPy. Its median rose from 0.95 to
7.92 ms. These diagnostics overlap. See [#115](https://github.com/triody-ai/trio-engine/issues/115).

## Reproduction protocol

1. Use revision 8f6cdb0, one B300 SXM6 AC, PyTorch 2.14.0+cu130 and
   XiaomiMiMo/MiMo-V2.6-Flash-RL at 9ab15d2. Use the native executor
   with one session, context 524288, 180 GiB arena budget, batch 1024,
   four tokens per page, online prefill fold4-b3 and media graphs off.
2. Use the [harness replay](../../harness_replay/README.md) capture with
   SHA-256 `5a4d6c28439e8b10d384c9225362eed2193ed96026ffe630ffeeb6f867afda32`.
   Select zero-based cut/content indices (6,5), (5,2), (0,5), (10,28),
   (6,2). Pad with repeated neutral desktop text to 61,633 positions
   and later 520,173. Retain all previous turns within each session.
   Ask for a move and click on the latest blue square, greedy, cap 32.
3. Trace A before testing B. Run the B300 test
   `pytest tests/kernels/test_mimo_decode.py -k test_paged_decode`
   for FP32 comparisons at six lengths. Replay the same recorded decode
   inputs from B on both paths. Restore the 39 local rings and global
   history at the start of each frame. Exclude warmup and tracing.
   Alternate AB and BA by frame. Compare logits in an untimed pass.
4. [Sweep](q1/sweep.csv) the first global layer's query and actual KV at
   K=521,679. Rotate 37 stripe sizes across 12 rounds, reversing on
   alternate rounds. Median time at 3,584 positions was 224.24 µs versus
   234.46 µs at 2,048. Keep the whole-model tested 2,048 setting.
   The 3,584 result is isolated and has no end-to-end quality evidence.
