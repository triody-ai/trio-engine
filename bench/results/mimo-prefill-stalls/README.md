# B300 prefill replay

This investigation uses the native executor from #93 at 2eb8938.
Two measurements need separate controls.

* Cut 16 of the profiled Taco replay reused 6,098 positions and processed
  one image in 512 and 213 position chunks. It generated two tokens.
  Across 288.3 ms, 99.2 ms had no recorded GPU activity. One 52.62 ms
  gap occurred during the tail. Compare first use with repeated calls
  before attributing that gap to a particular kernel.
* The unprofiled long-context calibration appended one 672-position image
  and 75 text positions per turn. After a silent fill the chunks had
  512 and 235 positions. On subsequent turns a pending output token
  changed the tail to 236. At capacity the five tail widths were
  521132, 521890, 522648, 523406 and 524164. Input order and key
  alignment varied together. Isolate the effect at identical widths.

These are different requests. The short trace does not exercise the
long-context global attention path. The long calibration measures model
latency on a padded history and does not establish task success.

## First-use routing

Grouping used to compile a histogram per power of two of the route
count. Both prefix and scatter also specialized on integer alignment.
One masked 4,096-entry histogram covers 2–512 positions at eight routes
each. A model with a grouped layer runs just the routing step at bind.
It needs no weights or KV. Full media warmup remains opt-in.

[Raw samples](routing.jsonl) compare the prior code (A) with this branch
(B) in separate processes with fresh Triton caches on B300 SXM6 AC,
PyTorch 2.14.0+cu130 and Triton 3.8.0. In B the one-time preparation took
683.58 ms and allocated an extra 84,992 bytes. A compiled on first use.
Differences in the first compilation times of separate processes do not
establish a startup speedup.

| First encounter in this order | A wall ms | B wall ms |
|---|---:|---:|
| 512 | 773.59 | 0.196 |
| 293 | 99.05 | 0.100 |
| 213 | 46.27 | 0.086 |
| 48 | 43.00 | 0.238 |
| 74 | 41.21 | 0.278 |

Q213 added one prefix specialization after A had populated both scatter
variants. Both processes checked 511 query counts against a CPU grouping
oracle. Prefix and scatter specializations fell from 17 and 2 to 1 and 1.

For 47 repeated Q213 routes, median elapsed time over 11 warm eager
runs was 1.246 ms vs 1.241 ms. Capturing just those routes in a CUDA
graph gave 0.271 ms vs 0.279 ms. The graph replay also checked a changed
input. It omits projections, KV and model control flow between layers.
Production still uses eager routing. This experiment does not measure
the full request or address the separate media gap.

```sh
old=$(mktemp -d)
git show 2eb8938:python/trio_engine/kernels/mimo_grouped.py > "$old/mimo_grouped.py"
PYTHONPATH=python python scripts/mimo_route_warmup_bench.py \
  --baseline "$old/mimo_grouped.py" --graph --gap-ms 1 --repeats 11
```
