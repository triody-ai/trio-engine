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

## Even preview tails

A 747-position preview arrives as one Q512 chunk and a Q235 tail.
If the preceding output token still needs KV, it occupies one extra
input position and the tail becomes Q236. For these two sizes, align
the QK output when the number of visible keys is even, at least 32,000
and not divisible by eight. The existing normalization and PV code
places the zero gap after the leading partial tile to preserve reduction
order. The odd-key and already aligned cases retain their previous path.

[Layer samples](layers.jsonl) use strided BF16 inputs on one B300.
Before alternating five timed pairs per seed, compare every QK element,
probability and output bit for both stressed and random data. Both seeds
(831 and 1729) passed. In the four changed shapes the median layer time
fell from 37.79–38.02 to 20.19–20.27 ms. Extra peak live allocation rose
by 0.80 GB per isolated call. Q512 and the naturally aligned Q236 at
522648 keys were controls. The Q234 and Q237 rows are experiments only.

[Turn samples](turns.jsonl) start from the same native grouped routing,
compact KV at four positions per page, 47 expert graphs and synthetic
packed weights in both arms. A uses the previous QK gate. B calls the new
one. Shuffle the physical pages and restore each sliding ring before
each invocation. The same immutable prefix is read and the same suffix
is overwritten. Only the last prefill chunk samples. Feed ten fixed
action token IDs one by one, sampling after each. Compare all eleven
vocabulary vectors byte for byte, their greedy choices and all nine
global tail dispatches on every run, including warmup.

The table gives median wall milliseconds over ten timed calls per arm
and shape, five per seed with alternating order. Prefill ends when the
first sample returns. Turn includes those ten additional decode steps.
The CUDA intervals in the file include submission gaps and the wait for
the sampled token. There is no extra host barrier between the prefill
chunks. This is a numerical replay with resident history. It excludes
checkpoint loading, media, Rust scheduling, network and desktop execution.

| Tail Q | Visible K | Prefill A | Prefill B | Turn A | Turn B |
|---:|---:|---:|---:|---:|---:|
| 235 | 521132 | 1061.41 | 900.89 | 1399.76 | 1242.72 |
| 236 | 521890 | 918.14 | 758.38 | 1258.28 | 1097.12 |
| 236 | 522648 | 746.37 | 746.51 | 1084.92 | 1085.24 |
| 236 | 523406 | 922.61 | 762.56 | 1266.40 | 1103.07 |
| 236 | 524164 | 913.65 | 756.39 | 1255.04 | 1098.30 |

Equal weighting of all 50 timed pairs, including the already aligned
control, lowered mean prefill by 14.0% (912.51 to 785.03 ms) and mean
turn time by 10.2% (1253.88 to 1126.34 ms). This is a controlled
five-turn mix near capacity, not a traffic forecast.

Both arms peaked at 222.97 GB of live PyTorch allocations. The larger
Q512 workspace already sets the peak. The CUDA caching allocator logged
four failed 34.24–34.34 GB allocation attempts during this sweep. The
process continued and the turn benchmark exited successfully. We did
not record peak reserved memory. These data cannot guarantee capacity
with a different allocator, service arena or concurrent workloads.

The two chunks average 225,052,270,848 BF16 scores over nine global
layers. If the QK write, three normalization reads, normalization write
and PV read all stream from HBM, 12 bytes per score at the [HGX B300
specification of 7.7 TB/s](https://resources.nvidia.com/en-us-gpu-resources/blackwell-ultra-datasheet?xs=443995)
cost about 351 ms. This models the present layout. It excludes
other tensors, compute and cache effects. Eliminating the score matrix
would change the calculation.

To reproduce, point MODEL_DIR at the directory containing the
[release config](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92/config.json).
No checkpoint files are loaded.

```sh
PYTHONPATH=python python scripts/mimo_global_tail_bench.py --preview
PYTHONPATH=python python scripts/mimo_global_tail_bench.py --preview --turn "$MODEL_DIR"
PYTHONPATH=python python -m pytest -q tests/kernels/test_mimo_{prefill,global_prefill}.py
```

The B300 test run passed 142 checks. One experimental ordered-recompute
test failed for Q512 K32008. [Issue #101](https://github.com/triody-ai/trio-engine/issues/101)
records the same failure on 2eb8938. Its finite output mismatches and
reference hashes matched across revisions on both ordinary and stressed
inputs with three seeds. The experimental path stays disabled.
