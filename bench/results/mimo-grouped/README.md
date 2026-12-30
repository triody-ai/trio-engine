# Native MiMo grouped prefill on B300

On the 512-row populations from a 512K replay, the three `_project` calls
took 743.21 µs per sparse layer, down from 885.25 µs at 459b10a. Full
`direct()` time, including sorting, route alignment, scale packing, SiLU
and the final mix, went from 958.54 to 826.54 µs. That saves 6.20 ms over
47 calls. The benchmark starts after top-8 selection and omits the rest of
the model, KV, scheduling and transport. It cannot establish a TTFT change.

## Workload and timing

The route files contain one [layer, Q, 256 expert counts] triple per line.
The source was the j=2 hotA 512+236 replay from the 2026-12-29 chunk
experiment, events.jsonl SHA-256
`7583350eddfb3101f767a7a803e88ec8d20a9d3d7f97789442aa4043f3c48ff3`.
Each context label identifies the source of the counts. Context length
never enters this kernel. We reconstruct distinct top-8 assignments with
the same counts. Weights, assignments, activations and mix are synthetic.
Each seed reuses one 3.42 GB packed bank across layers, larger than L2.

One NVIDIA B300 SXM6 AC, torch 2.14.0+cu130, Triton 3.8.0. After warmup,
each seed (831, 1729) alternated the order of baseline and candidate for
17 pairs. CUDA events enclose all calls for one Q, divided by layer count.
The first two timing columns give pooled medians with min and max for 34
samples per side. In separate Kineto runs we summed the mean durations
of the three projection kernels per layer within each run, then took the
median of six runs per side. All timings are µs per layer.

| Source | Q | Baseline direct | Candidate direct | Reduction | Baseline project | Candidate project |
|---|---:|---:|---:|---:|---:|---:|
| 32K | 512 | 960.00 [958.06,965.31] | 837.27 [835.82,843.87] | 12.78% | 885.98 | 753.37 |
| 64K | 512 | 964.36 [962.66,969.29] | 835.36 [834.40,844.34] | 13.38% | 890.41 | 752.01 |
| 128K | 512 | 963.71 [961.32,970.22] | 832.78 [831.88,835.49] | 13.59% | 889.40 | 749.77 |
| 256K | 512 | 960.14 [958.45,968.57] | 825.48 [824.29,829.48] | 14.03% | 885.78 | 742.39 |
| 512K | 512 | 958.54 [955.72,960.09] | 826.54 [824.45,827.59] | 13.77% | 885.25 | 743.21 |
| 512K | 236 | 562.72 [560.97,565.25] | 489.54 [487.51,492.13] | 13.01% | 499.67 | 432.00 |

[Paired samples](paired.jsonl) include individual kernel means in gate/up
one-part, gate/up two-part, down order. For 512K Q512 their medians were
303.11, 317.26 and 264.90 µs before, then 220.03, 288.07 and 235.11 µs.
Two-part gate/up is now the largest kernel.

## Cost and limits

A tile spans up to 64 routes, except that split-K gate/up uses two CTAs
of at most 32 rows to bound accumulator pressure. The 512K Q512 case goes
from 39,522 to 33,986 logical matrix visits over 47 layers. The gate/up
scale pack places four-byte E8M0 groups next to neighboring columns. It
skips unused experts and needs 128 MiB of temporary storage, released
before SiLU. Peak allocated tensor memory rose 76.03 MiB at Q512 and
103.28 MiB at Q236. There is no persistent copy across layers. The
alternative of keeping gate/up copies across 47 layers costs 5.875 GiB.
Without the scale pack, the 64-row and split-metadata changes alone
reduced Q512 direct time by 8.79% in a separate paired ablation.

The optimistic cold weight floor for the 512K Q512 populations is
9,873 active expert-layer pairs × 13,369,344 bytes / 7.7 TB/s = 17.14 ms.
Useful dense BF16 dot work at 2.25 PFLOP/s would take 4.31 ms. The measured
34.93 ms of projection kernels equals 49.1% of peak by unique-weight bytes.
That ratio ignores repeated weight visits, scale rearrangement, activation
traffic and dequantization. It is neither a DRAM counter nor a speedup
forecast. The physical limit remains open.

The uniform Q512 control saved 9.46% in direct time. With all routes pinned
to the last eight experts the projection kernels regressed at Q2 (83.62 to
103.68 µs) and Q32 (88.99 to 107.41 µs). The extra split-grid CTAs check
padding even when no second half exists. The entire direct calls fell
16.07% and 15.81%, respectively, including host launch gaps. Peak extra
storage reached 127.83 MiB for Q2. Q1024 uniform direct time fell 18.01%.
Q1024 was an operator probe only. That revision dispatched 2 to
512 rows.

## Reproduction

Use the versions above and the repository Python dependencies.

```sh
git show 459b10a:python/trio_engine/kernels/mimo_grouped.py >/tmp/mimo_baseline.py
kernel=python/trio_engine/kernels/mimo_grouped.py
for routes in bench/results/mimo-grouped/{main,tier*}.json; do
  python scripts/mimo_grouped_bench.py /tmp/mimo_baseline.py "$kernel" --routes "$routes"
done
python scripts/mimo_grouped_bench.py /tmp/mimo_baseline.py "$kernel"
PYTHONPATH=python python -m pytest -q tests/kernels/test_mimo_prefill.py
```

For skew controls, repeat the same triple eight times per Q for Q in
2, 32, 65, 160, 512, 1024, using 248 zeros followed by eight counts of Q.
The 22,644 timed output matrices in the samples all matched the baseline
byte for byte. All six native tests passed, including comparisons against
independent reference paths for counts 1 to 512, packed weight offsets
above 2 GiB and odd byte strides for the gate/up scale bank.

## Unpaired fold4 previews after #112

An independent A/B on B300 compares the wide implementation shipped in
63f5ceb with the existing packed gate/up path. Only the dispatch guard
changes. These are **milliseconds for 47 layers or one executor request**.
Each cell gives the wide and packed medians, respectively.

| New positions | Grouped direct | Engine prefill | Native TTFT | TTFT reduction |
|---|---:|---:|---:|---:|
| 747 | 48.080 → 44.179 | 105.624 → 100.588 | 127.178 → 123.631 | 2.79% |
| 748 | 47.986 → 44.121 | 107.052 → 102.461 | 131.112 → 127.503 | 2.75% |

[Raw samples](preview.json) record alternating A/B then B/A order.
Each shape has seven CUDA event pairs for direct calls on the captured
activations, routes, mix and checkpoint weights, then five request pairs
(`pairs` contains variant, first token ms, engine prefill ms). All 14 direct
and 10 TTFT pairs improved. TTFT savings ranged from 2.82 to 4.75 ms.
All 47 layer outputs and all 152,576 first-step logits matched byte for byte.
The sampler input was checked, with one generated token per request.

The separate CUDA profiles sum the three projections in the order above.
At Q747 the sum fell from 44.033 to 39.748 ms with another 1.516 ms
to pack scales. At Q748 it fell from 43.946 to 39.694 ms with 1.514 ms
to pack. Each profile ran once per variant. The unprofiled direct timings
include packing and all other work such as route alignment.

Use native MiMo-V2.6-Flash-RL 9ab15d2 with compact KV, four tokens per page,
batch budget 1024, media graphs off and `TRIO_MIMO_ONLINE_PREFILL=fold4`.
The probe used the capture with SHA-256
`5a4d6c28439e8b10d384c9225362eed2193ed96026ffe630ffeeb6f867afda32`.
Prefill the 3,871-token header before each request. Use the first blue-square
calibration image (zero-based cut 6, final message, part 5, 1024 × 662,
672 encoded positions) with its metadata and a click instruction. Q748
adds a newline before this Q747 packet. Release session state after each
request. This is one image and one short cached prefix on a warm executor.
It excludes network time, cold JIT, long-context effects and task quality.

The packed path uses 128 MiB temporary storage. Peak memory for this
preview was not isolated. Paired reductions, other wide sizes and other
online modes (including `fold4-b3`) keep their prior paths.
