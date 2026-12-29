# Unaligned prefill tails on B300

The [experiment](../../../scripts/mimo_global_tail_bench.py) reuses the
aligned QK product, in-place normalization and PV from #90 on other query
counts. At #93, production selected alignment and the odd-width Triton PV
only at Q = 160 or 512. The [new live preview path](../mimo-prefill-stalls/README.md)
also aligns even widths for Q = 235 and 236. In the experiment the last 64-row PV tile can be
partial. Launching a whole number of tiles by rounding down would omit
16, 32 or 48 rows per KV head. Round up and mask both the probability
load and the output store. Full tiles retain the unmasked specialization.

## What ran

[Run 54](tails.jsonl) compared an isolated prototype to #90 at
`a6f6438` on one B300 SXM6 AC, PyTorch 2.14.0+cu130, synthetic BF16
inputs and seed 831. The control already uses NVRTC normalization with
the original row width and PyTorch PV. The trial pads QK and uses a
matching gap in V at even widths or the masked Triton product at odd
widths. We did not isolate the contribution of each change.

The table shows median milliseconds and range for five alternating
CUDA-event pairs after warm-up. All six completed shapes
matched every QK value, normalized weight and output bit with ordinary
and stress inputs. Every timed output matched the reference.

| Q | K | Control ms | Trial ms | Time saved | Extra allocation GB, control → trial |
|---:|---:|---:|---:|---:|---:|
| 295 | 519,157 | 77.03 (77.01–77.08) | 34.09 (34.08–34.17) | 55.7% | 19.614 → 21.228 |
| 510 | 518,974 | 75.85 (75.79–75.97) | 40.08 (40.03–40.36) | 47.2% | 33.896 → 34.689 |
| 303 | 519,460 | 51.93 (51.92–51.96) | 25.27 (25.15–25.29) | 51.3% | 20.157 → 20.953 |
| 161 | 471,849 | 50.43 (50.43–50.47) | 23.24 (23.20–23.25) | 53.9% | 9.730 → 11.189 |
| 162 | 524,278 | 28.89 (28.89–28.91) | 14.56 (14.54–14.57) | 49.6% | 10.877 → 11.681 |
| 292 | 518,862 | 50.95 (50.93–50.96) | 24.10 (24.05–24.17) | 52.7% | 19.403 → 20.197 |

Only six of nine shapes ran. The sixth finished after 10.608 s. A 10.5 s
launch cutoff left (306, 519766), (214, 520492) and (360, 522990) untested.
The recorded prototype used separate projection and masked PV functions.
The shared specialization in this branch still needs GPU verification.

Timing includes alignment, both products, normalization, V padding and
output layout. Peaks are maximum additional allocated bytes over the timed
call in decimal GB. This excludes inputs, expected output, allocator
reserves and the separate two-matrix correctness check. The trial needed
0.793–1.614 GB more. Neither the layer timing nor the peak includes page
gather, explicit mask construction or the rest of the model. No service
capacity, checkpoint quality or whole-turn gain follows from these data.

## Where the shapes came from

* The #85 keep replay used the scheduler with synthetic pages. Its actual
  K values were 4,714–10,408, below the fast path. Seven cases translate
  K by 513,856 to explore a long resident prefix while preserving K modulo
  64. Each retains the original number of preceding 512-position chunks.
* Q = 161 and 162 come from explicit four-position page reuse simulations
  at totals of 471,859 and 524,288. For 672 inputs and ten outputs, round
  the reusable prefix down to four positions. One or two positions must
  be recomputed. K includes the current tail and excludes the next token.

These are synthetic probes. None came from a deployed service trace.

## Repeat the comparison

Use an existing SM103 device, PyTorch 2.14.0+cu130, matching Triton and
CUDA bindings. Keep assertions enabled and unset TRIO_REFERENCE_KERNELS.

```sh
PYTHONPATH=python python scripts/mimo_global_tail_bench.py
```

The script repeats all nine single-layer shapes with seeds 831 and 1729.
Each seed runs contiguous Q first, then a view into QKV with a row stride of
13,568. K and V share a 1,280-column allocation. The JSON arrays list
control then trial. The first sweep matches the original input layout.
A failure stops the comparison. For each shape, zero and amplified queries
and cancelling V rows precede fresh normal queries and values.

The optional turn check needs #88 compact KV. From this checkout with
`3d3381d` available, the following assembles #88 and #90 outside the worktree.
The single patch context adjustment retains #88's bounded fallback. Set
MODEL_DIR to the directory containing the [MiMo config used by #88](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92/config.json).
No checkpoint weights are read.

```sh
set -eo pipefail
tmp=$(mktemp -d)
git archive 3d3381d python scripts/mimo_kv_bench.py | tar -x -C "$tmp"
cp python/trio_engine/kernels/mimo_global.py python/trio_engine/kernels/mimo_odd_pv.py "$tmp/python/trio_engine/kernels/"
git diff -U1 41ea997 a6f6438 -- python/trio_engine/models/mimo_native.py |
  sed '/^ def _attend/s/sink):/sink, *, bounded=False):/' |
  (cd "$tmp" && git apply --no-index -)
PYTHONPATH="$tmp/python:$tmp/scripts" python scripts/mimo_global_tail_bench.py --turn "$MODEL_DIR"
```

The native 48-layer stepper runs every preceding chunk, samples the first
output at the tail and appends nine teacher-forced tokens. Each invocation
restores the sliding rings and overwrites the same global suffix. It checks
nine tail calls, ten full logits vectors and all greedy choices. Wall time
includes Python submission, sampling and GPU completion. Peak allocation
is absolute for turns. This procedure omits #86 and #89, model loading,
media, the scheduler and network. Keep it separate from the historical
512 + 160 + ten appends comparison.

## Other experiments

[Separate normalization measurements](tail-rejections.jsonl) rule out
two approaches for now. Run 53 cached a whole score row across eight
cooperating blocks. Each used 131,456 bytes of shared memory, limiting
residency to one block per SM. The four median times were 7.83–8.14×
the control. Run 54 compared 128-byte and 256-byte L2 load hints and
a policy retaining the first 64 KiB. Their medians were 8–12% slower.
These checks matched output bits. Neither test measured HBM traffic.

## Continuous growth

The [continuous fixture](growth.md) has no tail-length overlap with the six
measured cases above. Its single-layer and eight-turn checks remain unmeasured.
