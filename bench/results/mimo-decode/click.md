# Native MiMo active click decode

On one B300, the median interval after the first token fell from 20.83 ms
to **11.84 ms**. The median time to a complete click command fell from
365.57 ms to **285.28 ms**. These are ten incremental requests per arm
using five synthetic screens twice. All 40 responses hit the square.
[Reproduce the short comparison](reproduce.md).

| Worker metric, ms | A | W | F | G |
| --- | ---: | ---: | ---: | ---: |
| First token | 178.44 | 177.39 | 177.51 | 178.02 |
| Per step through stop | 20.83 | 17.13 | 12.22 | 11.84 |
| Complete click text | 365.57 | 332.11 | 287.64 | 285.28 |
| Completion through stream close | 386.48 | 349.06 | 299.47 | 296.98 |

[Worker observations in run order](service.csv). A used the original 47
expert graphs at `4bb4503`. W grouped adjacent sliding layers into
[eight captured runs](active.md). F additionally fused the selected
experts' packed projections with the [calibrated reductions](calibrated.md).
G changed byte exchange to two butterfly shuffles and two permutations.
On this short prompt its global attention path was unchanged. The paired
gain over F was positive on all ten requests with a median of 0.331 ms
per step. Median absolute deviations were 0.103 and 0.113 ms for F and G.

The system was MiMo-V2.6-Flash-RL 9ab15d2 on SM103, PyTorch 2.14.0+cu130,
Triton 3.8.0 and the default BLAS backend. One native worker used one
65,536-position stream with compact KV, four positions per page, 512-token
prefill chunks and a 180 GiB arena. Each new owner prefetched the same 3,871
text tokens outside timing, then submitted 747 new positions including 672
fresh image positions. Each response took 11 tokens including stop. The
first came from prefill. The step metric divides the remaining time through
stop by ten. Text completion ends at the first complete click. No commands
reached a desktop. Startup and networking are excluded. The model and
media encoder stayed loaded. Loading the projection kernels took 183 ms and
the one-time check took 1,309 ms including first use of the original code.

## A longer history

For a separate spot check, neutral text extended the cached header to
62,391 positions. A single new screen again added 747. The [paired model
steps](steps.csv) replayed every position twice per arm in opposite orders.
Before each call the harness restored the input KV outside timing. Each
call to the native step included constructing the batch, computing logits
and sampling, with device synchronization. These measurements exclude
worker scheduling. They use the same ten real generated tokens as inputs
for each arm. X used the same expert kernels as G with the old global
attention dispatch.

| Mean step time in ms | A | W | F | X | G |
| --- | ---: | ---: | ---: | ---: | ---: |
| K = 63,139 through 63,148 | 31.37 | 30.58 | 25.68 | 25.32 | 12.79 |

G used ordered paged projection on 81 of 90 global calls, retaining nine
gather calls at 63,144. In separate full worker requests, one per arm, A
took 564.97 ms to complete the click and 587.60 ms through stop. G took
388.53 and 401.65 ms respectively. Each arm gave the same answer and hit
the target. This single padded history does not establish long-task quality
or performance at 512K.

## Correctness and limits

- All matched worker requests agreed on every token ID. In separate
  checks of the two histories, all four alternatives matched A byte for
  byte on all vocabulary logits, 39 local rings and nine global KV
  writes on each of 20 steps.
- The 3,584 enabled lengths from 61,440 through 65,535 passed bitwise
  checks of QK, staged V and normalized PV plus signed and cancellation
  tests on shuffled pages. Forcing the other 512 lengths through the
  candidate gave differences at 256. Multiples of eight still use the
  original path. Post-run safeguards exclude non-default BLAS from the
  expanded range and clear stale window graphs on rebind. The same kernels
  run for the measured default configuration.
- A short trace after timing recorded 47 graph launches and 282 unpack
  kernels per A step. G used 16 launches, no unpack kernels and 94 wide
  plus 47 narrow fused projections. GPU activity covered about 16.18 ms
  and 10.52 ms per step respectively. The profiler warned about callback
  thread initialization. Both CUDA events and host annotations were
  present for all eight traced steps. No traced intervals enter the tables.
- At 7.7 TB/s, one cold read of the selected weights and necessary KV
  traffic at K = 4,619 would take about 2.07 ms (15.97 GB). This bandwidth
  calculation ignores cache hits, extra traffic, compute and serialization.
  It is a conditional estimate, not measured HBM throughput.
