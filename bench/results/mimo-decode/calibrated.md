# Single-stream packed expert projections on B300

The [earlier window comparison](active.md) was recorded at `88b96a8`.
Use that revision to rerun it. This follow-up kept both controls on the
same resident native worker as the fused candidate.

| Median of five matched screens, ms | A original | W window graphs | F fused |
| --- | ---: | ---: | ---: |
| Fresh owner, decode per step | 20.616 | 16.863 | 11.956 |
| Fresh owner, complete worker turn | 999.33 | 961.33 | 912.23 |
| Cached header, first token | 182.72 | 183.54 | 181.03 |
| Cached header, decode per step | 20.552 | 17.104 | 12.060 |
| Cached header, complete click text | 368.44 | 337.79 | 290.81 |
| Cached header, complete worker turn | 388.39 | 354.75 | 302.58 |

[Measurements in run order](calibrated.csv) on one B300, PyTorch
2.14.0+cu130, Triton 3.8.0 and MiMo-V2.6-Flash-RL 9ab15d2. All paths
used compact KV, four tokens per page, a 180 GiB arena, 32,768 context,
512-position prefill chunks and eager media encoding. Every fresh owner
submitted a 4,618-position request from the [grounding fixture](../../harness_replay/README.md#check-pixel-grounding-independently-of-replay).
In the cached run, each owner first prefetched exactly 3,871 text tokens
outside timing. All 30 requests newly encoded the same 672 image positions
per screen. The first token came from prefill. Each response took another
ten steps including stop. The streaming click timer ended on receiving the
complete click line. The worker timer includes stop and stream cleanup.

A used the unfused projections with 47 expert captures. W replayed eight
runs of adjacent local layers and kept eight individual expert captures.
F used W plus a two-part gate/up reduction and a single-part down
reduction, with the same BF16 intermediate rounding. All ten matched
triplets generated identical token IDs and hit the target. On two separate
replays, before each comparison we restored all local rings and the write
slot of each global layer. All vocabulary logits, 39 local rings and nine
global writes matched byte for byte on 20 steps per candidate. The first
screen of each phase ran A first. Its cached first token took 303.74 ms,
so the single-session data include order and warm-up effects.

This run measured the initial fused projection implementation. Later
tuning and startup calibration require a separate check. Profiling ran
after these requests and yielded CPU events only. No kernel occupancy
claim follows from this run. Startup, networking and desktop effects are
excluded. The screens are synthetic and no command reached a desktop.
