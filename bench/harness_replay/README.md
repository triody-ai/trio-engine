# Taco Live Harness replay

Keep [live_agent](../live_agent) as the fixed workload for comparing kernels
and versions. This companion replays the full provider request from each
Taco decision, including its recorded history. Generated text is scored and
discarded. It never enters a later request or reaches a device.

## Run from the Trio repository root

With Python 3.12 and the base project dependencies, anyone can test the reader.
This runs the CLI on a miniature generated recording with JPEG, WAV, all four
logical roles and a window switch. No Taco checkout, Rust build, GPU or API key
is needed.

```sh
export PYTHONPATH="$PWD/python"
python -m pytest -q bench/harness_replay/test_replay.py
```

To capture the full workload, use a trusted Taco checkout with the matching
dependencies installed in `harness/node_modules` and Node 22.21.1. Set
`TACO_DIR` and choose the commit to compare. Use a fresh path outside Git.
The script exports that commit into a temporary directory and never reads
recordings. It runs the Live Loop, SimDesktop and hosted MiMo adapter with
a scripted provider and virtual clock. Only the IDs are normalized for
repeatability. **Keep the trace private.** It includes the entire system
prompt and serialized messages even though the screens and audio are generated.

```sh
export TACO_TRACE="$(mktemp -d)/cuts.json.gz"
bash bench/harness_replay/capture.sh "$TACO_DIR" "$TACO_TRACE" origin/main
python bench/harness_replay/replay.py "$TACO_TRACE"
python -m pytest -q bench/harness_replay/test_replay.py bench/live_agent/test_live_agent.py
```

The reference capture has 21 journal events and 12 requests. Five 250 ms
slices produce 250, 500, 750, 1000 and 1000 ms WAV windows and one retained
image by the fifth request. Two observations arrive during a pending decision.
The next cut consumes both. A single request, move and click batch produces
a developer record, computer receipt and user feedback. Inspect adds a
1334×864 image. Two forced window switches retain the active task. A lost
move acknowledgement then yields a computer-only decision. Capture assertions
flag changes to this scenario so a workload shift cannot masquerade as an
engine speedup.

## Measure inference

Install the [native MiMo service](../../docs/cookbook/mimo-flash.md) dependencies.
The replay uses the same encoder, native executor and a default budget of 512 positions per step.
One opaque session identity is valid for one replay. Each cut submits its
entire recorded prompt. A mismatch with the previous prompt and generated
IDs rebuilds the stream. This measures potential retained-session reuse.
Anonymous chat requests start a new stream for every call.

```sh
python bench/harness_replay/replay.py "$TACO_TRACE" --native "$CHECKPOINT" --context 32768
```

Run one session per process. Keep the trace SHA-256, checkout, checkpoint,
tokenizer, GPU and cache settings with each report. The first decision
includes cold worker costs. Each decision has its own absolute deadline,
so a slow generation increases dispatch lateness without shifting later
deadlines. Window changes replace the logical prompt on the same worker.
The arrival schedule and cut membership are fixed by capture, with no
adaptive rescheduling during inference.

- Offline mode checks event order, decodes the media and renders each request
  with Trio's MiMo template. The role byte counts include template and media
  placeholder text. They exclude raw payloads. Image dimensions and WAV
  durations cover the **full** request. Fresh audio counts only new PCM.
  Scripted rates come from the virtual clock.
- Native mode compares consecutive expanded prompt IDs. Eligible positions
  are common whole pages, leaving one position for logits. Misses and extra
  hits are relative to that prompt-only comparison. Generated KV may produce
  extra hits. Actual cached positions come from the worker. Token offsets
  crossing roles count as unattributed. Encoded media inherit the source
  role. Service time covers generation, excluding fixture decoding and
  attribution. Latency summaries use nearest-rank percentiles.
- Exact match compares trimmed generated text to the scripted response and
  requires a normal stop. It cannot establish task success. Truncation exits
  nonzero after reporting. Invalid inputs, worker errors or inconsistent
  token counts abort without a score.

The scripted timings, tone and desktop are controlled test inputs. Calibration
on held-out real sessions and multi-client loads remain open in
[#79](https://github.com/triody-ai/trio-engine/issues/79).

### Compare single-frame prefill

Use the same capture and checkpoint in separate fresh processes. The baseline
above defaults to 512. Set the scheduler budget to 1024 to process a 747-position
preview, or 748 positions with a pending sample, in one language-model step.
The budget limits work per step. The model receives only the actual positions.

```sh
TRIO_MIMO_ONLINE_PREFILL=0 python bench/harness_replay/replay.py "$TACO_TRACE" \
    --native "$CHECKPOINT" --context 32768 --max-num-batched-tokens 1024
TRIO_MIMO_ONLINE_PREFILL=1 python bench/harness_replay/replay.py "$TACO_TRACE" \
    --native "$CHECKPOINT" --context 32768 --max-num-batched-tokens 1024
```

With packed experts on a supported B300, a single 514–1024 position preview
can share expert reads while retaining the projection reductions of two
512-capped steps. A one-position tail has a separate decode path, so this
equivalence check excludes it. The dense path bounds only the global score
slabs, gathering the KV once.

The second invocation opts into experimental online attention with different
BF16 rounding. Verify actions, silence and output quality before using it.
`online_prefill_requested` reports intent only. The sliding kernel requires
a full prefix window, and the global kernel requires at least 16384 visible
KV positions. A shorter capture can exercise only part of this path. An
increased context cap alone leaves the recorded prompt lengths unchanged.

The experimental `TRIO_MIMO_ONLINE_PREFILL=fold4` option also enables
online attention. On the checked B300 stack with cuDNN 9.24.0 it folds
four adjacent query heads into the time dimension for complete 65536-row
history blocks, only where every query can see the entire block. It
requires 513–1024 new positions and more than 65536 preceding positions.
The final partial block and the new causal positions use separate plans.
This changes rounding again. Shorter histories use the original online
path when eligible. `fold4_requested` records the requested setting even
if the trace never reaches that length.

For the same server configuration with folded history, run the replay
from the repository root after rebuilding the native extension with
`maturin develop --release` in the active environment.

```sh
TRIO_MIMO_ONLINE_PREFILL=fold4 python bench/harness_replay/replay.py "$TACO_TRACE" \
    --native "$CHECKPOINT" --context 524288 --max-num-batched-tokens 1024
```

Set `TRIO_MIMO_ONLINE_PREFILL=fold4-b3` to batch groups of three full
history blocks in one cuDNN call. This experimental mode uses the same
block boundaries and merge order as `fold4`. It activates only for
513–768 queries with at least 196609 earlier positions. Remaining full
blocks run individually. This groups blocks from one sequence and
does not enable concurrent sessions. The extra 768-row plan is warmed
both during bind and on the Live executor thread, adding startup time
and a temporary buffer of about 480 MiB for the warmup KV. A first
call on another thread may still compile. `fold4_b3_requested` records
the selection independently of whether a frame was eligible. Only
synthetic inputs have been compared with this mode on B300.

For a repeatable five-tier **synthetic** comparison, use the same installation
and a directory containing the model's `config.json`. This uses one B300 with
the native 48-layer model, generated packed weights and synthetic KV in the
existing page allocator. Keep the repository's absolute path in `PYTHONPATH`.

```sh
repo=$PWD
(cd "$CHECKPOINT" && PYTHONPATH="$repo/python" PYTORCH_ALLOC_CONF=expandable_segments:True \
    python "$repo/scripts/mimo_preview_bench.py" --seed 831 --frames 0 1 --repeats 5)
```

Append `--fold4` or `--fold4-b3` to select a history mode for D. The
instrumented pass verifies nine `folded` calls on eligible frames and
the count of dense cuDNN history calls. At 512K the latter drops from
63 to 27 for a 748-row preview with seven complete history blocks.
The `online` span already includes both measurements. The benchmark
includes plan warmup in `bind_s`.

The outer arrays in `hot` are A (512 plus tail), B (one paired step) and D
(experimental online). The benchmark restores all modified global slots and
local KV rings before each run. It checks B's full logits and KV against A,
and reports D's drift and top token separately. Timings cover only the
language-model step through the first sample. The independent `profile` records
include nested CUDA spans, so adding child and parent spans double counts work.

## Compare natural first-sample silence

Run the original replay first. Repeat with the same trace, checkpoint and
settings in a fresh process.

```sh
python bench/harness_replay/replay.py "$TACO_TRACE" --native "$CHECKPOINT" --context 32768 --live-eos
```

This variant replaces the hosted silence instructions and renders each
recorded assistant `[]` as an empty assistant turn. It preserves the end
marker, action history, user content and source file. The trace hash still
identifies the original capture. Unrecognized silence rules raise an error.
Without `--native`, the flag checks only the alternative rendering.

Inspect `first_generated_id` on every cut. A scripted quiet cut earns a
match only for a confirmed first `<|im_end|>` (151645), one generated token,
a normal stop and no text. `silent_matches` counts these matches.
`silent_on_action` counts first-sample quiet stops on required actions.
Check every action against its original DSL and compare the next cut's KV
reuse and latency. The model still chooses each token by greedy sampling.

## Check pixel grounding independently of replay timing

For [#95](https://github.com/triody-ai/trio-engine/issues/95), capture Taco
`cf3953d792d179714f877518959f4a6582b96561`. Use the system message from the
first cut and one 1024×662 image at a time. Start a fresh session for each
image. Ask for a move and click with temperature zero and a 32-token cap.
No generated command runs on a device.

Score the two-line answer only after a normal stop. The pointer must land
inside the blue 60×60 rectangle in the original JPEG. A syntactically valid
answer can miss every target. Report hits separately from valid outputs.
The five images share a background and target height, so passing this check
alone cannot establish accuracy on other desktops.

Run the fixture check first. Add the pinned MiMo-V2.6-Flash-RL checkpoint
on a GPU host to run all five independent generations on one loaded model.

```sh
export PYTHONPATH="$PWD/python"
export TACO_TRACE="$(mktemp -d)/cuts.json.gz"
bash bench/harness_replay/capture.sh "${TACO_DIR:?Set TACO_DIR}" "$TACO_TRACE" cf3953d792d179714f877518959f4a6582b96561
python -m pytest -q bench/harness_replay/test_grounding.py -k 'not native'
TRIO_MIMO="${CHECKPOINT:?Set CHECKPOINT}" python -m pytest -q bench/harness_replay/test_grounding.py
```

## Measure active decode separately

For [#82](https://github.com/triody-ai/trio-engine/issues/82), time each
complete move and click from request submission through stop. Report time
to the first token separately. Count only the remaining model steps when
dividing the time from first token to stop by the number of decode steps.
For an eleven-token answer including stop, the first sample comes from
prefill and ten steps remain.

Compare the same independently scored screens and context lengths on one
warm native worker. Record actual graph coverage, token counts, stop reason
and pixel hits for both sides. Keep profiler traces separate from timing
samples. Report initialization cost outside warm request latency.
