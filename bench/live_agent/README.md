# Live desktop agents

Compile once and replay the **same trace and media directory** for every run. No recording, credentials, model or GPU is needed to compile. Work from `bench/live_agent` in this checkout with Python 3.12, Pillow and NumPy. The socket driver needs websockets >=14. For the controlled worker use the project's MiMo environment. The runner never dispatches desktop commands.

```sh
python workload.py /tmp/desktop --seed 42 --load 2 --warm 45 --window 100 --seconds 30
python audit.py /tmp/desktop
python run.py /tmp/desktop /tmp/natural.json --url ws://127.0.0.1:8000/v1/duplex
python run.py /tmp/desktop /tmp/fixed.json --local /path/to/MiMo-V2.6-Flash-RL
```

Use a fresh report filename. To reproduce the smoke test locally run
`python -m pytest -q test_live_agent.py` (pytest, starlette, websockets >=14).
For fixed workloads supply the full checkpoint and audio tokenizer. For a running [Trio MiMo server](../../docs/cookbook/mimo-flash.md), the socket driver reads an optional TRIO_API_KEY and connects directly. Use wss outside loopback. The two drivers measure different paths. Compare commits **within** one driver.

## Experiments

- Single-client floor: `python workload.py /tmp/floor --solo --seconds 90`.
- Cache sensitivity: repeat an experiment with `--repeat 0`, `--repeat .5` and `--repeat 1`. This controls exact JPEG reuse within a call. Every observation still carries the full image, its own time and a distinct WAV. No frame is skipped. Screens differ across clients.
- Rate stress: `--hz 5 --action .1` replaces the fitted cadence and action proxy with a 200 ms tick and Bernoulli decisions. The 3 Hz option rounds to 333 ms. Changing Hz re-times the activity blocks.
- Capacity: sweep `--load 1, 2, 4, ...` in separate directories and repeat with several seeds. Use long measurement windows. Specify load in mean occupied sessions, not connections per second. Trio's [Goodcall generator](../../python/trio_engine/bench/arrivals.py) draws exponential interarrival times at load / mean lifetime. Session lifetime is bounded lognormal (median --seconds, log sigma .45, bounds 0.5–2 times median). These are assumptions. Sessions arriving during warmup and drain compete but never contribute to measured success. A measured failure stays in the denominator. End-of-run drain calls can be shortened.
- Report trace SHA-256, model revision, driver, engine commit, GPU, cache state, rotation, SLO and software versions. To compare cold starts restart the server between runs. Defaults share a common synthetic system prefix. Pin the media encoder environment for byte identity across compilations (tested CPython 3.12.9, NumPy 2.5.4, Pillow 13.0.0). The saved file digests avoid relying on codec reproducibility. Allow roughly 110 KiB per unique image. Put generated traces outside git.

## What is fitted

`profile.json` contains only numbers. It is sufficient to generate all media. The optional `python fit.py CAPTURE_DIR TRIALS_DIR` reads a local S50 capture and the corresponding experiment JSONL files and prints a replacement profile. No media or message text is exported.

* A 485 s desktop replay reconstructed 1,895 observations before provider adaptation. Block-bootstrap 32 consecutive observations at a time, retaining co-occurring visual change, audio energy and command bursts. The 256 ms tick comes from the capture timer driven by the recording's AAC clock. Actual RTP jitter and GPU scheduling are unknown.
* The visual change statistic counts pixels whose grayscale values differ by more than 12. 80.36% of adjacent pairs changed less than 1%, yet zero adjacent JPEGs were byte-identical. A persistent 1024×662 synthetic canvas receives local edits or large repaints. The dirty area is approximate after JPEG encoding. A near-duplicate is **not** an exact cache hit. The generated independent 16 kHz mono PCM16 WAVs follow the measured RMS envelope. Noise, rectangles and text padding exercise compute shapes, not speech understanding, tool quality, network codecs or natural scene semantics.
* 99 command records in S50 are aligned approximately by creation time. A command is a proxy for a nonempty turn, not a measured decode. Do not infer the model's real silence rate. The other nine movies informed the reference study but have no matching full image-difference track in this fit.
* 72 adjacent Flash prompt growth samples after silent turns give roughly 737 positions per observation, 2,469 positions of initial overhead. A frame occupies 672 positions per the current MiMo input estimator. Text padding is approximate. Use reported prompt counts and cache counters for actual lengths. The 16 nonempty outputs across six replay runs use completion minus reasoning tokens (1–211). Repeated annotation trials overrepresent drawings. A sampled action requests that many tokens plus one stop position. A wait requests a single decision token. Lengths measure work, not DSL semantics.
* Seed 42 with the first command above produced 17 calls, 9 measured, 2,069 observations, 80.21% near-static pairs, 79.60% low-energy fragments (below −45 dBFS), 4.98% action hints and a 112,701-byte median JPEG. Reference proportions were 80.36%, 82.90%, 5.22% and 104,953 bytes. Audit reports [P50, P95, P99] across all generated assets.

## Measurement contract

Trace event deadlines are relative to the scheduled connection time. Independent session tasks open on absolute deadlines. A late decode cannot move future deadlines. Observations that accumulate while busy are replayed serially with their original deadlines so all engines are charged for the same number of decisions. This is a fixed-work benchmark, not the adaptive Harness's backlog coalescing policy. No extra command feedback, inspect, simulated application or task memory is injected.

The current MiMo adapter admits at most 24 audio items per retained window. The driver starts a fresh context every 24 observations (or fewer with --rotate), charges reopening delay and reports the number of opens. **This cannot validate long KV residency or seamless handoff.** The logical trace spans those resets. No production context settings are changed.

Socket runs use retained start/append through paused and natural sampling. `--max-tokens` is the whole connection budget. An early termination is a failure. Fixed runs use the in-process MiMo worker with greedy sampling, EOS ignored and the sampled token cap checked on every step. Each window has an independent prompt. One-token waits discard visible text. Longer outputs feed model history. This isolates generation length, bypasses socket admission, and does not control the content produced by the model. Only fixed mode enforces the length hints.

`lag_ms` covers scheduled arrival through full completion. `dispatch_lag_ms` includes backlog and client preparation. `service_ms` starts after preparing the payload. `prompt_growth_tokens` includes preceding generated history. Worker timings are omitted when unavailable. Latency percentiles cover completed requests only. Inspect failures, unserved observations and deadline hits alongside them. A good session completes all observations with at least 95% within --slo (300 ms by default). A run exits nonzero on incomplete or failed sessions, including background failures. Deadline misses remain in the report.

An independent clock probe wakes at every scheduled observation, even when a
connection is busy. Like Goodcall, flag a run when probe lateness exceeds
5 ms at P99 or 20 ms at P99.9. This checks event-loop health, distinct from
actual send lag (which includes backpressure). The runner saves these samples
in wake_ms, reports arrival_clock and exits 2 on clock failure if no other
error occurred. Exclude flagged runs from comparisons. For small samples
the tail may consist of a single wake.
