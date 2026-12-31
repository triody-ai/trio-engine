# Full Chat and Live on the same desktop

From the repository root, with the development dependencies installed and
`TRIO_API_KEY` set in both terminals, run a local protocol check.

```sh
# Terminal 1
PYTHONPATH=python python -m bench.live_session.fixture --port 8127
# Terminal 2
PYTHONPATH=python python -m bench.live_session.grid --scripted --turns 3 --trials 10 --miss
python -m pytest tests/bench/test_live_session.py
```

The loopback fixture uses Trio's application and a **scripted** worker.
It locates blue pixels in the received image. It also replies to 你好 and
nonzero WAV samples. This checks transport, framing and feedback only.
Its character counts, first EOS and action rates are synthetic.

The Python grid uses normalized coordinates. For Taco's desktop harness,
start a separate fixture with `--pixels` to return coordinates in the
latest image's pixel space. With the typed cue `连续点击蓝色方格`, the
fixture registers a task in its first reply so passive observations can
wake the harness. Use a controlled screen with one blue target.
Do not attach this worker to an unrestricted desktop.

For model measurements, point the client at a dedicated native server.
The client checks the pinned MiMo revision, compact KV and executor.
Use WebSockets 15 or later on hosts with an HTTP or SOCKS proxy.

```sh
PYTHONPATH=python python -m bench.live_session.grid --base http://127.0.0.1:8000 --turns 5 --trials 20 --miss
```

Each trial starts with a new history and alternates the order of the two
protocols. Chat sends the full transcript with inline PNGs over HTTP/SSE.
Live sends each current PNG and incremental cue over a single WebSocket.
Both render the same board and use the same instruction and output budget.
A valid, settled move and click must hit the current cell before the board
changes. With `--miss`, the first click has no effect. The next screen
shows the same target. Invalid answers fail the task. A protocol error or
incomplete stream aborts the run. No desktop input is generated.

## Reading the JSON lines

- First row identifies the service. Subsequent trials report application
  bytes sent through task completion, including the Live open and binary
  headers, excluding authentication, transport framing and teardown.
- A single client clock measures from the first board to the final board
  update, excluding connection setup. Correct clicks per second includes
  the time lost on misses. The confirmed effect is a simulated state change.
- `wait_ms` covers rendering and selecting the next input. Times to first
  text, first complete command pair, dispatch after settlement and confirmed
  effect all start at selection. A missed click has no confirmed effect.
  Summaries use nearest-rank percentiles. Task times include successful
  trials only. Initial and steady mean first and subsequent turns of each
  session, independent of whether the model is warm.
- `server_delta` is a difference of process-wide counters from
  `/metrics/live`. Use one client. Live includes per-step worker usage
  when available. Token counts include multimodal positions. Time fields
  ending in `_ms` use milliseconds. No cost or missing KV values are inferred.
- The test suite separately exercises a duplicate delta, a missing delta,
  reconnect after execution, repeated receipt, stale completion across
  rotation, silence, required empty output, split WAV upload, cancellation
  and truncation. These faults are excluded from normal latency samples.
