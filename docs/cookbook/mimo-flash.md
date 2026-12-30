# MiMo-V2.6-Flash-RL

Run the [RL checkpoint](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL) with native images and speech. The worker accepts chat completions and retained duplex sessions. It uses the model's non-thinking template and greedy decoding.

## Launch

Use a dedicated Linux CUDA environment with Python 3.12, a compatible NVIDIA driver, a C++ toolchain and Rust. Allow 300 GB of local disk. The main weights, audio tokenizer and indexed MTP file total about 175 GB. The separate DFlash draft is excluded. Use one B300 for the full checkpoint. The launcher pins revision `9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92`.

```sh
git rev-parse HEAD
uv venv --python 3.12 .mimo
uv pip install --python .mimo/bin/python '.[mimo]' 'torch==2.14.0' 'torchaudio==2.11.1' \
    'transformers==5.22.0' 'tokenizers==0.23.3' 'triton==3.8.0'
.mimo/bin/python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'
.mimo/bin/trio serve XiaomiMiMo/MiMo-V2.6-Flash-RL --pipeline mimo-flash \
    --host 127.0.0.1 --context 524288 --sessions 1 --memory 0.8 --max-num-batched-tokens 512
```

For a local checkpoint, pass its snapshot directory. Include the index, shards, model config, tokenizer, `configuration_mimo_v2.py`, `modeling_mimo_v2.py`, `audio_tokenizer/config.json` and `audio_tokenizer/model.safetensors`. The native encoders verify both Python source hashes before loading. The service advertises the checkpoint revision only for a `snapshots/<revision>` path. Verify local files independently.

The context default is 32,768. The large setting above admits up to 524,288 positions including generated tokens. A preflight checks arena capacity for one stream, including the media buffer. Leave extra device memory for activations, the towers and kernel workspaces. For an exact 180 GiB arena on a sufficiently large device, run the following instead of the CLI.

```sh
.mimo/bin/python -c 'from trio_engine.mimo import MODEL, start; start(MODEL, context=524288, memory=180<<30)'
```

## Execution boundary

The service runs Trio's native image and speech encoders, hybrid MiMo decoder, paged KV and Rust scheduler. Each local attention layer retains its sliding state while global layers retain the active prefix. The worker keeps immutable attachments separate from physical KV. Each new media position enters the decoder through an encoder page. The executor supports one device and one active connection. An additional concurrent request is refused. `--enforce-eager` disables expert and media graph capture.

Check `/v1/models` for `trio_executor=native`, `trio_compact_kv=true`, the revision and registered expert layer counts. Registered kernels describe capabilities. Instrument the relevant kernel calls separately to verify which paths ran. The external baseline lives under `bench/baselines/` and cannot be selected by this service.

## Whole-frame prefill

The default step budget stays at 512. For a single 747-position preview,
use 1024 to prefill the entire frame in one step. On supported B300
configurations the first command preserves the two panels' projection
reductions. The second opts into online attention with different BF16
rounding. Run just one server at a time.

```sh
TRIO_MIMO_ONLINE_PREFILL=0 .mimo/bin/trio serve XiaomiMiMo/MiMo-V2.6-Flash-RL --pipeline mimo-flash \
    --context 524288 --sessions 1 --max-num-batched-tokens 1024
TRIO_MIMO_ONLINE_PREFILL=fold4 .mimo/bin/trio serve XiaomiMiMo/MiMo-V2.6-Flash-RL --pipeline mimo-flash \
    --context 524288 --sessions 1 --max-num-batched-tokens 1024
```

The folded kernel requires more than 65,536 prior positions. Raising the
context limit alone does not provide this history. See the [replay
protocol](https://github.com/triody-ai/trio-engine/blob/mimo-flash-duplex/bench/harness_replay/README.md#compare-single-frame-prefill)
for the shape restrictions and quality checks.

## Long-context decode

Set `TRIO_MIMO_PAGED_DECODE=1` before starting the native worker to opt
into split-K global attention for single-token steps from 61,441 through
524,288 visible positions. This option is independent of the prefill
settings. It targets B300 with PyTorch 2.14.0+cu130 and the default
non-deterministic BF16 settings. Unset the variable to use the original
reduction order.

The fused kernel changes rounding. Review the [decode comparison](https://github.com/triody-ai/trio-engine/blob/mimo-flash-duplex/bench/results/mimo-decode/q1-paged.md)
and evaluate free generation on your workload before adopting it.

## Retention and replay

A socket owns one resident stream. In projection mode, send `type=project`, an `input_id` starting at zero, `messages` with the entire current transcript and a per-reply `max_tokens`. Wait for `paused` and increment the ID before the next projection. A `{"type":"media_ref","index":0}` content part reuses the first attachment in the previous acknowledged projection, counting images and clips together in wire order. References cannot cross sockets. A new projection can discard stale content, including previous replies. Finish with `type=finish` and the last accepted ID.

A reference saves transfer. KV reuse also requires that the complete prior expanded prompt and generated IDs, including the actual stop token, exactly prefix the incoming transcript. A rewritten prompt, a re-tokenized reply or a changed image can force a full replay. The last sampled token still awaits its first forward pass. It is excluded from `cached_tokens`. Canceled generation discards its unpublished state.

For HTTP compatibility, `/v1/chat/completions` accepts a complete prompt each time. Anonymous calls never retain KV. When `TRIO_API_KEY` is configured, an authenticated client can supply the same opaque `X-Trio-Session` header of up to 128 characters on consecutive calls. Only one stream can remain resident. Changing identity drops it. Use a separate opaque identity for each conversation within this single-key trust boundary. HTTP accepts fresh attachments, with no `media_ref` protocol.

## Quiet Live turns

Set `"live_eos": true` on each chat request or duplex input that needs the signal.
Only the JSON boolean enables it. The prompt controls whether the model speaks.
The flag reports a natural stop. It never forces a token or rewrites `[]`.

When the first sample is `<|im_end|>` (151645), prefill completes the turn.
The model generates one token, no visible text and no separate decode step.
Look for `"first_eos_id": 151645` in the final HTTP or SSE choice with
`finish_reason="stop"`, or in the matching duplex `paused` or `done` event.
For SSE, wait for `[DONE]`. For duplex, check the current `input_id`.
Discard superseded or failed requests. After an HTTP disconnect, the worker
may still finish. Neither retained KV nor empty content confirms silence.
Other stop tokens, later stops, interruptions and prefix-only inputs omit this field.

On the next full projection, keep the empty assistant turn as
`{"role":"assistant","content":""}`. The template supplies its end marker.
The scheduler consumes that pending sample once with the next input.
A retained append already owns the marker.

## Duplex behavior

A start request can enable retain and pause_on_eos and reserve max_tokens across turns. Each append increments input_id. A prefill_only input warms a prefix without sampling. Only published output survives an interruption. For a new user turn append the rendered role boundaries, including an end marker after an interruption that sets needs_eos. Media parts carry no template markers. Supply a data URI for an inline JPEG or PNG, or input_audio with base64 mono WAV.

For live speech include a single audio placeholder and stream_audio=true. Wait for audio.open and send 16 kHz mono PCM16LE packets. Up to one audio.image may refresh the screen at the endpoint. Send audio.commit once at the end. The worker keeps speech continuous through packet boundaries and encodes the whole clip at commit. Partial audio flush is unsupported. Inspect /metrics/live for counts of generated and reused positions. Keep this worker on a private network. Set `TRIO_API_KEY` on the server and benchmark client to require a bearer token for /v1. Terminate TLS before remote access. Health and metrics endpoints are for the operator.

## Measuring a single live connection

Run this in the source checkout after starting the worker. Use a short synthesized greeting in mono 16 kHz PCM16 WAV format.

```sh
.mimo/bin/python scripts/mimo_bench.py --runs 6 --wav greeting.wav
```

Each run starts a new session, sends a greeting, asks for a count in English, shows a rectangle, sends speech alongside that same image, and asks the color from memory. The series number changes the initial text, picture and audio padding. To compare two configurations repeat `--series 741058` on separate worker processes. Use `--interrupt` to interrupt a count after its first delta, verify the new input ID and score the replacement arithmetic request. Keep the first run separate to see the cost of first use. `first_ms` runs from WebSocket send to the first public delta, including CPU processing. The decode row measures positions after the first delta through the stop token. Inspect the replies as well as speed. This measures neither concurrent capacity nor desktop execution.

First use can compile CUDA kernels. Persist the Hugging Face and GPU kernel caches. Exercise all modalities before admitting interactive traffic. One way to observe the cost is to compare /metrics/live before and after a session. Use differences in the cumulative first_token_ms and first_tokens counters for mean engine time to the first sampled token. The first_delta_ms and first_deltas counters cover the first nonempty text. Prefills count toward work and cache usage, but do not contribute a visible token.

## Validate a causal action loop

Run the following from the same checkout. Supply a synthetic mono PCM16 WAV at 16 or 24 kHz saying “Click the blue square.” The WAV replaces the text instruction on every spoken turn. The script checks the advertised executor, compact KV and snapshot revision before opening each socket.

```sh
.mimo/bin/python scripts/mimo_grid.py --turns 3
.mimo/bin/python scripts/mimo_grid.py --turns 2 --wav click-blue.wav
```

Each new PNG shows a different blue grid cell. The simulated board advances only when the completed two-line reply contains one move into that cell and exactly one click. A miss, duplicate, malformed reply or truncation stops the run. No desktop commands are dispatched. The terminal event includes input ID, media counts, prompt length and measured reuse. Report hits and failures along with latency.

Times start immediately before the WebSocket send. `first_ms` measures first visible text. On a verified hit, `move_ms` is the first complete move line and `action_ms` is the first complete move and click pair. `complete_ms` includes the stop event. Report the first turn separately from follow-ups. These times exclude board construction, JSON serialization, connection setup, real desktop capture and action dispatch. A short run on a configured 512K server does not measure a populated 512K context.
