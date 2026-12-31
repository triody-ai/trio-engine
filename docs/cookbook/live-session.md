# Live Intelligence Protocol v0.1

Trio and [Taco](https://github.com/justkyriecai/taco/issues/73) use [#94](https://github.com/triody-ai/trio-engine/issues/94) as the draft contract. Keep the input window separate from GPU residency. One connection owns the current writer lease, and one response at a time can advance the model history.

The new route is `/v1/live`. Existing `/v1/duplex` and Chat clients keep their original contracts.

## Connect to MiMo

Install the `mimo` extra and start the [native server](mimo-flash.md).
Use the same `Authorization: Bearer …` header as Chat for the WebSocket upgrade
or WebRTC offer. Without a configured key, use an isolated loopback interface.
An instance serves one principal. A gateway must isolate tenants and route a
reconnect to the process holding that Session. Keep the resume token private.
Use TLS outside loopback.

The following WebSocket client sends only one new input on its second turn.
It never echoes the model's output. Set `TRIO_API_KEY` first.

```python
import json
import os
from websockets.sync.client import connect

headers = {"Authorization": "Bearer " + os.environ["TRIO_API_KEY"]}
with connect("ws://127.0.0.1:8000/v1/live", additional_headers=headers) as ws:

    def send(kind, **fields):
        ws.send(json.dumps(dict(type=kind, **fields)))

    send(
        "session.open",
        version="0.1",
        model="XiaomiMiMo/MiMo-V2.6-Flash-RL",
        instructions="Respond concisely.",
        policy="required",
        max_tokens=128,
        required=["text", "resume", "window", "flow"],
    )
    ready = json.loads(ws.recv())
    if ready["type"] != "session.ready":
        raise RuntimeError(ready["code"])
    revision = ready["revision"]
    for seq, text in enumerate(["Remember the word copper.", "What was the word?"], 1):
        send(
            "input.commit",
            commit_id=f"c{seq}",
            window=ready["window"],
            base_revision=revision,
            through_seq=seq,
            items=[dict(seq=seq, role="user", parts=[dict(type="text", text=text)])],
        )
        while True:
            event = json.loads(ws.recv())
            if event["type"] == "error":
                raise RuntimeError(event["code"])
            if event["type"] == "output.delta":
                print(event["delta"], end="", flush=True)
            if event["type"] == "response.done":
                if event["outcome"] != "completed":
                    raise RuntimeError(event["outcome"])
                revision = event["revision"]
                print()
                break
    send("session.close")
```

## Decisions and progress

One writer controls an ordered Window, initially 1. Number selected inputs
from 1. A captured screen belongs to a `user` item. Tool receipts can carry
`{"type":"tool_result","action_id":"a1","status":"posted","text":"…"}`
under role `tool`. Keep the receipt distinct from the next observation.
Static instructions use the system template. The MiMo adapter renders
ordered `developer`, `tool` and `user` parts as input to a user turn. Supply
the desired text representation for receipts or use the default JSON form.
Only rotation accepts read-only `assistant` history.

`input.append` stages items without changing history. An `input.commit`
can supply them inline or select already staged items through an inclusive
`through_seq`. Only an explicit decision may have an empty input delta.
Missing sequence numbers stop the commit. Retry with the same commit ID and
body after staging the gaps. Conflicting rewrites are rejected. A staged
tail can be dropped by rotating the Window.

| Policy | Trigger | Final event |
| --- | --- | --- |
| `none` | omit | `input.applied` after prefill without sampling or adding an assistant turn |
| `auto` | `now` by default | `response.done` allows confirmed silence |
| `required` | `now` by default | empty output fails explicitly |

`input.accepted` reports contiguous receipt. `input.committed` freezes the
selected inputs and advances the revision. `response.started` identifies the
decision and its input revision. `input.applied` confirms absorption. Successful
visible responses emit zero-based indexed `output.delta` chunks and an
`output.item_done` before settling. The final revision on `response.done`
includes the model's retained output. MiMo silence requires a first and only
sample of token 151645, no visible text and a stop finish. An empty stream
alone is inconclusive. A length finish is `truncated`.

The client can stage while decoding. Wait for settlement before committing a
dependent batch. Consecutive prefill-only submissions can replace
`base_revision` with `after_commit_id`. A successor fails if the predecessor
cannot establish the expected prefix. Use `flow.update` for current capacity.
The queue admits eight pending submissions. Optional `max_queue_ms` starts
once the submitted media dependencies are present. The server checks the
deadline before model admission. A busy executor can return a retryable
`unavailable` error with `retry_after_ms`.

For a hard stop, revoke local execution authority first and send
`response.cancel` with the response ID. A settled response wins a race.
Cancellation records the retained prefix. Never dispatch a partial command,
repeat an uncertain action or grant fresh authority on replay. Device
effects require their own action ledger.

## Media and transports

For each selected PNG, JPEG or mono PCM16 WAV (16 or 24 kHz), send binary
messages with a four-byte big-endian header length, UTF-8 JSON header and
raw bytes. Repeat all metadata for each chunk. Offsets count bytes.

```python
import hashlib


def upload(ws, data, media_id, window, mime):
    digest = hashlib.sha256(data).hexdigest()
    for offset in range(0, len(data), 65536):
        header = json.dumps(
            dict(
                type="media.put",
                media_id=media_id,
                window=window,
                mime_type=mime,
                offset=offset,
                total_bytes=len(data),
                sha256=digest,
            )
        ).encode()
        ws.send(len(header).to_bytes(4, "big") + header + data[offset : offset + 65536])
```

Reference the ID as `{"type":"image","media_id":"f1"}` or
`{"type":"audio","media_id":"a1"}`. The service checks a supplied digest
and remembers object identity across Windows. Repeating the exact same
chunk is safe. A `media.ready` confirms receipt. The commit can race the
upload. After one second, `media.missing` reports missing IDs and known
half-open byte ranges. Repair gaps and retry the identical commit.
No media upload independently triggers inference.

Optional descriptors on each part describe the uploaded object. `byte_length`
includes the file header. Image `width` and `height` use original pixels.
For WAV, `sample_rate` and `channels` must match the source. Supply both
`sample_start` and `sample_end` or omit both. The half-open interval must
span the source frames before padding. Use nonnegative safe integers.
A mismatch returns `invalid_input` before the commit or rotation takes effect,
including when reusing cached media.

Control messages are limited to 2 MiB, headers to 4 KiB, chunks to 64 KiB
and objects to 8 MiB. WAV inputs also have a 2 MiB and 30 second limit.
Each Window reserves up to 128 MiB of compressed media across 1,024 objects.
The model enforces additional context and decoded media limits.

For WebRTC, create ordered reliable `live.control` and `live.media` DataChannels.
POST the complete, non-trickle `{"type":"offer","sdp":"…"}` to
`/v1/live/rtc` and apply its answer. Set `TRIO_LIVE_ICE_SERVERS` to
comma-separated ICE URLs when a relay is required. Keep binary media
messages within 16 KiB including the header. Control messages up to 16 KiB
are UTF-8 text. Split larger control messages into ordered binary fragments
of at most 15 KiB each with the same four-byte big-endian total UTF-8 length
prepended to every fragment.

Optional incoming tracks require an explicit `tracks` list in the offer
matching the SDP, with at most one `audio` and one `video`. Select an exact
frame via `{"type":"track.bind","kind":"video","window":1,"media_id":"f1","rtp_timestamp":90000}`.
Video uses the sender's 90 kHz RTP clock. Audio uses 48 kHz and requires
`samples` in multiples of 960 up to 96,000. Binding encodes one selected
picture as PNG or a contiguous span as WAV. Missing timestamps fail closed.
Use binary objects for original, byte-exact screenshots. The optional RTP
binding requires a compatible aiortc timestamp mapper.

### Optional JPEG dictionaries

Set `TRIO_LIVE_JPEG_DEFLATE=1` before starting the native MiMo server or
pass `jpeg_deflate=True` to `application`. Request `jpeg_deflate_v1` in
`session.open.optional`. Use it only if `session.ready.capabilities`
includes that name. The default server configuration leaves it off.

1. Choose an opaque `jpeg_scope` ID for the current capture source and
   authorization. Send the full first JPEG with this field on each
   `media.put` chunk. Change the ID and send a full image on a source,
   permission, writer or window change.
2. Use only the most recent single image confirmed by `input.applied`.
   Text and audio alone do not change the base. Multiple images clear it.
   Both JPEGs must fit within 256 KiB each.
3. Keep the full target's `media_id`, `total_bytes` and hex `sha256`.
   Send one binary `media.put` at offset zero with the same `jpeg_scope`,
   `encoding="jpeg_deflate_v1"` and the previous JPEG's hex `base_sha256`.
   Fall back to the full JPEG if the payload cannot save a chunk.
4. On a missing base or failed reconstruction, the pending commit reports
   `media.missing`. Resend the full JPEG under the same identity, without
   `encoding` or `base_sha256`, then retry the same commit.

Split the target into successive 12,288-byte slices. The final slice can
be shorter. At each target offset `i`, set `end = i + 12288 + 2048` and
use dictionary `previous[max(0, end - 32768):end]` (Python slice semantics).
Encode each slice independently as raw DEFLATE. Prefix each compressed
slice with its byte length as an unsigned big-endian 16-bit integer.
Concatenate the prefixed slices. The receiver verifies exact lengths,
stream boundaries and the target digest. Flow credits count the restored
JPEG bytes.

## Recovery, accounting and verification

Save the last contiguous replayable `event_id`, revision and pending IDs.
Send `session.resume` with `session_id`, `resume_token`, `event_id`,
`revision` and `commit_ids`. A successful resume fences the old writer,
returns current progress and pending and settled IDs, then replays missing
events. A repeated commit returns its original terminal event without a new
sample. Ignore duplicate event IDs. Check the returned revision before
submitting any new input. Replay covers 8,192 events. By default the Session
retains up to 8,192 submission keys and 8,192 media identities across all
Windows. Rotating does not replenish these default limits. A disconnected Session
expires after five minutes. Five minutes of transport inactivity also
detaches a writer. Expiration, server restart or an unavailable replay
range requires reconstruction. Explicit close releases the Session.

To rotate, send `window.rotate` with a new commit ID, current base revision,
next Window number, instructions, read-only items numbered from 1,
`through_seq` and `media_ids` to rebind. For an empty snapshot use `items: []`
and `through_seq: 0`. Wait for `window.ready` before writing to that
Window. A failed rotation leaves the old history intact.

### Long sessions

Request `window_retention` in `session.open.optional` or `required`. Apply
these rules only if `session.ready.capabilities` includes it. A resume
preserves the negotiated mode. The event replay limit stays at 8,192.

- Include `window` on every append, upload, commit and rotation. Prefix
  each `commit_id` with the **source** Window's decimal number, a colon and
  a unique nonempty suffix. A UUID is optional. For example, to rotate
  from 7 to 8 send `window: 8` with `commit_id: "7:rotate"`.
- Use `<mime_type>:<lowercase SHA-256 hex of bytes>` for uploaded
  `media_id` values. The optional `sha256` field contains just the digest.
  Reupload released content under the same ID only with identical bytes
  and MIME type.
- When the server encodes a `track.bind` selection, the client cannot
  predict the digest. Use `<source window>:track:<unique suffix>`.
  Both `track.bind` and raw `media.put` accept this form. It binds the
  first completed upload's MIME type and bytes to that ID in the source
  Window. Only an explicit rebind can carry those bytes forward. Once
  released, a scoped ID cannot be uploaded again in a later Window.
- Before rotating, settle pending submissions and reconcile device receipts.
  Each successful rotation retains the current and preceding source Windows'
  keys, fingerprints and terminal results, including the rotation itself.
  Retry an unacknowledged rotation unchanged. A retry outside those two
  Windows fails with `stale_window`. Reconcile against durable events and
  device receipts before reconstructing. Never assign an uncertain action
  a fresh key to get past a rejection.

For both modes, `flow.update.available_commits` counts new ordinary keys,
`available_rotations` counts new rotation keys, and `available_batches`
limits queued work. A new ordinary submission needs both a commit and a
batch credit. `available_objects` counts new media IDs. Completing an
existing upload and retrying a retained key need no new identity credit.

With `window_retention`, rotate before exceeding `limits.max_items` input
sequence numbers or `limits.max_commits` keys (8,192 each per Window).
At zero ordinary credits the server reserves eight extra rotation keys.
Pre-admission snapshot validation errors leave the reserve intact.
Retryable failures pin the original fingerprint. Repair the cause and
reuse the same key and body even with zero new-key credits. If no valid
retry remains and rotation credits run out, reconstruct in a new Session
after reconciling all pending work. Without this capability use that same
handoff before exhausting the session-wide limits.

### Inference accounting

Resident inference state may be evicted while logical history survives.
On the next native invocation the engine reuses matching positions or
rebuilds from retained IDs and media. Read terminal usage for actual
`prompt_tokens`, `cached_tokens`, `fresh_positions`, `generated_tokens`,
`encoded_images` and `encoded_clips` when available. Counts include
multimodal model positions. Timing fields ending in `_ms` are milliseconds.
`queue_ms` measures waiting after dependencies are ready and
`input_prepare_ms` covers prompt preparation. `media_host_ms` measures time
inside encoder calls on the host, which may overlap device execution.
Worker timings include queue, prefill, first sample, decode and elapsed time.
Do not add overlapping durations.

Run the [closed-loop comparison](https://github.com/triody-ai/trio-engine/blob/mimo-flash-duplex/bench/live_session/README.md) and
the [independent text peer](https://github.com/triody-ai/trio-engine/blob/mimo-flash-duplex/bench/live_session/INTEROP.md) locally.
Scripted behavior and tiny CPU weights test the contract. Production model
quality, GPU latency and public-network transport need separate measurements.

## Reuse a short speech prefix

Request `audio_lookback` in `session.open.optional` and check
`session.ready.capabilities` before using it. Use `required` instead when the
application cannot operate without the extension. Without negotiation,
continue sending only fresh audio.

A Harness can supply read-only context at a speech boundary. Upload a WAV
containing only new samples. Keep the same `source` and `audio_lane` while
capture is continuous. Change the lane when the microphone, segment or
screen target changes. The following part adds 3,200 fresh samples. It
borrows 12,800 samples from the preceding committed WAV for the encoder.

```json
{
  "type": "audio", "source": "microphone", "audio_lane": "mic-7",
  "sample_rate": 16000, "channels": 1,
  "media_id": "clip-b", "sample_start": 16000, "sample_end": 19200,
  "audio_lookback": [
    {"media_id": "clip-a", "sample_start": 3200, "sample_end": 16000}
  ]
}
```

Keep the original timeline in sample units. The Harness supplies the
model-facing cue `{"window":{"from":3200,"fresh":16000,"end":19200}}`.
Only fresh samples can carry a new instruction. Do not renew an action
grant from replayed audio. Reference at most 32 contiguous slices in
order. The combined span with a prefix may not exceed one second. Longer
new speech stays intact without a prefix. Do not borrow across a Window
boundary or after an action.

Use the same nonempty `source` and `audio_lane` strings for every eligible
clip, including the first clip. Include the sample rate, channel count,
start and end. Only the first scoped clip in a commit may reference a
prefix. Each reference names the original upload and its absolute range,
never a previously assembled waveform. Only the oldest slice can be
trimmed. A visible response, cancellation, failed generation, tool receipt
or rotation ends continuity. A silent response or `none` prefill keeps it.
An invalid reference fails before the history advances.

For these clips, `usage.audio_windows` reports the actual ranges in order.
`audio_new_samples` and `audio_lookback_samples` count the fresh and borrowed
samples separately. `audio_positions` counts model positions for the whole
assembled waveform, excluding template markers. The source upload and
old KV stay unchanged. The joined waveform still costs acoustic encoding
and new model positions.
