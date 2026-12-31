"""Single-device MiMo projections on Trio's scheduler, KV arena and native stepper."""

from __future__ import annotations

import asyncio
import logging
import os
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from time import perf_counter

import torch
from tokenizers.decoders import DecodeStream

from . import pipeline, recipe
from .engine import Engine, chunk_for, scan_token_ids
from .models.mimo_input import ANSWER, AUDIO, END, IM_END_ID, IMAGE, media_limits, projection
from .models.mimo_native import MiMo
from .stepper import Manifest, Stepper

log = logging.getLogger(__name__)


@dataclass
class Turn:
    submitted: float = field(default_factory=perf_counter)
    projected: float = 0.0
    first_step: float = 0.0
    events: deque = field(default_factory=deque)
    spans: list[tuple[int, range, str, object]] = field(default_factory=list)
    held: dict[int, torch.Tensor] = field(default_factory=dict)
    stats: dict = field(default_factory=dict)


class ProjectedMiMo(MiMo):
    """Represent immutable media as unique spans for exact prefix comparisons.

    These IDs never enter the embedding table. Each new span is replaced
    with media positions and its projected features enter the encoder pages.
    """

    def __init__(self, path, batch, dtype, encode, capacity, max_items, eager):
        # Larger pages shrink the host-side table at each live cut and
        # decode step. Keep fine-grained prefix reuse for short requests.
        tokens_per_page = int(os.getenv("TRIO_MIMO_PAGE_TOKENS", "4"))
        if tokens_per_page not in (4, 32):
            raise ValueError("TRIO_MIMO_PAGE_TOKENS must be 4 or 32")
        super().__init__(path, batch, dtype=dtype, tokens_per_page=tokens_per_page, compact_kv=True, eager=eager)
        self.encode = encode
        # GPU embeddings and the IDs used to compare full prefixes have
        # independent lifetimes. The identity index holds no raw media.
        self.identities: OrderedDict[tuple[str, str], range] = OrderedDict()
        self.max_items = max_items
        self.capacity = capacity
        self.media: OrderedDict[int, torch.Tensor] = OrderedDict()
        self.size = 0
        self.next_id = self.c["vocab_size"]
        self.pads = {self.c[k + "_token_id"]: k for k in ("image", "audio")}

    def _encode(self, kind, value, turn):
        start = perf_counter()
        hidden = self.encode(kind, value)
        turn.stats["media_host_ms"] = turn.stats.get("media_host_ms", 0.0) + (perf_counter() - start) * 1000
        if hidden.ndim != 2 or not len(hidden) or hidden.shape[1] != self.c["hidden_size"]:
            raise ValueError("invalid MiMo encoder output")
        turn.stats["encoded_images" if kind == "image" else "encoded_clips"] += 1
        turn.stats["encoded_positions"] += len(hidden)
        return hidden.to(device=self.device, dtype=self.dtype)

    def _remember(self, first, hidden, turn):
        # A pending row can straddle multiple scheduler steps. Pin only
        # embeddings this turn actually uses, including oversize entries.
        turn.held[first] = hidden
        if len(hidden) > self.capacity:
            return
        self.media[first] = hidden
        self.size += len(hidden)
        while self.size > self.capacity:
            _, old = self.media.popitem(last=False)
            self.size -= len(old)

    def _identity(self, kind, key, value, turn):
        k = (kind, key)
        if k in self.identities:
            self.identities.move_to_end(k)
            return self.identities[k]
        hidden = self._encode(kind, value, turn)
        if self.next_id + len(hidden) > 2**31:
            raise RuntimeError("MiMo media IDs exhausted, restart the worker")
        entry = range(self.next_id, self.next_id + len(hidden))
        self._remember(entry.start, hidden, turn)
        self.next_id += len(hidden)
        self.identities[k] = entry
        if len(self.identities) > self.max_items:
            self.identities.popitem(last=False)
        return entry

    def _materialize(self, span, kind, value, turn):
        first = span.start
        if first in turn.held:
            return turn.held[first]
        if first in self.media:
            self.media.move_to_end(first)
            turn.held[first] = self.media[first]
            return self.media[first]
        hidden = self._encode(kind, value, turn)
        if len(hidden) != len(span):
            raise ValueError("MiMo encoder changed the length of a retained attachment")
        self._remember(first, hidden, turn)
        return hidden

    @torch.inference_mode()
    def project(self, ids, media, keys, turn, limit):
        turn.stats.update(encoded_images=0, encoded_clips=0, encoded_positions=0)
        # The native scan returns only sparse pad positions. Preserve the exact
        # Python comparisons and lookups for custom sequences and token types.
        pads = scan_token_ids(ids, self.c["vocab_size"], self.pads, self.max_items)
        if not ids or (pads is None and any(t < 0 or t >= self.c["vocab_size"] for t in ids)):
            raise ValueError("invalid MiMo prompt token")
        if set(media) != set(keys) or set(media) - set(self.pads.values()):
            raise ValueError("invalid MiMo media")
        for pad, kind in self.pads.items():
            n = ids.count(pad) if pads is None else sum(t == pad for _, t in pads)
            if n != len(media.get(kind, ())) or n != len(keys.get(kind, ())):
                raise ValueError("MiMo media placeholder count mismatch")
        cursor = dict.fromkeys(self.pads.values(), 0)
        tokens = []
        start = 0
        for pos, t in enumerate(ids) if pads is None else pads:
            kind = self.pads.get(t)
            if kind is None:
                tokens.append(t)
                continue
            if pads is not None:
                tokens.extend(ids[start:pos])
                start = pos + 1
            i = cursor[kind]
            cursor[kind] += 1
            value = media[kind][i]
            span = self._identity(kind, keys[kind][i], value, turn)
            turn.spans.append((len(tokens), span, kind, value))
            tokens.extend(span)
            if len(tokens) > limit:
                raise ValueError("live context exhausted")
        if pads is not None:
            tokens.extend(ids[start:])
        if len(tokens) > limit:
            raise ValueError("live context exhausted")
        return tokens


class MediaPages(Stepper):
    """Publish the projected attachment for each placeholder into Trio's arena."""

    def __init__(self, context, width):
        self.manifest = Manifest(name="encoder", stride=context, emit=width * 4, max_num_batched_tokens=context)
        self.width = width
        self.held = {}

    def bind(self, b):
        self.page = b.emit_class
        self.feeds = b.arena.pages(b.emit_class, (self.width,), torch.float32)

    @torch.inference_mode()
    def step(self, steps):
        results = []
        for step in steps:
            pages = list(step.emit)
            outputs = []
            for _, n, (_, data) in step.elements:
                ids, pages = pages[:n], pages[n:]
                indices = torch.tensor(ids, device=self.feeds.device)
                ppc = self.feeds.shape[1]
                first, offset = map(int, data.split(b","))
                self.feeds[indices // ppc, indices % ppc] = self.held[first][offset : offset + n].float()
                outputs.append((("pages", self.page, ids), n))
            results.append(outputs)
        return results


class NativeExecutor:
    """Serve one resident stream. A changed owner or divergent prefix requires a fresh stream."""

    backend = "native"

    def __init__(
        self,
        path,
        tokenizer,
        encode,
        *,
        context,
        memory,
        sessions,
        batch,
        device="cuda",
        dtype=torch.bfloat16,
        eos=(151643, IM_END_ID, 151672),
        capacity=None,
        eager=False,
    ):
        self.tokenizer = tokenizer
        self.eos = tuple(eos)
        self.context = context
        self.stats = {}
        self.active = set()
        # Remember two windows per connection, including a cut in flight.
        items = 2 * sessions * sum(media_limits(context).values())
        self.model = ProjectedMiMo(path, batch, dtype, encode, context if capacity is None else capacity, items, eager)
        if not 0 < batch <= context:
            raise ValueError("batch must fit the context")
        if context > self.model.cfg.max_position:
            raise ValueError("context exceeds MiMo position limit")
        if sessions != 1:
            raise ValueError("expected one live MiMo session")
        self.owner = self.sid = None
        self.tokens = []
        self.pending = 0
        self.encoder = MediaPages(context, self.model.c["hidden_size"])
        self.batch = batch
        self.buffer = min(context, max(16384, batch))
        self.graph = pipeline.llm("lm", "encoder", buffer=self.buffer)
        self.engine = Engine(
            recipe.start("mimo-flash", sessions),
            device,
            memory=memory,
            chunk_bytes=chunk_for([self.model]),
            overlap=False,
        )
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="mimo")
        try:
            self.engine.add(self.encoder)
            self.engine.add(self.model)
            self.model.check_live_capacity(self.engine, self.graph, limit=context)
            if self.engine.device.type == "cuda":
                if self.model.paired_prefill and os.getenv("TRIO_MIMO_ONLINE_PREFILL") in ("fold4", "fold4-b3"):
                    # The executor steps on a different thread from bind.
                    # cuDNN's plan cache is thread-local.
                    self.pool.submit(self.model.warm_execution_thread).result()
                torch.cuda.synchronize(self.engine.device)
        except BaseException:
            self.pool.shutdown(wait=True)
            self.engine.shutdown()
            raise
        self.warmup_ms = None

    async def warmup(self):
        """Run a bounded desktop cut on the engine thread before serving any socket."""
        import numpy as np
        from PIL import Image

        from .models.mimo_media import Encoders

        size = (1024, 662) if self.context >= 1024 else (128, 64)
        source = "<|im_start|>user\n" + IMAGE + AUDIO + "Reply with []." + END + ANSWER
        media = {"image": [Image.new("RGB", size)], "audio": [(np.zeros(3200, dtype=np.float32), 16000)]}
        # A warm-up can populate kernel caches but must never match a real attachment.
        keys = {"image": ["warmup-image"], "audio": ["warmup-audio"]}
        started = perf_counter()
        async for _ in self.generate(source, media, keys, limit=2, request_id="warmup"):
            pass
        device = self.engine.device
        if (
            self.warmup_ms is None
            and device.type == "cuda"
            and isinstance(self.model.encode, Encoders)
            and torch.cuda.get_device_capability(device) == (10, 3)
        ):
            # At 50 codec frames/s these exercise the next two 128-row
            # ranges beyond the desktop cut. Plans are local to the worker.
            def speech():
                for seconds in (3, 6):
                    self.model.encode("audio", (np.zeros(16000 * seconds, dtype=np.float32), 16000))
                torch.cuda.synchronize(device)

            await asyncio.get_running_loop().run_in_executor(self.pool, speech)
        self.warmup_ms = round((perf_counter() - started) * 1000, 3)
        log.info("MiMo native warm-up completed in %.1f ms", self.warmup_ms)

    @staticmethod
    def prepare_projection(body, previous, tokenizer):
        return projection(body, previous, tokenizer=tokenizer)

    def shutdown(self):
        self.pool.submit(self._reset).result()
        self.pool.shutdown(wait=True)
        self.engine.shutdown()

    @property
    def broken(self):
        return self.engine.broken

    def _reset(self):
        if self.sid in self.engine.callbacks:
            self.engine.abort(self.sid)
        self.sid = self.owner = None
        self.tokens = []
        self.pending = 0
        self.model.media.clear()
        self.model.identities.clear()
        self.model.size = 0
        self.model.next_id = self.model.c["vocab_size"]

    async def release(self, owner):
        if self.owner == owner:
            await asyncio.get_running_loop().run_in_executor(self.pool, self._reset)

    def _inject(self, tokens, elements, n):
        self.engine.inject(self.sid, tokens, elements, limit=self.context, prefill_only=n == 0, request_max_new=n)
        if not n:
            while self.engine.step():
                pass
            if self.events:
                raise RuntimeError(getattr(self.events[0], "reason", "unexpected output during silent prefill"))

    def _open(self, turn, source, media, keys, n, owner):
        t = perf_counter()
        turn.stats["engine_queue_ms"] = (t - turn.submitted) * 1000
        if owner is None or self.owner != owner:
            self._reset()
        ids = self.tokenizer.encode(source, add_special_tokens=False).ids if isinstance(source, str) else source
        tokens = self.model.project(ids, media, keys, turn, self.context - n)
        start = len(self.tokens)
        if start >= len(tokens) or tokens[:start] != self.tokens:
            # IDs may refer to the same media on this socket, but a different
            # text prefix invalidates both global attention and the SWA ring.
            self.engine.abort(self.sid)
            self.sid = None
            self.pending = start = 0
        if self.sid is None:
            self.events = deque()
            self.sid = self.engine.open(
                self.graph,
                {"lm": ("tokens", [])},
                {"lm": {"temperature": 0.0, "max_new": self.context, "eos": list(self.eos)}},
                on_event=self.events.append,
            )
        self.owner = owner
        self.tokens = tokens
        turn.events = self.events
        turn.projected = perf_counter()
        turn.stats.update(
            prompt_tokens=len(tokens), cached_tokens=start - self.pending, render_ms=(turn.projected - t) * 1000
        )
        self.encoder.held = turn.held
        tail = tokens[start:]
        spans = []
        for pos, span, kind, value in turn.spans:
            if pos >= start:
                self.model._materialize(span, kind, value, turn)
                spans.append((pos - start, span))
                tail[pos - start : pos - start + len(span)] = [-1] * len(span)
        turn.first_step = perf_counter()
        for fragment, elements, last in self._fragments(tail, spans):
            self._inject(fragment, elements, n if last else 0)
        # The final sampled token is consumed on the next injection. It
        # belongs in the transcript but has no KV entry yet.
        self.pending = int(n > 0)

    def _fragments(self, tail, spans):
        """Split oversize media on native batch boundaries, including a pending sample.

        Cutting at an image boundary changes the shapes seen by the expert
        kernels. Allow a split inside a single projected attachment instead.
        """
        offset = 0
        width = (self.buffer // self.batch) * self.batch
        remaining = sum(len(span) for _, span in spans)
        while offset < len(tail):
            end = len(tail) if remaining <= self.buffer else offset + width - (self.pending if not offset else 0)
            elements = []
            for pos, span in spans:
                if pos >= end:
                    break
                lo, hi = max(offset, pos), min(end, pos + len(span))
                if hi > lo:
                    elements.append((("bytes", f"{span.start},{lo - pos}".encode()), hi - lo))
                    remaining -= hi - lo
            yield tail[offset:end], elements, end == len(tail)
            offset = end

    def _close(self, turn, retain):
        if not retain:
            self._reset()
        turn.spans.clear()
        turn.held.clear()

    async def generate(self, prompt, media, uuids, *, limit, request_id, prefill_only=False, owner=None):
        if not request_id or self.active or limit < 1:
            raise ValueError("invalid MiMo request ID or generation limit")
        loop = asyncio.get_running_loop()
        turn = Turn()
        start = turn.submitted
        decode = DecodeStream(skip_special_tokens=True)
        retain = False
        self.active.add(request_id)
        self.stats[request_id] = metric = turn.stats
        metric.update(generated_tokens=0, generated_token_ids=[], finish_reason=None)
        try:
            await loop.run_in_executor(
                self.pool, self._open, turn, prompt, media, uuids, 0 if prefill_only else limit, owner
            )
            metric["fresh_positions"] = metric["prompt_tokens"] - metric["cached_tokens"]
            if prefill_only:
                now = perf_counter()
                metric["engine_prefill_ms"] = (now - turn.first_step) * 1000
                metric["engine_elapsed_ms"] = (now - start) * 1000
                metric["decode_ms"] = 0.0
                retain = owner is not None
                return
            while True:
                if not turn.events:
                    if not await loop.run_in_executor(self.pool, self.engine.step) and not turn.events:
                        raise RuntimeError("native MiMo session stalled")
                    continue
                event = turn.events.popleft()
                if event.kind != "output":
                    raise RuntimeError(getattr(event, "reason", "unexpected native MiMo event"))
                token = event.data[0]
                now = perf_counter()
                elapsed = (now - start) * 1000
                if not metric["generated_tokens"]:
                    metric["first_token_ms"] = elapsed
                    metric["engine_prefill_ms"] = (now - turn.first_step) * 1000
                metric["generated_tokens"] += 1
                stopped = token in self.eos
                self.tokens.append(token)
                metric["generated_token_ids"].append(token)
                if stopped or metric["generated_tokens"] == limit:
                    metric["finish_reason"] = "stop" if stopped else "length"
                    metric["engine_elapsed_ms"] = elapsed
                    metric["decode_ms"] = elapsed - metric["first_token_ms"]
                yield ("" if stopped else decode.step(self.tokenizer, token) or ""), 1
                if metric["finish_reason"]:
                    retain = owner is not None
                    break
        except (GeneratorExit, asyncio.CancelledError):
            metric["finish_reason"] = metric["finish_reason"] or "abort"
            raise
        finally:
            # Canceled opens and in-flight steps finish first on this same queue.
            try:
                await asyncio.shield(loop.run_in_executor(self.pool, self._close, turn, retain))
            except asyncio.CancelledError:
                # A late disconnect may race the final successful close.
                # Queue the reset before admitting another owner.
                if retain:
                    await asyncio.shield(loop.run_in_executor(self.pool, self._reset))
                raise
            finally:
                self.active.remove(request_id)
            metric["elapsed_ms"] = (perf_counter() - start) * 1000
            if len(self.stats) > 256:
                for old in list(self.stats):
                    if old not in self.active and old != request_id:
                        del self.stats[old]
                        break
        if stopped and token == IM_END_ID and metric["generated_tokens"] == 1:
            metric["first_eos_id"] = token
