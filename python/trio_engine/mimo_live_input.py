"""Build immutable MiMo history from Live commits, with one encode per new suffix."""

from __future__ import annotations

import json
from dataclasses import dataclass

from .models.mimo_input import ANSWER, AUDIO, END, IMAGE, Prompt, picture_bytes, recording_bytes, sound

# One 32x32 cell per context position at 512K. Bound retained PIL
# storage independently of the compressed upload and token budgets.
MAX_LIVE_PIXELS = 524288 * 32 * 32


def _text(value):
    if not isinstance(value, str) or any(
        token in value for token in ("<|im_start|>", END, "<|audio_pad|>", "<|image_pad|>", "<|video_pad|>")
    ):
        raise ValueError("invalid Live text")
    return value


def _check_source(part, obj, size):
    def match(name, expected):
        if name in part and (type(part[name]) is not int or part[name] != expected):
            raise ValueError(f"conflicting media {name}")

    match("byte_length", size)
    if obj.kind == "image":
        height, width = obj.source_shape
        match("width", width)
        match("height", height)
    else:
        frames, channels = obj.source_shape
        match("sample_rate", obj.value[1])
        match("channels", channels)
        if "sample_start" in part or "sample_end" in part:
            start, end = part.get("sample_start"), part.get("sample_end")
            if type(start) is not int or type(end) is not int or not 0 <= start < end < 2**53 or end - start != frames:
                raise ValueError("conflicting media sample interval")


@dataclass(frozen=True)
class Clip:
    key: str
    start: int
    end: int
    lane: tuple[str, str]
    rate: int

    def follows(self, previous):
        return self.lane == previous.lane and self.rate == previous.rate and previous.end == self.start


class Speech:
    """One candidate commit. Its prefix can only read the previous settled tail."""

    def __init__(self, previous=None):
        self.ends = previous.ends.copy() if previous else {}
        self.tail = previous.tail if previous else ()
        self.windows = []
        self.positions = 0

    def add(self, part, obj, committed):
        source, lane = part.get("source"), part.get("audio_lane")
        if not all(isinstance(s, str) and 0 < len(s) <= 256 for s in (source, lane)):
            raise ValueError("invalid speech lane")
        if "sample_start" not in part or "sample_end" not in part:
            raise ValueError("missing speech interval")
        clip = Clip(part["media_id"], part["sample_start"], part["sample_end"], (source, lane), obj.value[1])
        if "sample_rate" not in part or "channels" not in part or clip.start < self.ends.get(clip.lane, 0):
            raise ValueError("invalid fresh audio")
        if not self.tail or not clip.follows(self.tail[-1]):
            self.tail = ()
        start = clip.start
        if "audio_lookback" in part:
            refs = part["audio_lookback"]
            if self.windows or not isinstance(refs, list) or not 1 <= len(refs) <= len(self.tail):
                raise ValueError("invalid audio lookback")
            pieces = []
            for ref, prior in zip(reversed(refs), reversed(self.tail), strict=False):
                if not isinstance(ref, dict):
                    raise ValueError("invalid audio slice")
                lo, hi = ref.get("sample_start"), ref.get("sample_end")
                if (
                    ref.get("media_id") != prior.key
                    or type(lo) is not int
                    or type(hi) is not int
                    or hi != start
                    or hi != prior.end
                    or not prior.start <= lo < hi
                    or clip.end - lo > clip.rate
                ):
                    raise ValueError("noncontiguous audio lookback")
                pieces.append(_pcm(committed[prior.key][1], lo - prior.start, hi - prior.start))
                start = lo
            # Use only raw, unpadded clips. Never recursively reuse a previous joined waveform.
            obj = sound(b"".join(reversed(pieces)) + _pcm(obj, 0, clip.end - clip.start), clip.rate)
        self.ends[clip.lane] = clip.end
        self.tail = (*self.tail[-31:], clip)
        self.positions += obj.positions
        self.windows.append({"from": start, "fresh": clip.start, "end": clip.end})
        return obj

    def usage(self):
        if not self.windows:
            return {}
        return dict(
            audio_windows=self.windows,
            audio_new_samples=sum(w["end"] - w["fresh"] for w in self.windows),
            audio_lookback_samples=sum(w["fresh"] - w["from"] for w in self.windows),
            audio_positions=self.positions,
        )


def _pcm(obj, start, end):
    # sound() stores PCM16 divided by 32768. This conversion is exact in float32.
    return (obj.value[0][start:end] * 32768).astype("<i2").tobytes()


class LivePrompt:
    def __init__(self, tokenizer, instructions: str, *, prompt=None, objects=None, speech=None):
        self.tokenizer = tokenizer
        self.objects = objects or {}
        self.speech = speech
        if prompt is None:
            text = "<|im_start|>system\n" + _text(instructions) + END if instructions else ""
            prompt = Prompt(text, (), self._ids(text))
        self.prompt = prompt

    def _ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids if text else []

    def _extend(self, text, ids, items=(), objects=None, speech=None):
        # Every sealed edge is an atomic template boundary. Do not tokenize
        # old output again: a sampled BPE sequence need not round-trip.
        base = self.prompt
        if len(base.text) + len(text) > 1_000_000:
            raise ValueError("live context exhausted")
        prompt = Prompt(base.text + text, base.items + tuple(items), base.token_ids + ids)
        return LivePrompt(
            self.tokenizer, "", prompt=prompt, objects=self.objects if objects is None else objects, speech=speech
        )

    def append(self, items, media, *, generate, history=False):
        chunks, attachments = [], []
        pending = []

        def flush():
            if pending:
                chunks.append(_text("".join(pending)))
                pending.clear()

        objects = self.objects.copy()
        speech = Speech(self.speech) if self.speech is not None else None
        pixels = MAX_LIVE_PIXELS - sum(
            obj.value.width * obj.value.height for _, obj in objects.values() if obj.kind == "image"
        )
        role = None
        for item in items:
            source = item["role"]
            if source not in ("user", "developer", "tool") and not (history and source == "assistant"):
                raise ValueError("invalid Live role")
            if speech is not None and source in ("assistant", "tool"):
                speech.tail = ()
            current = "assistant" if source == "assistant" else "user"
            if current != role or current == "assistant":
                if role is not None:
                    flush()
                    chunks.append(END)
                chunks.append(ANSWER if current == "assistant" else "<|im_start|>user\n")
                role = current
            for part in item["parts"]:
                kind = part["type"]
                scoped = "audio_lane" in part or "audio_lookback" in part
                if scoped and (speech is None or kind != "audio" or source != "user"):
                    raise ValueError("invalid audio lookback")
                if kind == "text":
                    pending.append(_text(part["text"]))
                elif kind == "tool_result" and source == "tool":
                    value = part.get("text")
                    if value is None:
                        value = json.dumps({"action_id": part["action_id"], "status": part["status"]})
                    pending.append(_text(value))
                elif kind in ("image", "audio"):
                    flush()
                    key = part["media_id"]
                    if key in objects:
                        cap, obj = objects[key]
                        requested = part.get("max_patches", cap)
                        if kind != obj.kind or type(requested) is not int or requested != cap:
                            raise ValueError("conflicting media reference")
                    else:
                        data = media[key]
                        cap = part.get("max_patches", 8192) if kind == "image" else 8192
                        if kind == "image":
                            obj = picture_bytes(data, cap, remaining_pixels=pixels)
                            pixels -= obj.value.width * obj.value.height
                        else:
                            obj = recording_bytes(data)
                        objects[key] = cap, obj
                    _check_source(part, obj, len(media[key]))
                    if scoped:
                        if history and "audio_lookback" in part:
                            raise ValueError("audio lookback crosses window")
                        obj = speech.add(part, obj, self.objects)
                    elif kind == "audio" and speech is not None:
                        speech.tail = ()
                    chunks.append(IMAGE if kind == "image" else AUDIO)
                    attachments.append(obj)
                else:
                    raise ValueError("invalid Live part")
        if role is not None:
            flush()
            chunks.append(END)
        if generate:
            chunks.append(ANSWER)
        text = "".join(chunks)
        # With no new input, complete() decides whether the response breaks continuity.
        if speech is not None and (history or (items and not speech.windows)):
            speech.tail = ()
        return self._extend(text, self._ids(text), attachments, objects, speech)

    def complete(self, text, stats, *, silent=False):
        ids = stats.get("generated_token_ids")
        if ids is None:
            # Cancelled calls may only have a settled visible prefix. It
            # cannot retain speculative KV and must be rebuilt from text.
            # A generated marker must stay visible, never become a new
            # media placeholder when re-encoding a cancelled prefix.
            ids = []
            for index, piece in enumerate(text.split("<|")):
                if index:
                    ids.extend(self._ids("<"))
                    piece = "|" + piece
                ids.extend(self._ids(piece))
            ids.extend(self._ids(END))
        else:
            end = self._ids(END)
            if ids[-len(end) :] != end:
                ids = ids + end
        speech = self.speech
        if speech is not None and not silent:
            speech = Speech(speech)
            speech.tail = ()
        return self._extend(text + END, ids, speech=speech)
