"""Build immutable MiMo history from Live commits, with one encode per new suffix."""

from __future__ import annotations

import json

from .models.mimo_input import ANSWER, AUDIO, END, IMAGE, Prompt, picture_bytes, recording_bytes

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


class LivePrompt:
    def __init__(self, tokenizer, instructions: str, *, prompt=None, objects=None):
        self.tokenizer = tokenizer
        self.objects = objects or {}
        if prompt is None:
            text = "<|im_start|>system\n" + _text(instructions) + END if instructions else ""
            prompt = Prompt(text, (), self._ids(text))
        self.prompt = prompt

    def _ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids if text else []

    def _extend(self, text, ids, items=(), objects=None):
        # Every sealed edge is an atomic template boundary. Do not tokenize
        # old output again: a sampled BPE sequence need not round-trip.
        base = self.prompt
        if len(base.text) + len(text) > 1_000_000:
            raise ValueError("live context exhausted")
        prompt = Prompt(base.text + text, base.items + tuple(items), base.token_ids + ids)
        return LivePrompt(self.tokenizer, "", prompt=prompt, objects=self.objects if objects is None else objects)

    def append(self, items, media, *, generate, history=False):
        chunks, attachments = [], []
        pending = []

        def flush():
            if pending:
                chunks.append(_text("".join(pending)))
                pending.clear()

        objects = self.objects.copy()
        pixels = MAX_LIVE_PIXELS - sum(
            obj.value.width * obj.value.height for _, obj in objects.values() if obj.kind == "image"
        )
        role = None
        for item in items:
            source = item["role"]
            if source not in ("user", "developer", "tool") and not (history and source == "assistant"):
                raise ValueError("invalid Live role")
            current = "assistant" if source == "assistant" else "user"
            if current != role or current == "assistant":
                if role is not None:
                    flush()
                    chunks.append(END)
                chunks.append(ANSWER if current == "assistant" else "<|im_start|>user\n")
                role = current
            for part in item["parts"]:
                kind = part["type"]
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
        return self._extend(text, self._ids(text), attachments, objects)

    def complete(self, text, stats):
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
        return self._extend(text + END, ids)
