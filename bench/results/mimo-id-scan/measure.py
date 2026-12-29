"""Offline CPU replay of the five growth shapes. Run from the repository root."""

from collections import OrderedDict, deque
from statistics import median
from types import SimpleNamespace

import torch

from trio_engine.mimo_live import NativeExecutor, ProjectedMiMo, Turn


def measure(length, images, fresh):
    model = ProjectedMiMo.__new__(ProjectedMiMo)
    model.c = {"vocab_size": 152576, "hidden_size": 8}
    model.pads = {151655: "image", 151669: "audio"}
    model.device, model.dtype = "cpu", torch.float32
    model.encode = lambda kind, value: torch.empty(672, 8)
    model.capacity, model.max_items = 524288, 1024
    model.next_id, model.size = model.c["vocab_size"], 0
    model.media, model.identities = OrderedDict(), OrderedDict()
    worker = NativeExecutor.__new__(NativeExecutor)
    worker.model, worker.encoder = model, SimpleNamespace()
    worker.context, worker.buffer, worker.batch = 524288, 16384, 1024
    worker.owner, worker.sid, worker.events = "live", 1, deque()
    worker.engine = SimpleNamespace(inject=lambda *args, **kwargs: None)

    ids = [6600, 907, 33, 4050, 8190, 81, 16411, 4097] * (length // 8 + 1)
    del ids[length:]
    for i in range(images):
        ids[(i + 1) * length // images - 8] = 151655
    keys = [str(i % 5) for i in range(images)]
    last = ids[-76:]
    del ids[-76:]
    worker.tokens = model.project(ids, {"image": keys[:-1]}, {"image": keys[:-1]}, Turn(), worker.context)
    worker.pending = 1
    cached = len(worker.tokens) - worker.pending
    model.media.clear()
    model.size = 0
    ids.extend(last)
    if fresh:
        ids = list(map(int, map(str, ids)))
    turn = Turn()
    worker._open(turn, ids, {"image": keys}, {"image": keys}, 32, worker.owner)
    assert turn.stats["cached_tokens"] == cached
    assert turn.stats["prompt_tokens"] == cached + 748
    assert turn.stats["encoded_positions"] == 672
    return (turn.first_step - turn.submitted) * 1000


if __name__ == "__main__":
    for i, length in enumerate((29289, 58702, 120883, 248600, 507389), 1):
        for fresh in (False, True):
            samples = [measure(length, 5 * i, fresh) for _ in range(10)][1:]
            print(length, "reboxed" if fresh else "shared", min(samples), median(samples), max(samples))
