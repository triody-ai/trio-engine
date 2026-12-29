"""Recreate the operator-only storage estimate on CPU with real meta operators."""

import csv
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from mimo_global_growth import op, replay, variant
from mimo_global_live_bench import reference
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves


class Peak(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.live = {}
        self.peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.live = {i: row for i, row in self.live.items() if not row[0].expired()}
        for x in tree_leaves(out):
            if isinstance(x, torch.Tensor):
                storage = x.untyped_storage()
                self.live.setdefault(storage._cdata, (StorageWeakRef(storage), storage.nbytes()))
        self.peak = max(self.peak, sum(size for _, size in self.live.values()))
        return out


def norm(x):
    if x.size(2) % 2:
        return x
    return x.as_strided((*x.shape[:2], x.stride(1)), x.stride())


def odd(w, v):
    return w.new_empty((4, 16, w.shape[0] * w.shape[1] // 64, 128))


def measure(q, n, arm):
    with Peak() as stats:
        x = torch.empty(q, 13568, dtype=torch.bfloat16, device="meta")[:, :12288].view(q, 4, 16, 192)
        mask = x.new_empty((q, n), dtype=torch.bool)
        kv = x.new_empty(n, 1280)
        if q < 128:
            reference(x, kv, mask)
        else:
            variant(x, *kv.split((768, 512), -1), arm)
    return stats.peak


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["total", "turn", "q", "k", *(f"{a}_bytes" for a in "ABCD")])
    with (
        patch.object(op, "normalize", norm),
        patch.dict(sys.modules, {"trio_engine.kernels.mimo_odd_pv": SimpleNamespace(odd_pv=odd)}),
    ):
        for total in (471859, 524288):
            for r in list(replay(total))[-8:]:
                chunks = [(512, r.k - r.q - 512 * j) for j in reversed(range(r.full))]
                for q, k in [*chunks, (r.q, r.k)]:
                    writer.writerow([total, r.turn, q, k, *(measure(q, k, a) for a in "ABCD")])
