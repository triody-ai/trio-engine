"""Check CUDA Graph timings and instruction bytes for unchanged projection sizes."""

import json
import struct
from functools import partial
from pathlib import Path

import torch
from mimo_moe_bench import inputs, layer, load
from mimo_prefill_bench import bench, capture

from trio_engine.kernels.mimo_moe import grouped


def instructions(fn):
    # Triton embeds line tables in the cubin. Compare executable sections only.
    codes = set()
    for device in fn.__globals__["_project"].device_caches.values():
        for entry in device[0].values():
            binary = entry.asm["cubin"]
            assert binary[:6] == b"\x7fELF\x02\x01"
            start = struct.unpack_from("<Q", binary, 40)[0]
            size, count = struct.unpack_from("<HH", binary, 58)
            for section in range(count):
                offset = start + size * section
                flags = struct.unpack_from("<Q", binary, offset + 8)[0]
                if flags & 4:  # SHF_EXECINSTR
                    addr, length = struct.unpack_from("<QQ", binary, offset + 24)
                    codes.add(binary[addr : addr + length])
    assert len(codes) >= 2
    return codes


def repeated(op):
    for _ in range(5):
        op()


@torch.inference_mode()
def main():
    ops = {"previous": load(Path("baseline.py")), "candidate": grouped}
    for seed in (831, 1729):
        torch.manual_seed(seed)
        weights = layer()
        for q in (2049, 2486, 4096, 945):
            args = inputs(q, False, weights)
            calls = {k: partial(fn, *args) for k, fn in ops.items()}
            assert torch.equal(calls["previous"](), calls["candidate"]())
            if seed == 831 and q in (2049, 945):
                old, new = (instructions(fn) for fn in ops.values())
                print("CUBIN", q, len(old), len(new), sorted(map(len, old & new)), old == new, flush=True)
            graph = {k: partial(repeated, capture(fn)) for k, fn in calls.items()}
            for op in graph.values():
                for _ in range(10):
                    op()
            torch.cuda.synchronize()
            eager = bench(calls, 61)
            result = bench(graph, 41, divide=5)
            print(json.dumps(dict(rows=q, seed=seed, eager=eager, graph=result)), flush=True)
            del graph, calls, args, op
        del weights


if __name__ == "__main__":
    main()
