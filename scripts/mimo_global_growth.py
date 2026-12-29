"""Replay the final eight turns of a growing synthetic MiMo session on B300."""

import argparse
import gc
import json
import time
from typing import NamedTuple
from unittest.mock import patch

import torch
from mimo_global_live_bench import SPEC
from mimo_global_tail_bench import combine, exact
from torch.nn.functional import pad

from trio_engine.kernels import mimo_global as op
from trio_engine.models import mimo_native as native

EOS = 151645
# (turns, extra positions in turn two). The last unpadded turn clips its cap to 1420.
PADDED = {471859: (657, 235), 524288: (729, 1418)}
UNPADDED = {471624: (657, 0), 471916: (658, 0), 521596: (728, 0), 522870: (729, 0)}


class Row(NamedTuple):
    turn: int
    q: int
    k: int
    full: int
    pending: int
    append: int
    samples: int
    media: int
    cap: int


def replay(total):
    turns, extra = (PADDED | UNPADDED)[total]
    prior = 0
    for t in range(1, turns + 1):
        i = (t - 2) % 8
        pending = int(t > 1)
        append = 4714 if t == 1 else (290, 293, 301, 304, 724, 1624, 847, 1272)[i] + (extra if t == 2 else 0)
        media = 674 if t == 1 else (4, 5, 7, 7, 672, 1344, 672, 1134)[i]
        samples = 25 if t > 1 and i == 5 else 2
        k = prior + append
        cap = min(2048 if t > 1 and i >= 6 else 1024, 524288 - k)
        assert samples <= cap
        full, tail = divmod(append + pending - 1, 512)
        yield Row(t, tail + 1, k, full, pending, append, samples, media, cap)
        prior = k + samples
    assert prior == total


def steps(bench, model, pages, state, rows):
    assert EOS in model.cfg.eos
    for row in rows:
        # The previous forced EOS has not been written to KV yet.
        start = row.k - row.append - row.pending
        ids = [EOS] * row.pending + list(range(1024, 1024 + row.append))
        for i in range(0, len(ids), 512):
            req = bench.request(model, pages, state, start + i, ids[i : i + 512])
            req.sample = i + len(req.tokens) == len(ids)
            yield req
        for j in range(row.samples - 1):
            yield bench.request(model, pages, state, row.k + j, [2048 + j])


def mask_first_tile(s):
    # NVRTC masks 287-i future keys. Hide the preceding 224 in row i as well.
    h, t, n = s.shape
    pitch = s.stride(1)
    lead = pitch - n if n % 2 == 0 else 0
    s.as_strided((h, t, 224), (t * pitch, pitch + 1, 1), lead + n - 511).fill_(-torch.inf)


def tiled(x, k, v, arm):
    """Two independent row tiles per KV group, same logical K and padded pitch."""
    n = len(k)
    assert len(x) == 512 and arm in ("C", "D")
    if n % 2:
        k = pad(k, (0, 0, 0, -n % 8))
        x = pad(x.unflatten(-1, (24, 8)), (0, 8)).flatten(-2)
        k = pad(k.view(-1, 4, 24, 8), (0, 8)).flatten(-2)
    elif n % 8:
        k = pad(k, (0, 0, -n % 16, 0))
        f = n % 64
        v = torch.cat((v[:f], v.new_zeros((-n % 16, 512)), v[f:]))
    pitch = len(k)
    keys = k.view(pitch, 4, -1).permute(1, 2, 0)
    if arm == "C":
        tiles = [(slice(0, 8), slice(None)), (slice(8, 16), slice(None))]
        x = x.permute(1, 2, 0, 3).contiguous()
        rows = 8 * 512
    else:
        tiles = [(slice(None), slice(0, 288)), (slice(None), slice(288, 512))]
        x = x.permute(1, 2, 0, 3)
        rows = 16 * 288
    scratch = x.new_empty(4 * rows, pitch)
    out = x.new_empty(4, 16, 512, 128)
    for heads, times in tiles:
        a = x[:, heads, times]
        _, h, t, d = a.shape
        block = scratch[: 4 * h * t].view(4, h * t, pitch)
        torch.bmm(a.reshape(4, h * t, d), keys, out=block)
        s = block.view(4 * h, t, pitch)[..., :n]
        if t == 288:
            mask_first_tile(s)
        w = op.normalize(s)
        assert w is not None
        if n % 2:
            from trio_engine.kernels.mimo_odd_pv import odd_pv

            assert v.stride() == (1280, 1)
            y = odd_pv(w, v)
        else:
            y = torch.bmm(w.view(4, h * t, pitch), v.view(pitch, 4, 128).transpose(0, 1))
        out[:, heads, times].copy_(y.view(4, h, t, 128))
        del y
    return out.permute(2, 0, 1, 3).reshape(512, -1)


def variant(x, k, v, arm):
    if len(x) == 512 and arm in ("C", "D"):
        return tiled(x, k, v, arm)
    if arm != "A" and len(x) != 512 and len(k) % 8:
        return combine(op.normalize(op._project(x, k, align=True)), v)
    return op.combine(op.normalize(op.project(x, k)), v)


def shapes(rows):
    for row in rows:
        widths = [(512, row.k - row.q - 512 * j) for j in reversed(range(row.full))]
        if row.q >= 128:
            widths.append((row.q, row.k))
        yield from widths


def layers(rows):
    for q, n in shapes(rows):
        arms = "ACD" if q == 512 else "AB"
        yield (q, n), arms, layer(q, n, arms)


def layer(q, n, arms):
    x = torch.randn((q, 13568), device="cuda", dtype=torch.bfloat16)[:, :12288].view(q, 4, 16, 192)
    assert native._use_global_prefill(SPEC, x, n, None)
    k, v = x.new_empty((n, 1280)).normal_().split((768, 512), -1)
    x[0] = 0
    x[-1] *= 80
    k[-1] = torch.nan  # Future QK values must not leak into earlier rows.
    expected = variant(x, k, v, "A")
    assert torch.isfinite(expected[:-1]).all()
    for arm in arms[1:]:
        exact(expected, variant(x, k, v, arm))
    k[-1].normal_()
    x.normal_()
    expected = variant(x, k, v, "A")
    assert torch.isfinite(expected).all()

    def run(arm):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        got = variant(x, k, v, arm)
        stop.record()
        stop.synchronize()
        peak = torch.cuda.max_memory_allocated() - before
        exact(expected, got)
        return start.elapsed_time(stop), peak

    return run


def session(bench, model, pages, state, rows, *, fused=None):
    requests = list(steps(bench, model, pages, state, rows))
    rings = [model.local[divmod(i, model.local.shape[1])] for i in state]
    saved = [r.normal_(std=0.6).clone() for r in rings]
    attend, sample, normalize = native._attend, native.sample, op.normalize
    expected = None

    def run(arm):
        nonlocal expected
        hits = [0, 0, 0]
        normalized = 0
        replaced = []
        logits = []

        def attention(x, kv, spec, mask, sink, **kwargs):
            if len(x) > 1 and not spec.window:
                if len(x) < 128:
                    hits[0] += 1
                else:
                    assert mask is not None and native._use_global_prefill(spec, x, len(kv), sink)
                    hits[1 + int(len(x) == 512)] += 1
                    odd = len(kv) % 2
                    if arm in "FH" or (odd and (arm in "KP" or (arm in "EG" and len(x) == 512))):
                        args = x.view(len(x), 4, 16, 192), *kv.split((768, 512), -1)
                        if arm in "KP":
                            return fused(*args, k8=True, pack=arm == "P", launches=replaced)
                        replaced.append((len(x), len(kv)))
                        return fused(*args, bk=32) if arm == "G" else fused(*args)
                    if arm in "BCD" and (len(x) < 512 or arm != "B"):
                        k, v = kv.split((768, 512), -1)
                        return variant(x.view(len(x), 4, 16, 192), k, v, arm)
            return attend(x, kv, spec, mask, sink, **kwargs)

        def checked_normalize(scores):
            nonlocal normalized
            weights = normalize(scores)
            assert weights is not None
            normalized += 1
            return weights

        def capture(x, sampling):
            logits.append(x)
            return sample(x, sampling)

        for ring, initial in zip(rings, saved, strict=True):
            ring.copy_(initial)
        with (
            patch.object(native, "_attend", attention),
            patch.object(native, "sample", capture),
            patch.object(op, "normalize", checked_normalize),
        ):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            tokens = [model.step([req])[0] for req in requests]
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            peak = torch.cuda.max_memory_allocated()
        assert hits == [9, 63, 63] and len(logits) == 39
        if arm in "EFGHKP":
            issued = [(len(s.tokens), s.start + len(s.tokens)) for s in requests if len(s.tokens) >= 128]
            if arm in "KP":
                issued = [(q, n, arm == "P") for q, n in issued if n % 2]
            if arm in "EG":
                issued = [(q, n) for q, n in issued if q == 512 and n % 2]
            assert replaced == [shape for shape in issued for _ in range(9)] and replaced
        assert normalized + len(replaced) == (189 if arm in "CD" else 126)
        values = torch.stack(logits).flatten(1)
        assert torch.isfinite(values).all() and values.argmax(1).tolist() == [t for t in tokens if t is not None]
        if expected is None:
            assert arm == "A"
            expected = values
        exact(expected, values)
        return elapsed, peak

    return run


def measure(seed, total, case, arms, run):
    meta = {}
    if arms in ("AH", "AK", "AKP") and total in UNPADDED:
        end = list(replay(total))[-1]
        meta = dict(fixture="unpadded", last_turn=end.turn, last_cap=end.cap, baseline="A")
        meta["sampling"] = "scripted" if case == "session" else "none"
    for arm in arms:
        run(arm)
    # Balance position and predecessor over the six permutations in the three-way trial.
    orders = (
        ("AKP", "KPA", "PAK", "PKA", "APK", "KAP")
        if arms == "AKP"
        else (arms[i % len(arms) :] + arms[: i % len(arms)] for i in range(5))
    )
    for rep, order in enumerate(orders):
        for arm in order:
            ms, peak = run(arm)
            row = dict(seed=seed, total=total, case=case, rep=rep, arm=arm, ms=ms, peak=peak)
            print(json.dumps(row | meta), flush=True)


def sweep(seed, path):
    torch.manual_seed(seed)
    if path:
        import mimo_kv_bench as bench

        m = native.MiMo(path, dtype=torch.bfloat16, tokens_per_page=4, compact_kv=True)
        assert len(m.specs) == 48 and m.cfg.max_position >= bench.CAPACITY
        pages, state = bench.allocate(m)
    for total in (471859, 524288):
        rows = list(replay(total))[-8:]
        if path:
            measure(seed, total, "session", "ABCD", session(bench, m, pages, state, rows))
        else:
            for case, arms, run in layers(rows):
                measure(seed, total, case, arms, run)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shapes", type=int, choices=(*PADDED, *UNPADDED), help="emit the full numeric fixture on CPU")
    mode.add_argument("--turn", metavar="MODEL_DIR", help="measure the full eight-turn sequence with #88 compact KV")
    args = parser.parse_args()
    if args.shapes:
        for row in replay(args.shapes):
            print(json.dumps(row._asdict()))
        return
    if not __debug__ or not torch.cuda.is_available() or torch.__version__ != "2.14.0+cu130":
        parser.error("requires B300, PyTorch 2.14.0+cu130 and enabled assertions")
    assert torch.cuda.get_device_capability() == (10, 3) and op.available(torch.device("cuda:0"))
    for seed in (831, 1729):
        sweep(seed, args.turn)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
