"""Compare all MiMo global attention rows with the native BF16 path."""

from types import SimpleNamespace

import pytest
import torch

from trio_engine.models import mimo_native as mimo

B300 = (
    torch.__version__ == "2.14.0+cu130" and torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)
)


def spec(window=0):
    return SimpleNamespace(dim=192, groups=4, heads=64, value_dim=128, window=window)


@pytest.mark.parametrize(
    "q,n,expected",
    [
        (1, 524288, False),
        (127, 524288, False),
        (513, 524288, False),
        (512, 16383, False),
        (512, 524289, False),
        (160, 524278, True),
        (512, 524118, True),
    ],
)
def test_causal_dispatch(q, n, expected, monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    monkeypatch.delenv("TRIO_REFERENCE_KERNELS", raising=False)
    monkeypatch.setattr(torch, "__version__", "2.14.0+cu130")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    raw = torch.empty((q, 64, 192), device="meta", dtype=torch.bfloat16)
    x = FakeTensor(FakeTensorMode(), raw, torch.device("cuda:0"))
    assert mimo._use_global_prefill(spec(), x, n, None) == expected
    monkeypatch.setenv("TRIO_REFERENCE_KERNELS", "1")
    assert not mimo._use_global_prefill(spec(), x, n, None)


@pytest.mark.skipif(not B300, reason="requires B300")
@pytest.mark.parametrize(
    "q,n",
    [
        (128, 16384),
        (129, 32767),
        (160, 32489),
        (512, 32329),
        (160, 32771),
        (512, 32773),
        (160, 32775),
        (512, 32770),
        (160, 32772),
        (160, 65534),
        (235, 32770),
        (235, 32772),
        (235, 32774),
        (236, 32770),
        (236, 32772),
        (236, 32774),
    ],
)
def test_causal_prefill_matches_bf16(q, n, monkeypatch):
    random = torch.Generator(device="cuda").manual_seed(91)
    x = torch.randn((q, 64, 192), device="cuda", dtype=torch.bfloat16, generator=random)
    kv = torch.randn((n, 1280), device="cuda", dtype=x.dtype, generator=random)
    mask = torch.arange(n, device=x.device)[None, :] > torch.arange(n - q, n, device=x.device)[:, None]
    monkeypatch.setenv("TRIO_REFERENCE_KERNELS", "1")
    ref = mimo._attend(x, kv, spec(), mask, None)
    monkeypatch.delenv("TRIO_REFERENCE_KERNELS")
    assert mimo._use_global_prefill(spec(), x, n, None)
    assert not mimo._use_global_prefill(spec(128), x, n, None)
    assert not mimo._use_global_prefill(spec(), x, n, torch.tensor(0))
    from trio_engine.kernels import mimo_global

    with torch.cuda.device(x.device):
        assert mimo_global._compile(x.device) is not None
    actual = mimo._attend(x, kv, spec(), mask, None)
    assert torch.equal(ref.view(torch.uint8), actual.view(torch.uint8))
    if q in (160, 235, 236, 512):
        # Adversarial cancellation exposes changes in BF16 contraction order.
        x[..., 0] = x[..., 127] = 256.0
        kv[:, :768:192] = 256.0
        kv[:, 127:768:192] = -256.0
        key = kv[:, :768]
        expected = torch.einsum("thrd,khd->hrtk", x.view(q, 4, 16, 192), key.view(-1, 4, 192))
        scores = mimo_global.project(x.view(q, 4, 16, 192), key)
        pad = -n % (8 if n % 2 else 16)
        assert scores.stride(1) == n + pad
        if n % 2 == 0:
            scores = scores.as_strided((64, q, n + pad), scores.stride())[..., pad:]
        assert torch.equal(expected.flatten(0, 1).view(torch.int16), scores.view(torch.int16))
        monkeypatch.setenv("TRIO_REFERENCE_KERNELS", "1")
        ref = mimo._attend(x, kv, spec(), mask, None)
        monkeypatch.delenv("TRIO_REFERENCE_KERNELS")
        actual = mimo._attend(x, kv, spec(), mask, None)
        assert torch.equal(ref.view(torch.uint8), actual.view(torch.uint8))


@pytest.mark.parametrize(
    "q,k,padding",
    [
        (235, 32770, 14),
        (236, 32772, 12),
        (235, 32773, 0),
        (236, 32775, 0),
        (236, 32776, 0),
        (235, 31998, 0),
        (234, 32770, 0),
        (237, 32770, 0),
    ],
)
def test_preview_pitch(q, k, padding):
    from trio_engine.kernels import mimo_global

    x = torch.empty((q, 4, 16, 192), device="meta", dtype=torch.bfloat16)
    key = x.new_empty((k, 1280))[:, :768]
    scores = mimo_global.project(x, key)
    assert scores.shape == (64, q, k)
    assert scores.stride(1) == k + padding


def test_reference_fallback_when_nvrtc_is_missing(monkeypatch):
    from trio_engine.kernels import mimo_global

    x = torch.randn((2, 64, 192), dtype=torch.bfloat16)
    kv = torch.randn((8, 1280), dtype=x.dtype)
    mask = torch.arange(len(kv))[None, :] > torch.arange(len(kv) - len(x), len(kv))[:, None]
    ref = mimo._attend(x, kv, spec(), mask, None)
    monkeypatch.setattr(mimo, "_use_global_prefill", lambda *_: True)
    monkeypatch.setattr(mimo_global, "available", lambda _: False)
    monkeypatch.setattr(mimo_global, "project", lambda *_: pytest.fail("allocated scores twice"))
    assert torch.equal(ref, mimo._attend(x, kv, spec(), mask, None))


@pytest.mark.skipif(not B300, reason="requires B300")
def test_normalization_rounding():
    from trio_engine.kernels.mimo_global import normalize

    widths = [
        16384,
        16385,
        16386,
        16387,
        17407,
        17408,
        17409,
        18432,
        19457,
        20479,
        20480,
        20500,
        32329,
        32489,
        163670,
        163830,
        471689,
        471849,
        524118,
        524278,
        524287,
        524288,
    ]
    generator = torch.Generator(device="cuda").manual_seed(831)
    for scale in (0, 14, 80, 2000):
        for i, width in enumerate(widths):
            rows = (1, 7, 13, 16, 33)[i % 5]
            scores = torch.randn((4, rows, width), device="cuda", dtype=torch.bfloat16, generator=generator)
            scores.mul_(scale)
            if scale == 80:
                scores[:, ::2, 3::8] = -torch.inf
            scaled = scores * (192**-0.5)
            scaled[:, :, -rows:].masked_fill_(
                torch.ones((rows, rows), dtype=torch.bool, device=scores.device).triu_(1), -torch.inf
            )
            expected = scaled.softmax(-1, dtype=torch.float32).to(scores)
            assert normalize(scores) is scores
            assert torch.equal(scores.view(torch.int16), expected.view(torch.int16)), (width, rows, scale)


@pytest.mark.skipif(not B300, reason="requires B300")
@pytest.mark.parametrize("rows,width", [(255, 16384), (256, 16385), (257, 16386), (511, 16387), (512, 17407)])
def test_causal_tail_crosses_thread_block(rows, width):
    from trio_engine.kernels.mimo_global import normalize

    generator = torch.Generator(device="cuda").manual_seed(2718)
    scores = torch.randn((1, rows, width), generator=generator, device="cuda", dtype=torch.bfloat16)
    scores[:, :, -1] = 256.0
    scaled = scores * (192**-0.5)
    future = torch.ones((rows, rows), dtype=torch.bool, device="cuda").triu_(1)
    scaled[:, :, -rows:].masked_fill_(future, -torch.inf)
    expected = scaled.softmax(-1, dtype=torch.float32).to(scores)
    assert normalize(scores) is scores
    assert torch.equal(scores.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("q", [128, 160, 161, 162, 163, 295, 510, 512])
@pytest.mark.parametrize("n", [31999, 32000, 32001, 32002])
def test_tail_alignment_is_experimental(q, n):
    from trio_engine.kernels import mimo_global

    x = torch.empty((q, 4, 16, 192), device="meta", dtype=torch.bfloat16)
    k = x.new_empty((n, 1280))[:, :768]
    pitch = n + (-n % (8 if n % 2 else 16) if n >= 32000 and n % 8 else 0)
    assert mimo_global.project(x, k).stride(1) == (pitch if q in (160, 512) else n)
    assert mimo_global._project(x, k, align=True).stride(1) == pitch


@pytest.mark.skipif(not B300, reason="requires B300")
@pytest.mark.parametrize("q,n", [(161, 32001), (162, 32003), (163, 32005), (292, 32002), (292, 32063)])
def test_aligned_tail(q, n, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from mimo_global_tail_bench import layer

    run = layer(q, n)
    run(False)
    run(True)


@pytest.fixture
def growth(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import mimo_global_growth

    return mimo_global_growth


@pytest.mark.parametrize(
    "total,turns,chunks",
    [
        (471859, 657, 1241),
        (524288, 729, 1378),
        (471624, 657, 1240),
        (471916, 658, 1241),
        (521596, 728, 1372),
        (522870, 729, 1375),
    ],
)
def test_live_sequence(growth, total, turns, chunks):
    rows = list(growth.replay(total))
    assert len(rows) == turns and sum(1 + r.full for r in rows) == chunks
    tails = [291, 294, 302, 305, 213, 89, 336, 249]
    assert [r.q for r in rows[-8:]] == [tails[(t - 2) % 8] for t in range(turns - 7, turns + 1)]
    assert rows[-1].k + rows[-1].samples == total

    def request(model, pages, state, start, tokens):
        return SimpleNamespace(start=start, tokens=tokens, sample=True)

    model = SimpleNamespace(cfg=SimpleNamespace(eos=(151645,)))
    steps = list(growth.steps(SimpleNamespace(request=request), model, [], [], rows[-8:]))
    assert len(steps) == 46 and sum(s.sample for s in steps) == 39
    assert sum(s.tokens[0] == 151645 for s in steps) == 8
    assert [s.start + len(s.tokens) for s in steps if s.sample] == [
        r.k + offset for r in rows[-8:] for offset in range(r.samples)
    ]
    assert all(a.start + len(a.tokens) == b.start for a, b in zip(steps, steps[1:]))
    assert steps[-1].start + 1 == total - 1


def test_unpadded_growth_keeps_one_prefix(growth):
    rows = list(growth.replay(522870))
    assert rows[1].append == 290
    for end, turn in [(471624, 657), (471916, 658), (521596, 728), (522870, 729)]:
        assert list(growth.replay(end)) == rows[:turn]
        issued = list(growth.shapes(rows[turn - 8 : turn]))
        assert len(issued) == 14 and sum(q == 512 and k % 2 for q, k in issued) == 6
    assert (294, 517761) in issued
    assert rows[-2].cap == 2048 and rows[-1].cap == 1420
    assert rows[-1].k + 2048 > 524288


@pytest.mark.parametrize("total", [471859, 524288, 522870])
@pytest.mark.parametrize("arms", ["AH", "AK", "AKP"])
def test_ordered_sampling_metadata(growth, total, arms, capsys):
    import itertools
    import json

    for case in ("session", (294, 517761)):
        growth.measure(831, total, case, arms, lambda arm: (0, 0))
        records = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
        order = [r["arm"] for r in records]
        if arms == "AKP":
            reps = [tuple(r["arm"] for r in batch) for _, batch in itertools.groupby(records, key=lambda r: r["rep"])]
            assert sorted(reps) == sorted(itertools.permutations(arms))
        else:
            assert "".join(order) == (arms + arms[::-1]) * 2 + arms
        for r in records:
            if total == 522870:
                assert (r["fixture"], r["baseline"], r["last_turn"], r["last_cap"]) == ("unpadded", "A", 729, 1420)
                assert r["sampling"] == ("scripted" if case == "session" else "none")
            else:
                assert set(r) == {"seed", "total", "case", "rep", "arm", "ms", "peak"}


@pytest.mark.parametrize("n", [513, 514, 520, 527])
def test_temporal_tile_hides_future_keys(growth, n):
    pitch = n + (-n % (8 if n % 2 else 16) if n % 8 else 0)
    lead = pitch - n if n % 2 == 0 else 0
    storage = torch.full((2, 288, pitch), torch.nan, dtype=torch.bfloat16)
    growth.mask_first_tile(storage[..., :n])
    logical = storage[..., lead : lead + n]
    cols = torch.arange(n)
    logical.masked_fill_(cols > torch.arange(n - 288, n)[:, None], -torch.inf)
    expected = cols > torch.arange(n - 512, n - 224)[:, None]
    assert torch.equal(torch.isneginf(logical), expected.expand_as(logical))
    assert storage.isnan().sum() == 2 * ((~expected).sum() + 288 * (pitch - n))


@pytest.mark.parametrize(
    "total,widths",
    [(471859, [470247]), (524288, [520301, 521027, 521539, 522051, 523525, 524037])],
)
def test_fused_pv_uses_issued_odd_chunks(growth, total, widths):
    import mimo_global_fused as trial

    rows = list(growth.replay(total))[-8:]
    assert list(trial.shapes(rows)) == [(512, k) for k in widths]
    assert "stats[2*blockIdx.x+1] = sum;" in trial.source()


@pytest.mark.skipif(not B300, reason="requires B300")
@pytest.mark.parametrize("q,n", [(160, 32001), (512, 32007), (512, 32031), (512, 32033)])
def test_fused_pv_matches_probabilities_and_output(growth, q, n):
    import mimo_global_fused as trial

    run = trial.layer(q, n, bk32=q == 512)
    run("A")
    run("E")
    if q == 512:
        run("G")


@pytest.mark.parametrize("q,n", [(512, 550), (512, 551), (305, 543), (336, 516)])
def test_causal_block_maxima(growth, q, n):
    import mimo_global_max as trial

    pitch = n + (-n % (8 if n % 2 else 16) if q == 512 else 0)
    storage = torch.full((2, q, pitch), 4096, dtype=torch.bfloat16)
    lead = pitch - n if n % 2 == 0 else 0
    logical = storage[..., lead : lead + n]
    logical.fill_(-1536)
    logical[..., -1] = torch.nan
    future = torch.arange(n) > torch.arange(n - q, n)[:, None]
    logical.masked_fill_(future, 32768)
    scores = trial.logical(storage[..., :n])
    assert scores.data_ptr() == logical.data_ptr()
    tiles = torch.arange(0, n, 128)
    visible = torch.arange(n - q, n)[:, None] >= tiles
    part = torch.where(visible, -1536, -torch.inf).bfloat16().repeat(2, 1)
    trial.check_max(scores, part)
    part[0, -1] = 0
    with pytest.raises(AssertionError):
        trial.check_max(scores, part)


@pytest.mark.skipif(not B300, reason="requires B300")
@pytest.mark.parametrize("q,n", [(512, 32006), (512, 32007), (305, 32015), (336, 32004)])
def test_qk_block_max_matches_native(growth, q, n):
    import mimo_global_max as trial

    run = trial.layer(q, n)
    run("A")
    run("F")


@pytest.mark.parametrize("total", [471859, 524288])
def test_block_maxima_match_native_pitch_on_live_shapes(growth, total):
    import mimo_global_max as trial

    rows = list(growth.replay(total))[-8:]
    shapes = list(growth.shapes(rows))
    assert len(shapes) == 14 and sum(q == 512 for q, _ in shapes) == 7
    for q, n in shapes:
        x = torch.empty((q, 13568), dtype=torch.bfloat16, device="meta")[:, :12288].view(q, 4, 16, 192)
        k = x.new_empty((n, 1280))[:, :768]
        raw = trial.op.project(x, k)
        scores = trial.logical(raw)
        pad = -n % (8 if n % 2 else 16) if q == 512 and n % 8 else 0
        assert scores.shape == (64, q, n)
        assert scores.stride() == (q * (n + pad), n + pad, 1)
        assert scores.storage_offset() == (0 if n % 2 else pad)


@pytest.mark.parametrize("total", [471859, 524288, 471624, 471916, 521596, 522870])
def test_ordered_launches_cover_live_rows(growth, total, monkeypatch):
    import sys
    from unittest.mock import MagicMock

    import mimo_global_max as trial

    kernels = SimpleNamespace(_stats=MagicMock(), _finish=MagicMock(), _output=MagicMock())
    monkeypatch.setitem(sys.modules, "mimo_global_ordered", kernels)
    rows = list(growth.replay(total))[-8:]
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda x: x.is_meta))
    with torch.device("meta"):
        for q, n in growth.shapes(rows):
            x = torch.empty((q, 13568), dtype=torch.bfloat16)[:, :12288].view(q, 4, 16, 192)
            k, v = x.new_empty((n, 1280)).split((768, 512), -1)
            assert trial.ordered(x, k, v).shape == (q, 8192)
            (grid,) = kernels._stats.__getitem__.call_args.args
            args = kernels._stats.__getitem__.return_value.call_args.args
            m, groups, odd, block = args[6:10]
            assert m == 16 * q and odd == bool(n % 2)
            assert grid[1:] == (32, 4) and args[2].shape == (64 * q, 32)
            # Every query in a program must share the logical alignment of its first row.
            mapped = set()
            for p in range(grid[0]):
                for j in range(block):
                    row = (p // groups * block + j) * groups + p % groups
                    if row < m:
                        assert row * n % 4 == (p % groups) * n % 4 and row not in mapped
                        mapped.add(row)
            assert len(mapped) == m
            assert kernels._output.__getitem__.call_args.args == (((m + block - 1) // block, 4),)
        with pytest.raises(AssertionError):
            trial.ordered(x[:89], k, v)
    assert kernels._stats.__getitem__.call_count == kernels._finish.__getitem__.call_count == 28
    assert kernels._output.__getitem__.call_count == 14


def test_ordered_rounding_probe(growth):
    import mimo_global_max as trial

    x = torch.zeros((1, 4, 16, 192), dtype=torch.bfloat16)
    k = x.new_zeros((9 * 4096, 385))
    trial.probe_rounding(x, k[:-1])
    assert not x.count_nonzero() and not k[:, 384].count_nonzero()
    trial.probe_rounding(x, k)
    assert x.count_nonzero() == 1 and x[0, 2, 0, 0] == 1
    lane = k[:, 384].view(9, 4096)
    assert lane[0, :2].tolist() == [-1160, -1240]
    assert lane[8, :4].tolist() == [-187, -143, -186, -2048]
    assert lane[0, 1024:1027].tolist() == [-87, -138, -186]
    assert lane[0, 2048] == 0 and (lane != -2048).sum() == 39


@pytest.mark.skipif(not B300, reason="requires B300")
@pytest.mark.parametrize(
    "q,n", [(512, 32008), (512, 32007), (512, 32006), (294, 32001), (305, 32015), (336, 32004), (128, 40961)]
)
def test_ordered_recompute_matches_native(growth, q, n):
    import mimo_global_max as trial

    run = trial.layer(q, n, stream=True)
    run("A")
    run("H")


@pytest.mark.parametrize("total", [471859, 524288, 471624, 471916, 521596, 522870])
@pytest.mark.parametrize("pack", [False, True])
def test_k8_statistics_only_on_odd_widths(growth, total, pack, monkeypatch):
    import sys
    from unittest.mock import MagicMock

    import mimo_global_max as trial

    kernels = SimpleNamespace(_finish=MagicMock(), _output=MagicMock(), _stats=MagicMock())
    kernels._output.arg_names = ["PACKED"]
    output = kernels._output.__getitem__.return_value
    output.return_value.src.constants = {(0,): pack}
    monkeypatch.setitem(sys.modules, "mimo_global_ordered", kernels)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda x: x.is_meta))
    monkeypatch.setattr(torch.Tensor, "data_ptr", lambda x: x.storage_offset() * x.element_size())
    calls, launches = [], []

    def record(name):
        def launch(*, grid, block, args):
            tx, k, part, mx, q, n = args
            assert grid == (4 * ((q + 31) // 32), 32, 4) and block == (128, 1, 1)
            assert tx.is_contiguous() and tx.shape == (4, 16, q, 192)
            assert k.stride() == (1280, 1) and len(k) == n
            assert part.shape == (64 * q, 32) and mx.shape == (64 * q,)
            calls.append((name, q, n))

        return launch

    monkeypatch.setattr(trial, "k8_stats", lambda device: {name: record(name) for name in ("peak", "denom")})
    rows = list(growth.replay(total))[-8:]
    expected = []
    with torch.device("meta"):
        for q, n in growth.shapes(rows):
            x = torch.empty((q, 13568), dtype=torch.bfloat16)[:, :12288].view(q, 4, 16, 192)
            k, v = x.new_empty((n, 1280)).split((768, 512), -1)
            if n % 2:
                assert trial.ordered(x, k, v, k8=True, pack=pack, launches=launches).shape == (q, 8192)
                assert output.call_args.kwargs["PACKED"] is pack
                expected.append((q, n))
                shifted = x.new_empty((n, 1280))[:, 1:769]
                with pytest.raises(AssertionError):
                    trial.ordered(x, shifted, v, k8=True, pack=pack)
            else:
                with pytest.raises(AssertionError):
                    trial.ordered(x, k, v, k8=True, pack=pack)
    assert launches == [(q, n, pack) for q, n in expected] and expected
    assert calls == [(name, q, n) for q, n in expected for name in ("peak", "denom")]
    kernels._stats.__getitem__.assert_not_called()
    assert kernels._finish.__getitem__.call_count == 2 * len(expected)
    assert kernels._output.__getitem__.call_count == len(expected)
    with torch.device("meta"):
        k, v = x.new_empty((40961, 1280)).split((768, 512), -1)
        with pytest.raises(AssertionError):
            trial.ordered(x, k, v, pack=True)
        with pytest.raises(AssertionError):
            trial.ordered(x, k[:31999], v[:31999], k8=True, pack=pack)
        # A stale specialization would silently benchmark the wrong loop with identical values.
        output.return_value.src.constants = {(0,): not pack}
        with pytest.raises(AssertionError):
            trial.ordered(x, k, v, k8=True, pack=pack)


@pytest.mark.skipif(not B300, reason="requires B300")
def test_k8_stats_match_native(growth):
    import mimo_global_max as trial

    run = trial.layer(128, 40961, stream=True, k8=True, pack=True)
    run("A")
    run("K")
    run("P")


@pytest.mark.parametrize("q", [513, 747, 748, 1024])
def test_bounded_preview_tiles_only_scores(q):
    # Nontrivial cached prefix and odd K, small enough to exercise every row on CPU.
    s = SimpleNamespace(dim=4, groups=1, heads=1, value_dim=2, window=0)
    n = q + 27
    x = torch.randn((q, 1, 4))
    kv = torch.randn((n, 6))
    mask = torch.arange(n)[None, :] > torch.arange(n - q, n)[:, None]
    actual = mimo._attend(x, kv, s, mask, None, bounded=True)
    expected = mimo._attend(x, kv, s, mask, None)
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not B300, reason="requires B300")
@pytest.mark.parametrize("q,n", [(513, 16384), (747, 29612), (748, 30370), (1024, 32767)])
def test_online_causal_suffix(q, n, monkeypatch):
    from trio_engine.kernels import mimo_online

    # Four keys mark the previous frame and three positions within this frame.
    # Unmarked keys contribute to the denominator but have zero values.
    x = torch.zeros((q, 13568), device="cuda", dtype=torch.bfloat16)[:, :12288].view(q, 64, 192)
    kv = x.new_zeros((n, 1280))
    amp = torch.arange(64, device=x.device) % 4 + 1
    x[..., 0] = amp
    groups = torch.arange(4, device=x.device) + 1
    markers = (n - q - 1, n - q, n - q + q // 2, n - 1)
    strengths = (144.0, 152.0, 176.0, 240.0)
    for i, (pos, value) in enumerate(zip(markers, strengths)):
        kv[pos, :768].view(4, 192)[:, 0] = value
        kv[pos, 768:].view(4, 128)[:, i] = groups
    count = torch.arange(n - q + 1, n + 1, device=x.device)[:, None, None]
    visible = count > torch.tensor(markers, device=x.device)
    other = count - visible.sum(-1, keepdim=True)
    dots = amp[:, None] * torch.tensor(strengths, device=x.device) / (192**0.5)
    logits = dots.masked_fill(~visible, -torch.inf)
    p = torch.cat((logits, other.log().expand(q, 64, 1)), -1).softmax(-1)
    expected = p[..., :4] * groups.repeat_interleave(16)[None, :, None]
    mask = torch.arange(n, device=x.device)[None, :] >= count[..., 0]
    calls = []
    kernel = mimo_online.online

    def observe(rows, cache):
        calls.append((len(rows), len(cache)))
        return kernel(rows, cache)

    monkeypatch.setattr(mimo_online, "online", observe)
    monkeypatch.setenv("TRIO_MIMO_ONLINE_PREFILL", "1")
    y = mimo._attend(x, kv, spec(), mask, None, bounded=True).view(q, 64, 128).float()
    assert calls == [(q, n)]
    torch.testing.assert_close(y[..., :4], expected, atol=0.003, rtol=0.012)
    assert not torch.count_nonzero(y[..., 4:])
    assert not torch.count_nonzero(y[..., :4].masked_select(~visible))


@pytest.mark.skipif(not B300, reason="requires B300")
@pytest.mark.parametrize("q", [513, 747, 748, 1024])
def test_online_ring_snapshot(q):
    from trio_engine.kernels.mimo_online import sliding

    # A complete ring followed by an unaligned initial write and several wraps.
    start = 301
    batch = SimpleNamespace(input_ids=torch.empty(q, device="cuda"))
    rows = list(mimo._rows(batch, [start + q], [0, q], 1, 4, 128, compact=True))
    x = torch.zeros(q, 14848, device="cuda", dtype=torch.bfloat16)
    query = x[:, :12288].view(q, 64, 192)
    current = x[:, 12288:]
    ring = x.new_zeros((128, 2560))
    # Every visible key contributes 1/129, including the zero-valued sink.
    # A pulse at position 96 must disappear exactly at position 224.
    current[96, 1536:] = 128
    current[-1, 1536:] = 64
    y = sliding(query, current, ring, rows, x.new_zeros(64))
    expected = torch.zeros_like(y)
    expected[96:224] = 128 / 129
    expected[-1] = 64 / 129
    torch.testing.assert_close(y, expected, atol=0.005, rtol=0)
    index = torch.arange(start + q - 128, start + q, device=x.device) % 128
    assert torch.equal(ring[index], current[-128:])


@pytest.mark.parametrize(
    "value,enabled", [("0", False), ("unknown", False), ("1", True), ("fold4", True), ("fold4-b3", True)]
)
def test_online_mode(monkeypatch, value, enabled):
    monkeypatch.setenv("TRIO_MIMO_ONLINE_PREFILL", value)
    assert mimo._online_prefill() is enabled


@pytest.mark.skipif(not B300, reason="requires B300")
@pytest.mark.parametrize("q,past", [(513, 65536), (747, 65537), (768, 131072), (769, 131073), (1024, 523264)])
def test_folded_prefix_and_causal_boundary(monkeypatch, q, past):
    from trio_engine.kernels import mimo_folded, mimo_online

    if torch.backends.cudnn.version() != 92400:
        pytest.skip("requires cuDNN 9.24.0")
    monkeypatch.setenv("TRIO_MIMO_ONLINE_PREFILL", "fold4")
    original = mimo_folded.folded
    calls = []

    def observe(query, cache):
        calls.append(len(cache))
        return original(query, cache)

    monkeypatch.setattr(mimo_folded, "folded", observe)
    torch.manual_seed(993)
    n = q + past
    query = torch.randn(q, 13568, device="cuda", dtype=torch.bfloat16)[:, :12288].view(q, 64, 192)
    kv = torch.randn(n, 1280, device="cuda", dtype=torch.bfloat16)
    y = mimo_online.online(query, kv)
    assert calls == ([n] if past > 65536 else [])
    assert y.is_contiguous() and y.shape == (q, 8192) and torch.isfinite(y).all()
    at = torch.tensor([0, q // 2, q - 1], device=query.device)
    for group in range(4):
        heads = slice(group * 16, (group + 1) * 16)
        x = query[at, heads].float()
        k = kv[:, group * 192 : (group + 1) * 192].float()
        v = kv[:, 768 + group * 128 : 896 + group * 128].float()
        scores = x @ k.T / 192**0.5
        scores.masked_fill_(torch.arange(n, device=x.device) > past + at[:, None, None], -torch.inf)
        ref = scores.softmax(-1) @ v
        actual = y.view(q, 64, 128)[at, heads].float()
        assert torch.linalg.vector_norm(actual - ref) < 0.01 * torch.linalg.vector_norm(ref)
    kv[-1, :768].zero_()
    kv[-1, 768:] = 1024
    changed = mimo_online.online(query, kv)
    assert torch.equal(y[:-1].view(torch.uint8), changed[:-1].view(torch.uint8))
    assert not torch.equal(y[-1], changed[-1])


@pytest.mark.skipif(not B300, reason="requires B300")
@pytest.mark.parametrize("q,past", [(748, 196608), (768, 196609), (769, 196609), (747, 520385), (748, 521142)])
def test_folded_history_batch(monkeypatch, q, past):
    from trio_engine.kernels import mimo_online

    if not torch.backends.cudnn.enabled or torch.backends.cudnn.version() != 92400:
        pytest.skip("requires cuDNN 9.24.0")
    torch.manual_seed(713)
    query = torch.randn(q, 13568, device="cuda", dtype=torch.bfloat16)[:, :12288].view(q, 64, 192)
    kv = torch.randn(q + past, 1280, device="cuda", dtype=torch.bfloat16)
    monkeypatch.setenv("TRIO_MIMO_ONLINE_PREFILL", "fold4")
    reference = mimo_online.online(query, kv)
    calls = []
    dense = torch.ops.aten._scaled_dot_product_cudnn_attention
    op = dense.default

    def observe(x, *args, **kwargs):
        calls.append(len(x))
        return op(x, *args, **kwargs)

    monkeypatch.setattr(dense, "default", observe)
    monkeypatch.setenv("TRIO_MIMO_ONLINE_PREFILL", "fold4-b3")
    y = mimo_online.online(query, kv)
    blocks = (past - 1) // 65536
    assert calls == ([3] * (blocks // 3) + [1] * (blocks % 3) if q <= 768 else [1] * blocks)
    assert torch.equal(y.view(torch.int16), reference.view(torch.int16))
    kv[-1, :768].zero_()
    kv[-1, 768:] = 1024
    changed = mimo_online.online(query, kv)
    assert torch.equal(y[:-1].view(torch.int16), changed[:-1].view(torch.int16))
    assert not torch.equal(y[-1], changed[-1])
