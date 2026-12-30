"""Packed MiMo single-token expert regression checks."""

import pytest
import torch

from trio_engine.models import mimo_native as mimo


def bank(count, hidden, middle, device):
    size = hidden * middle // 2
    raw = torch.empty((count, 3, size + size // 16), device=device, dtype=torch.uint8)
    raw[:, :, :size].random_(0, 256)
    raw[:, :, size:].random_(118, 121)
    w = {}
    for expert in range(count):
        for i, proj in enumerate(("gate", "up", "down")):
            rows = hidden if proj == "down" else middle
            prefix = f"model.layers.0.mlp.experts.{expert}.{proj}_proj.weight"
            w[prefix] = raw[expert, i, :size].view(rows, -1)
            w[prefix + "_scale"] = raw[expert, i, size:].view(rows, -1)
    return w


def test_interleaved_views():
    w = bank(5, 64, 128, "cpu")
    name = "model.layers.0.mlp."
    matrices = mimo._expert_views(w, name, 5, 64, 128)
    for i in range(5):
        for proj, pair in zip(("gate", "up", "down"), matrices, strict=True):
            for suffix, matrix in zip(("weight", "weight_scale"), pair, strict=True):
                tensor = w[f"{name}experts.{i}.{proj}_proj.{suffix}"]
                assert matrix[i].data_ptr() == tensor.data_ptr()
                assert matrix[i].shape == tensor.shape
    key = name + "experts.3.down_proj.weight_scale"
    w[key] = w[key].clone()
    assert mimo._expert_views(w, name, 5, 64, 128) is None


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3), reason="B300")
@torch.inference_mode()
def test_cuda_packed_experts(monkeypatch):
    torch.manual_seed(913)
    dev = torch.device("cuda")
    cfg = dict(
        hidden_size=4096,
        moe_intermediate_size=2048,
        n_routed_experts=256,
        num_experts_per_tok=8,
        moe_layer_freq=[1],
        quantization_config=True,
        norm_topk_prob=True,
    )
    name = "model.layers.0.mlp."
    w = bank(256, 4096, 2048, dev)
    w[name + "gate.weight"] = torch.randn((256, 4096), device=dev) / 64
    bias = w[name + "gate.e_score_correction_bias"] = torch.randn(256, device=dev) / 32
    table = mimo._table(dev)
    monkeypatch.setenv("TRIO_REFERENCE_KERNELS", "1")
    assert not mimo._decode_layers(cfg, dev, torch.bfloat16, w)
    monkeypatch.delenv("TRIO_REFERENCE_KERNELS")
    decoder = mimo._decode_layers(cfg, dev, torch.bfloat16, w)[0]
    graph = mimo._capture_experts({0: decoder}, w, cfg, table)[0]
    for n in (1, 2, 1):
        x = torch.randn((n, 4096), dtype=torch.bfloat16, device=dev)
        expected = mimo._mlp(x, w, name, cfg, table)
        actual = mimo._mlp(x, w, name, cfg, table, decoder)
        assert torch.equal(actual, expected)
        if n == 1:
            graph.inputs[0].copy_(x)
            assert torch.equal(graph(), expected)
        # Select the highest experts so index arithmetic crosses the 2 GiB offset.
        bias[-8:] = 10


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3), reason="B300")
def test_unpack_all_byte_and_scale_codes():
    from trio_engine.kernels.mimo_decode import _unpack

    device = torch.device("cuda")
    codes = torch.arange(256, dtype=torch.uint8, device=device)
    w = codes.repeat(256).view(1, -1)
    scale = codes.repeat_interleave(16).view(1, -1)
    table = mimo._table(device)
    ids = torch.zeros(1, dtype=torch.int64, device=device)
    output = torch.empty(1, 2 * w.numel(), dtype=torch.bfloat16, device=device)
    _unpack[(w.numel() // 1024, 1)](
        w, scale, ids, output, w.stride(0), scale.stride(0), output.numel(), 1024, num_warps=2
    )
    ref = (table[w.long()].view(256, -1) * torch.exp2(codes.float() - 127)[:, None]).to(output.dtype)
    torch.testing.assert_close(output.view_as(ref), ref, atol=0, rtol=0, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3), reason="B300")
def test_global_kv_gather():
    from trio_engine.kernels.mimo_decode import gather

    layer = torch.randn((5, 4, 32, 1600), device="cuda", dtype=torch.bfloat16)[:, :3, :, 160:1440]
    for n in (1, 3, 257, 512):
        pos = torch.arange(n, device="cuda")
        page = ((pos // 32 + 7) % 15).int()
        address = (page // 3, page % 3, pos % 32)
        assert torch.equal(layer[address], gather(layer, address))


def test_reference_skips_capture():
    assert mimo._capture_experts({}, {}, {}, None) == {}


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 3)
    or torch.__version__ != "2.14.0+cu130",
    reason="B300 single-token PV",
)
@pytest.mark.parametrize("odd", [True, False], ids=["odd_global_pv", "even_global_pv"])
@torch.inference_mode()
def test_global_pv(odd):
    from trio_engine.kernels.mimo_decode import even_pv, gather, odd_pv, project

    torch.manual_seed(831)
    layer = torch.randn((4096, 4, 32, 1600), device="cuda", dtype=torch.bfloat16)[..., 160:1440]
    q = torch.randn((1, 4, 16, 192), device="cuda", dtype=torch.bfloat16)
    q[..., 0] = q[..., 127] = 256
    layer[..., 0:768:192] = 256
    layer[..., 127:768:192] = -256
    pages = torch.randperm(16384, device="cuda")
    if odd:
        lengths = (
            16385,
            32489,
            32499,
            32767,
            61441,
            63139,
            63147,
            65535,
            65537,
            163841,
            163843,
            205001,
            471859,
            524285,
            524287,
        )
    else:
        lengths = (
            32490,
            32766,
            61442,
            63140,
            63148,
            65534,
            65538,
            163834,
            163838,
            471850,
            471852,
            471854,
            524282,
            524284,
            524286,
        )
    for n in lengths:
        pos = torch.arange(n, device="cuda")
        page = pages[pos // 32]
        address = (page // 4, page % 4, pos % 32)
        kv = gather(layer, address)
        values = kv[:, 768:].view(n, 4, 128)
        scores = torch.einsum("thrd,khd->hrtk", q, kv[:, :768].view(n, 4, 192)).flatten(0, 1)
        projected, packed = project(q, layer, address)
        assert torch.equal(projected.view(torch.int16), scores.view(torch.int16)), n
        weights = scores.mul_(192**-0.5).softmax(-1, dtype=torch.float32).bfloat16()
        if not odd:
            # Opposite large terms expose a change in the first reduction tile.
            gap, pad = n % 64, -n % 16
            assert torch.equal(packed[:gap], values[:gap])
            assert not packed[gap : gap + pad].count_nonzero()
            assert torch.equal(packed[gap + pad :], values[gap:])
            values[31], values[158] = 256, -256
            packed[31 + pad * (31 >= gap)], packed[158 + pad] = 256, -256
            weights[..., 31] = weights[..., 158] = 1
        expected = torch.einsum("hrtk,khd->thrd", weights.unflatten(0, (4, 16)), values).reshape(1, -1)
        actual = (odd_pv if odd else even_pv)(weights, packed)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), n


def test_global_pv_avoids_alignment_and_reduction_counterexamples(monkeypatch):
    import sys
    from types import SimpleNamespace

    fake = SimpleNamespace(odd_pv=object(), even_pv=object())
    monkeypatch.setitem(sys.modules, "trio_engine.kernels.mimo_decode", fake)
    monkeypatch.delenv("TORCH_BLAS_PREFER_CUBLASLT", raising=False)
    monkeypatch.setattr(torch.backends.cuda, "preferred_blas_library", lambda: SimpleNamespace(name="Cublas"))
    for n in (4619, 32769, 40959, 61439, 61440, 61448, 63144, 65528, 65536, 524288, 524289):
        assert mimo._global_pv(n) is None
    for n in (16385, 32767, 61441, 63139, 65535, 524287):
        assert mimo._global_pv(n) is fake.odd_pv
    for n in (32490, 32766, 61442, 63140, 63148, 65534, 524286):
        assert mimo._global_pv(n) is fake.even_pv

    monkeypatch.setenv("TORCH_BLAS_PREFER_CUBLASLT", "1")
    assert mimo._global_pv(61441) is None
    assert mimo._global_pv(61442) is None
    monkeypatch.delenv("TORCH_BLAS_PREFER_CUBLASLT")
    monkeypatch.setattr(torch.backends.cuda, "preferred_blas_library", lambda: SimpleNamespace(name="Cublaslt"))
    assert mimo._global_pv(63139) is None
    assert mimo._global_pv(65533) is None
    assert mimo._global_pv(65534) is fake.even_pv
    assert mimo._global_pv(65535) is fake.odd_pv


def test_fused_decode_rejects_non_native_layout():
    from trio_engine.kernels import mimo_fused

    device = torch.device("meta")
    shape = ((256, 2048, 4096), (256, 2048, 4096), (256, 4096, 2048))

    def matrices(stride):
        return tuple(
            tuple(
                torch.empty_strided((n, r, k // pack), (stride, k // pack, 1), device=device, dtype=torch.uint8)
                for pack in (2, 32)
            )
            for n, r, k in shape
        )

    views = matrices(13369344)
    assert mimo_fused._layout(views, device)
    assert not mimo_fused._layout(matrices(13369360), device)
    assert not mimo_fused._layout(views[::-1], device)
    assert not mimo_fused._layout(views[:2], device)
    assert not mimo_fused._layout(views, torch.device("cpu"))
    assert mimo_fused.bind(device, dict.fromkeys(range(47), views), bank, None) is bank
    assert mimo_fused.bind(torch.device("cuda"), {0: views}, bank, None) is bank


@pytest.mark.parametrize("error", [OSError("no NVRTC"), RuntimeError("unsupported assembly"), None])
def test_compiler_failure_or_calibration_mismatch_keeps_original_decoder(monkeypatch, error):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    from trio_engine.kernels import mimo_fused

    device = torch.device("cuda", 0)
    for key in ("TRIO_REFERENCE_KERNELS", "CUBLAS_WORKSPACE_CONFIG", "TORCH_BLAS_PREFER_CUBLASLT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(torch, "__version__", "2.14.0+cu130")
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    monkeypatch.setattr(torch.backends.cuda, "matmul", SimpleNamespace(allow_bf16_reduced_precision_reduction=True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (10, 3))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda dev: "NVIDIA B300")
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="3.8.0", __file__="triton.py"))
    monkeypatch.setattr(torch.backends.cuda, "preferred_blas_library", lambda: SimpleNamespace(name="Cublas"))
    monkeypatch.setattr(mimo_fused, "_layout", lambda *args: True)
    attempted = []

    def load(dev, path):
        attempted.append(path.name)
        if error:
            raise error
        return None, None

    monkeypatch.setattr(mimo_fused, "_load", load)
    monkeypatch.setattr(mimo_fused, "_calibrated", lambda *args: False)
    assert mimo_fused.bind(device, dict.fromkeys(range(47)), bank, None) is bank
    assert attempted == ["ptxas-blackwell"]
    if error is None:
        # Failure to compile or validate routing must not disable expert projection.
        class TritonError(Exception):
            pass

        sys.modules["triton"].TritonError = TritonError
        monkeypatch.setitem(sys.modules, "trio_engine.kernels.mimo_decode", SimpleNamespace(route=object()))
        monkeypatch.setattr(mimo_fused, "_calibrated", lambda *args: True)

        def failed(*_):
            raise TritonError("route compilation")

        for result in (failed, lambda *_: False):
            monkeypatch.setattr(mimo_fused, "_route_matches", result)
            candidate = mimo_fused.bind(device, dict.fromkeys(range(47)), bank, None)
            assert candidate.fused110 and not hasattr(candidate, "route")
    before = attempted.copy()
    monkeypatch.setattr(torch.backends.cuda, "preferred_blas_library", lambda: SimpleNamespace(name="Cublaslt"))
    monkeypatch.setattr(mimo_fused, "_calibrated", lambda *args: True)
    assert mimo_fused.bind(device, dict.fromkeys(range(47)), bank, None) is bank
    assert attempted == before


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 3)
    or torch.__version__ != "2.14.0+cu130"
    or "B300" not in torch.cuda.get_device_name(),
    reason="B300, calibrated cuBLAS",
)
def test_fused_projects_with_the_original_rounding_and_changes_routes_on_replay():
    from trio_engine.graph import Captured
    from trio_engine.kernels import mimo_decode, mimo_fused

    dev = torch.device("cuda", torch.cuda.current_device())
    w = bank(256, 4096, 2048, dev)
    views = mimo._expert_views(w, "model.layers.0.mlp.", 256, 4096, 2048)
    fused = mimo_fused.bind(dev, dict.fromkeys(range(47), views), mimo_decode.decode, mimo_decode._combine)
    if fused is mimo_decode.decode:
        pytest.skip("B300 compiler or calibrated BLAS unavailable")
    x = torch.zeros(1, 4096, device=dev, dtype=torch.bfloat16)
    ids = torch.arange(8, device=dev)[None]
    mix = torch.full((1, 8), 0.125, device=dev)
    graph = Captured(lambda *a: fused(*a, views), (x, ids, mix), torch.cuda.graph_pool_handle())
    for start in (248, 0, 177):
        ids.copy_(start + torch.randperm(8, device=dev))
        x.normal_()
        mix.uniform_()
        expected = mimo_decode.decode(x, ids, mix, views).view(torch.uint8)
        for result in (fused(x, ids, mix, views), graph()):
            assert torch.equal(result.view(torch.uint8), expected)


@pytest.mark.parametrize("bad", [None, "gate", "up", "down"])
def test_projection_calibration_rejects_even_a_sign_bit(monkeypatch, bad):
    import sys
    from types import SimpleNamespace

    from trio_engine.kernels import mimo_fused

    def reference(hidden, matrices, ids, scratch, down):
        assert hidden.shape == ((8, 2048) if down else (1, 4096))
        assert ids[0, -1] == 255
        return hidden.new_zeros(8, 4096 if down else 2048)

    def kernel(*, grid, block, args):
        name, _, _, _, out = args
        out.zero_()
        if name == bad:
            out[4, 17] = -0.0

    reference_module = SimpleNamespace(_expert_projection=reference)
    monkeypatch.setitem(sys.modules, "trio_engine.kernels.mimo_decode", reference_module)
    matrices = tuple((p, None) for p in ("gate", "up", "down"))
    state = torch.random.get_rng_state()
    assert mimo_fused._calibrated(torch.device("cpu"), matrices, kernel, kernel) is (bad is None)
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3), reason="B300")
@torch.inference_mode()
def test_append_window_graph_preserves_every_bf16_bit_and_wrapped_slot():
    from trio_engine.graph import Captured
    from trio_engine.kernels.mimo_decode import append_window

    dev = torch.device("cuda")
    rng = torch.Generator(device=dev).manual_seed(188)

    def words(n):
        bits = torch.randint(-32768, 32768, (n, 2560), dtype=torch.int16, device=dev, generator=rng)
        return bits.view(torch.bfloat16)

    ring = words(128)
    prior = torch.arange(127, device=dev)
    slot = torch.tensor([127], device=dev)
    current = words(1)
    graph = Captured(append_window, (ring, prior, slot, current))
    expected = words(128)
    ring.copy_(expected)
    positions = torch.arange(1, 128, device=dev)
    for step in range(129):
        write = (step + 127) % 128
        rows = (positions + write) % 128
        if step % 2:
            rows = rows[torch.randperm(127, device=dev, generator=rng)]
        prior.copy_(rows)
        slot.fill_(write)
        current.copy_(words(1))
        kv = torch.cat((expected[prior], current))
        expected[slot] = current
        assert torch.equal(graph().view(torch.int16), kv.view(torch.int16))
        assert torch.equal(ring.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("fault", [None, "id", "sign"])
def test_route_checks_both_destinations_and_fp32_rounding(fault):
    from trio_engine.kernels import mimo_fused

    def route(ids, scores):
        ordered, order = ids.sort()
        mix = scores.gather(1, ids)
        mix = (mix / (mix.sum(-1, keepdim=True) + 1e-20)).gather(1, order)
        if fault == "id":
            ordered[0, 1] ^= 1
        if fault == "sign":
            mix[0, 0] *= -1
        return ordered, mix

    state = torch.random.get_rng_state()
    assert mimo_fused._route_matches(torch.device("cpu"), route) is (fault is None)
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "top,norm,scale,optimized",
    [(8, True, None, True), (4, True, None, False), (8, False, None, False), (8, True, 0.7, False)],
)
def test_single_row_route_keeps_other_transforms(monkeypatch, top, norm, scale, optimized):
    # Exercise dispatch on CPU with an observable stand-in for a calibrated kernel.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    cfg = dict(num_experts_per_tok=top, norm_topk_prob=norm, routed_scaling_factor=scale)
    weights = {
        "gate.weight": torch.arange(256).float().view(-1, 1) / 32,
        "gate.e_score_correction_bias": torch.zeros(256),
    }
    x = torch.ones(1, 1)
    seen = []

    def decode(x, ids, mix, matrices, *, ordered=False):
        seen.append(ordered)
        return mix

    def route(ids, scores):
        ordered, order = ids.sort()
        mix = scores.gather(1, ids)
        return ordered, (mix / (mix.sum(-1, keepdim=True) + 1e-20)).gather(1, order)

    decode.route = route
    got = mimo._mlp(x, weights, "", cfg, None, decoder=(decode, None))
    assert seen == [optimized]
    scores = weights["gate.weight"].T.sigmoid()
    ids = scores.topk(top, sorted=False).indices
    expected = scores.gather(1, ids)
    if norm:
        expected = expected / (expected.sum(-1, keepdim=True) + 1e-20)
    if scale is not None:
        expected *= scale
    if optimized:
        expected = expected.gather(1, ids.argsort())
    assert torch.equal(got, expected)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 3)
    or torch.__version__ != "2.14.0+cu130"
    or "B300" not in torch.cuda.get_device_name(),
    reason="B300, calibrated FP32 reduction",
)
@torch.inference_mode()
def test_route_preserves_ties_and_fp32_weights_across_replays():
    from trio_engine.graph import Captured
    from trio_engine.kernels import mimo_decode, mimo_fused

    dev = torch.device("cuda", torch.cuda.current_device())
    assert mimo_fused._route_matches(dev, mimo_decode.route)
    rng = torch.Generator(device=dev).manual_seed(1523)
    scores = torch.randn((64, 256), device=dev, generator=rng).sigmoid()
    bias = torch.randn(scores.shape, device=dev, generator=rng) * 0.1
    scores[0].zero_()
    scores[1].fill_(0.5)
    scores[2].mul_(1e-21)
    scores[3].mul_(1e-38)
    bias[:4].zero_()
    bias[4:8] = 1 - scores[4:8]
    ids = torch.arange(8, device=dev)[None]
    row = scores[:1].clone()
    graph = Captured(mimo_decode.route, (ids, row))
    for s, b in zip(scores.split(1), bias.split(1), strict=True):
        row.copy_(s)
        ids.copy_((s + b).topk(8, sorted=False).indices)
        ordered, order = ids.sort()
        mix = s.gather(1, ids)
        expected = (mix / (mix.sum(-1, keepdim=True) + 1e-20)).gather(1, order)
        actual, weights = graph()
        assert torch.equal(actual, ordered)
        assert torch.equal(weights.view(torch.int32), expected.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3), reason="B300")
@torch.inference_mode()
def test_paged_decode():
    from trio_engine.kernels.mimo_decode import paged_decode

    torch.manual_seed(955)
    layer = torch.randn((4096, 32, 4, 1600), device="cuda", dtype=torch.bfloat16)[..., 160:1440]
    q = torch.randn((1, 13568), dtype=layer.dtype, device="cuda")[:, :12288].view(1, 64, 192)
    pages = torch.randperm(131072, device="cuda")
    for n in (61441, 65534, 65536, 262145, 524287, 524288):
        pos = torch.arange(n, device="cuda")
        page = pages[pos // 4].int()
        address = (page // 32, page % 32, pos % 4)
        actual = paged_decode(q, layer, address)
        keys, values = layer[address].split((768, 512), -1)
        scores = torch.bmm(q.float().view(4, 16, 192), keys.view(n, 4, 192).permute(1, 2, 0).float())
        weights = (scores * 192**-0.5).softmax(-1)
        expected = torch.bmm(weights, values.view(n, 4, 128).transpose(0, 1).float()).view(1, 8192)
        assert actual.shape == expected.shape and actual.dtype == q.dtype
        assert (actual.float() - expected).norm() < 0.01 * expected.norm()
