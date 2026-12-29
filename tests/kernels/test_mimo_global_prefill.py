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
    raw = torch.empty((64, q, n), device="meta", dtype=torch.bfloat16)
    scores = FakeTensor(FakeTensorMode(), raw, torch.device("cuda:0"))
    assert mimo._use_global_prefill(spec(), scores, None) == expected
    monkeypatch.setenv("TRIO_REFERENCE_KERNELS", "1")
    assert not mimo._use_global_prefill(spec(), scores, None)


@pytest.mark.skipif(not B300, reason="requires B300")
@pytest.mark.parametrize("q,n", [(128, 16384), (129, 32767), (160, 32489), (512, 32329)])
def test_causal_prefill_matches_bf16(q, n, monkeypatch):
    random = torch.Generator(device="cuda").manual_seed(91)
    x = torch.randn((q, 64, 192), device="cuda", dtype=torch.bfloat16, generator=random)
    kv = torch.randn((n, 1280), device="cuda", dtype=x.dtype, generator=random)
    mask = torch.arange(n, device=x.device)[None, :] > torch.arange(n - q, n, device=x.device)[:, None]
    monkeypatch.setenv("TRIO_REFERENCE_KERNELS", "1")
    ref = mimo._attend(x, kv, spec(), mask, None)
    monkeypatch.delenv("TRIO_REFERENCE_KERNELS")
    scores = torch.empty((64, q, n), device="cuda", dtype=x.dtype)
    assert mimo._use_global_prefill(spec(), scores, None)
    assert not mimo._use_global_prefill(spec(128), scores, None)
    assert not mimo._use_global_prefill(spec(), scores, torch.tensor(0))
    from trio_engine.kernels import mimo_global

    with torch.cuda.device(scores.device):
        assert mimo_global._compile(scores.device) is not None
    actual = mimo._attend(x, kv, spec(), mask, None)
    assert torch.equal(ref.view(torch.uint8), actual.view(torch.uint8))


def test_reference_fallback_when_nvrtc_is_missing(monkeypatch):
    from trio_engine.kernels import mimo_global

    x = torch.randn((2, 64, 192), dtype=torch.bfloat16)
    kv = torch.randn((8, 1280), dtype=x.dtype)
    mask = torch.arange(len(kv))[None, :] > torch.arange(len(kv) - len(x), len(kv))[:, None]
    ref = mimo._attend(x, kv, spec(), mask, None)
    monkeypatch.setattr(mimo, "_use_global_prefill", lambda *_: True)
    monkeypatch.setattr(mimo_global, "normalize", lambda _: None)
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
