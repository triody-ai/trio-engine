"""Compare all MiMo global attention rows with the native BF16 path."""

from types import SimpleNamespace

import pytest
import torch

from trio_engine.models import mimo_native as mimo

B300 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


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
    actual = mimo._attend(x, kv, spec(), mask, None)
    assert torch.equal(ref.view(torch.uint8), actual.view(torch.uint8))
