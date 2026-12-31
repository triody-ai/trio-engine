# Recheck the active click on a single resident model

Use a trusted checkout of Taco `cf3953d792d179714f877518959f4a6582b96561`
and Node 22.21.1 on the fixture host. Set `TACO_DIR` to that checkout.
Keep the generated trace private. It includes the application prompt.

```sh
npm ci --prefix "${TACO_DIR:?Set TACO_DIR}/harness"
export TACO_TRACE="$(mktemp -d)/cuts.json.gz"
bash bench/harness_replay/capture.sh "$TACO_DIR" "$TACO_TRACE" cf3953d792d179714f877518959f4a6582b96561
```

On a Linux B300 host, use Python 3.12, a Rust toolchain for the PyO3
module and the CUDA 13.0 PyTorch wheel. Provide the trace as `TACO_TRACE`
and a local MiMo-V2.6-Flash-RL snapshot at
`9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92` as `TRIO_MIMO`. Include the
pinned configuration and modeling sources, tokenizer, visual and audio
weights, audio tokenizer and all language shards. Run from the Trio root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[mimo]' pytest 'cuda-bindings>=13,<14' \
  torch==2.14.0 triton==3.8.0 torchaudio==2.11.1 transformers==5.22.0 tokenizers==0.23.3
export PYTHONPATH="$PWD/python:$PWD/bench/harness_replay"
export OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
export TRIO_MIMO_MEDIA_GRAPHS=0 TRIO_MIMO_PAGE_TOKENS=4 TRIO_MIMO_EXECUTOR=native
unset TRIO_REFERENCE_KERNELS CUBLAS_WORKSPACE_CONFIG TORCH_BLAS_PREFER_CUBLASLT
test -r "${TACO_TRACE:?Set TACO_TRACE}" && test -r "${TRIO_MIMO:?Set TRIO_MIMO}/tokenizer.json"
python -m pytest -q bench/harness_replay/test_grounding.py -k screen_targets
python -m pytest -q tests/kernels/test_mimo_decode.py -rs
```

The optimized path needs NVRTC 13 and Triton's Blackwell assembler.
Confirm that the fused test ran. A compiler or calibration fallback is
a valid runtime outcome but cannot establish the fused performance.

The following is a two-arm spot check. It holds the model, native
scheduler, 512-token chunk limit and 180 GiB arena fixed. Every request
has its own owner and a 3,871-position cached system prompt. It compares
the original 47 expert graphs against the final candidate. Global
attention takes the identical short-context path in both arms. No
commands reach a desktop. The two output columns after the pair number
are ms per decode step through EOS. The first pair warms both arms.

```sh
python - <<'PY'
import asyncio
import os
from pathlib import Path
from tokenizers import Tokenizer
from test_grounding import inside, point, screens
from trio_engine.kernels import mimo_decode
from trio_engine.mimo_live import NativeExecutor
from trio_engine.models import mimo_native
from trio_engine.models.mimo_media import Encoders


async def trial(w, case, key):
    prompt, box = case
    ids = w.tokenizer.encode(prompt.text, add_special_tokens=False).ids
    owner = object()
    try:
        prefix = w.generate(ids[:3871], {}, {}, owner=owner, limit=1, prefill_only=True, request_id=key + "p")
        async for _ in prefix:
            raise AssertionError("header prefill generated a token")
        stream = w.generate(ids, *prompt.inputs(), owner=owner, limit=32, request_id=key)
        text = "".join([s async for s, _ in stream])
        stats = w.stats[key]
        assert stats["prompt_tokens"] == 4618 and stats["cached_tokens"] == 3871
        assert stats["encoded_images"] == 1 and stats["encoded_positions"] == 672
        assert inside(point(text, stats["finish_reason"]), box)
        return tuple(w.tokens[4618:]), stats["decode_ms"] / (stats["generated_tokens"] - 1)
    finally:
        await w.release(owner)


async def main():
    root = Path(os.environ["TRIO_MIMO"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    w = NativeExecutor(root, tok, Encoders(root, eager=True), context=65536, memory=180 << 30, sessions=1, batch=512)
    try:
        m = w.model
        assert w.backend == "native" and len(m.windows.runs) == 8
        assert len(m.decoders) == 47 and all(fn is not mimo_decode.decode for fn, _ in m.decoders.values())
        original = {i: (mimo_decode.decode, views) for i, (_, views) in m.decoders.items()}
        graphs = mimo_native._capture_experts(original, m.weights, m.c, m.table)
        modes = {"A": (original, graphs, None), "G": (m.decoders, m.expert_graphs, m.windows)}
        cases = list(screens())
        for j in range(-1, 10):
            rows = {}
            for arm in "AG" if j % 2 else "GA":
                m.decoders, m.expert_graphs, m.windows = modes[arm]
                rows[arm] = await trial(w, cases[max(0, j) % 5], f"{j}-{arm}")
            assert rows["A"][0] == rows["G"][0]
            if j >= 0:
                print(j, rows["A"][1], rows["G"][1])
    finally:
        w.shutdown()


asyncio.run(main())
PY
```
