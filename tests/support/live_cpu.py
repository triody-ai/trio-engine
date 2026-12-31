"""Loopback Live transport smoke fixture with tiny random native MiMo weights.

Run with PYTHONPATH=python:tests and TRIO_API_KEY set. Synthetic media
features and random output exercise the real worker and KV, not grounding.
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch
import uvicorn
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from support.mimo import checkpoint
from trio_engine.mimo import Live, application
from trio_engine.mimo_live import NativeExecutor
from trio_engine.models.mimo_input import END, image_grid


def tiny(path):
    context = 32768
    config, _ = checkpoint(path, packed=True, vocab_size=64)
    config.update(image_token_id=50, audio_token_id=51, max_position_embeddings=context)
    (path / "config.json").write_text(json.dumps(config))
    tokens = [str(i) for i in range(64)]
    tokens[50:54] = ["<|image_pad|>", "<|audio_pad|>", END, "<|im_start|>"]
    tokenizer = Tokenizer(WordLevel({t: i for i, t in enumerate(tokens)}, unk_token="0"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    tokenizer.add_special_tokens(tokens[50:54])
    # Keep attachment markers out of the generated stream.
    weights = load_file(path / "model.safetensors")
    weights["lm_head.weight"][50:54].zero_()
    save_file(weights, path / "model.safetensors")

    def encode(kind, value):
        if kind == "image":
            w, h = image_grid(*value.size)
            n = w * h
        else:
            samples, rate = value
            n = ((samples.size * 24000 + rate - 1) // rate) // 3840 + 1
        return weights["model.embed_tokens.weight"][torch.arange(n) % 50]

    encode.graphs = None
    encode.tiled = False
    worker = NativeExecutor(
        path,
        tokenizer,
        encode,
        context=context,
        memory=256 << 20,
        sessions=1,
        batch=256,
        device="cpu",
        dtype=torch.float32,
        eos=(),
    )
    live = Live(worker, tokenizer, context, sessions=1)
    live.revision = "tiny-native-cpu-fixture"
    return live


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    key = os.environ["TRIO_API_KEY"]
    if not key:
        parser.error("TRIO_API_KEY must not be empty")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        live = tiny(Path(tmp))
        try:
            uvicorn.run(application(live, api_key=key), host="127.0.0.1", port=args.port)
        finally:
            live.worker.shutdown()
