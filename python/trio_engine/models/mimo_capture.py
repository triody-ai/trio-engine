"""Bounded CUDA graphs for the regular screen and individual short microphone cuts."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..graph import Captured


def vision_plan(visual, grid):
    """Compute the release tower's shape-only indices and rotary tables once."""
    device = visual.patch_embed.proj.weight.device
    col = visual.get_window_index_1d(grid, col=True).to(device)
    row = col.argsort()
    rotary = visual.rot_pos_emb(grid).to(device)
    angles = torch.cat((rotary, rotary), -1)
    transposed = visual.apply_index(angles, col)
    tables = [(table.cos(), table.sin()) for table in (angles, transposed)]
    cu = torch.tensor([0, len(angles)], dtype=torch.int32, device=device)
    layers = []
    current = False
    for i, layer in enumerate(visual.blocks):
        by_col = visual.vit_window_attn_types[i] == 1
        reorder = (col if by_col else row) if current != by_col else None
        layers.append((layer, reorder, tables[by_col], i in visual.fullatt_block_indexes))
        current = by_col

    # An inspect frame can evict the one-entry mask cache. Keep this
    # resolution's mask alive for as long as its graph uses the address.
    attn = next(layer.attn for layer, _, _, full in layers if not full)
    mask = attn.band(len(angles), attn.window, attn.heads // attn.kv, device, visual.dtype)

    def encode(pixels, _mask=mask):
        hidden = visual.patch_embed(pixels)
        for layer, index, positions, full in layers:
            if index is not None:
                hidden = visual.apply_index(hidden, index)
            hidden = layer(hidden, cu_seqlens=cu, position_embeddings=positions, full_attn=full)
        return visual.merger(hidden)

    return encode


def audio_plan(encoder, towers, length):
    """A single unpadded segment has identity pack/unpack indices and a known output length."""
    n = encoder.get_output_length(length)
    # The vendor layers use item() for these two offsets, so keep them on the host.
    cu = torch.tensor([0, n], dtype=torch.int32)
    weight = encoder.conv1.weight
    rotary = encoder.position_embedding(weight, torch.arange(n, device=weight.device))
    encoder.quantizer.float()

    def encode(mel):
        x = F.gelu(encoder.conv1(mel.T[None]))
        x = F.gelu(encoder.conv2(x))[0].T.contiguous()
        if x.shape[0] != n:
            raise ValueError("unexpected MiMo codec length")
        skip = None
        for i, layer in enumerate(encoder.layers, 1):
            x = layer(x, cu, n, rope_position_embeddings=rotary)
            if i == encoder.skip_layer_idx:
                skip = x.clone()
        x = encoder.layer_norm(x if skip is None else x + skip)
        if encoder.down_sample_layer is not None:
            pad = -n % encoder.config.avg_pooler
            x = encoder.down_sample_layer(F.pad(x.T[None], (0, pad)))
            x = encoder.down_sample_norm(x[0].T.contiguous())
        codes = encoder.quantizer.encode(x.float()).T
        return towers.audio_encoder._process_audio_codes(codes, towers.speech_embeddings)

    return encode


class MediaGraphs:
    """One worker owns the static buffers. Never return a mutable replay view to the cache."""

    def __init__(self):
        self.graphs = {}
        self.replays = 0

    def run(self, key, x, weight, plan):
        if key not in self.graphs:
            static = x.to(weight).contiguous()
            forward = plan()
            graph = Captured(forward, (static,))
            # The callable owns precomputed indices and rotary embeddings.
            self.graphs[key] = graph, forward
        else:
            graph, _ = self.graphs[key]
            graph.inputs[0].copy_(x)
        self.replays += 1
        return graph().clone()
