"""MiMo-V2.6-Flash-RL text decoder and numerical reference for the distributed executor.

The native stepper keeps the released expert weights packed and accepts media
embeddings from an encoder. One arena must hold the decoder. Expert expansion
here is for numerical checks, not the multi-GPU serving path.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from .. import pipeline
from ..arena import weight_bytes
from ..batch import ArBatch
from ..kernels import select
from ..kernels.reference import E2M1
from ..kernels.sample import penalize, sample
from ..stepper import Binding, Manifest, Stepper
from . import loader


@dataclass(frozen=True)
class Attention:
    heads: int
    groups: int
    dim: int
    value_dim: int
    rotary: int
    theta: float
    window: int
    sink: bool

    @classmethod
    def from_hf(cls, c: dict, local: bool):
        def get(name):
            return c.get("swa_" + name, c[name]) if local else c[name]

        heads = get("num_attention_heads")
        groups = get("num_key_value_heads")
        dim = get("head_dim")
        rotary = int(dim * c["partial_rotary_factor"])
        window = c["sliding_window"] if local else 0
        if not (0 < rotary <= dim and rotary % 2 == 0 and groups > 0 and heads > 0 and heads % groups == 0):
            raise ValueError("invalid MiMo rotary width or query groups")
        if local and (window is None or window <= 0):
            raise ValueError("MiMo local layers need a sliding window")
        return cls(
            heads,
            groups,
            dim,
            get("v_head_dim"),
            rotary,
            get("rope_theta"),
            window,
            c.get("add_swa_attention_sink_bias" if local else "add_full_attention_sink_bias", False),
        )

    @property
    def kv(self):
        return self.groups * (self.dim + self.value_dim)

    def angles(self, positions):
        frequency = torch.arange(0, self.rotary, 2, device=positions.device, dtype=torch.float32)
        inverse = 1.0 / (self.theta ** (frequency / self.rotary))
        angle = positions.float()[:, None] * inverse
        return angle.cos(), angle.sin()


def _rows(batch, lengths, offsets, ppc, tpp, window, compact=False):
    """Gather addresses and causal visibility, shared across layers with the same window."""
    for i, (start, end, length) in enumerate(zip(offsets, offsets[1:], lengths)):
        # Bound a local prefill tile to two windows' worth of keys, even
        # when a long prompt was admitted as a single scheduler step.
        for lo in range(start, end, window or end - start):
            hi = min(end, lo + window) if window else end
            first = length - (end - lo)
            left = max(first + 1 - window, 0) if window else 0
            pos = torch.arange(left, first + hi - lo, device=batch.input_ids.device)
            mask = None
            if hi - lo > 1:
                query = pos[first - left :, None]
                mask = query < pos
                if window:
                    mask |= query - pos >= window
            if compact and window:
                ring = pos % window
                address = (i, ring[: first - left], ring[first - left :])
            else:
                pages = batch.block_tables[i, pos // tpp]
                address = (pages // ppc, pages % ppc, pos % tpp)
            yield slice(lo, hi), address, mask


def _online_prefill():
    return os.getenv("TRIO_MIMO_ONLINE_PREFILL") in ("1", "fold4", "fold4-b3")


def _read_prefill(layer, address):
    # The single-token reader handles arbitrary page tables and arena padding.
    # Use it for a whole preview too, instead of three-index advanced indexing.
    from ..kernels.mimo_decode import gather

    return gather(layer, address)


def _use_global_prefill(spec, q, width, sink, *, limit=512):
    # _rows supplies a causal suffix for every non-windowed sequence.
    return (
        not spec.window
        and sink is None
        and (spec.heads, spec.groups, spec.dim, spec.value_dim) == (64, 4, 192, 128)
        and 128 <= len(q) <= limit
        and 16_384 <= width <= 524_288
        and q.dtype == torch.bfloat16
        and q.is_cuda
        and not os.environ.get("TRIO_REFERENCE_KERNELS")
        and torch.__version__ == "2.14.0+cu130"
        and torch.cuda.get_device_capability(q.device) == (10, 3)
    )


def _global_pv(n):
    from ..kernels.mimo_decode import even_pv, odd_pv

    # Only the newly validated 60–64 Ki band needs this extra guard.
    # The reduction order was calibrated with the default cuBLAS backend.
    if 61441 <= n < 65534 and (
        os.environ.get("TORCH_BLAS_PREFER_CUBLASLT")
        or torch.backends.cuda.preferred_blas_library().name not in ("Cublas", "Default")
    ):
        return None
    if n % 2:
        return odd_pv if 16385 <= n <= 32767 or 61441 <= n <= 524287 else None
    return even_pv if n % 8 and (32490 <= n <= 32766 or 61442 <= n <= 524286) else None


def _attend(q, kv, spec, mask, sink, *, bounded=False):
    """Broadcast each KV head over its own query group. The sink is a logit with value zero."""
    if (
        bounded
        and not spec.window
        and 512 < len(q) <= 1024
        and mask is not None
        and mask.shape == (len(q), len(kv))
        and len(kv) >= len(q)
    ):
        if (
            _online_prefill()
            and _use_global_prefill(spec, q, len(kv), sink, limit=1024)
            and q.stride() == (13568, 192, 1)
            and kv.is_contiguous()
            and not torch.are_deterministic_algorithms_enabled()
            and not torch.cuda.is_current_stream_capturing()
        ):
            # Explicit opt-in. The online denominator and reduced BF16 rounding
            # differ from the dense path even with unchanged causal visibility.
            from ..kernels.mimo_online import online

            return online(q, kv)
        # An entire preview shares one set of projections and one KV gather.
        # Tile just the scores. Trimming the first KV suffix keeps the same
        # causal origin and BF16 contraction shapes as two scheduler steps.
        cut = len(kv) - len(q) + 512
        first = _attend(q[:512], kv[:cut], spec, mask[:512, :cut], sink, bounded=True)
        tail = _attend(q[512:], kv, spec, mask[512:], sink, bounded=True)
        return torch.cat((first, tail))
    groups, dim = spec.groups, spec.dim
    k, v = kv.split((groups * dim, groups * spec.value_dim), dim=-1)
    q = q.view(len(q), groups, spec.heads // groups, dim)
    if mask is not None and _use_global_prefill(spec, q, len(k), sink):
        from ..kernels.mimo_global import available, combine, normalize, project

        if available(q.device):
            weights = normalize(project(q, k))
            if weights is not None:
                return combine(weights, v)
    scores = torch.einsum("thrd,khd->hrtk", q, k.view(-1, groups, dim)).flatten(0, 1)
    scores.mul_(dim**-0.5)
    if mask is not None:
        scores.masked_fill_(mask, -math.inf)
    if sink is not None:
        scores = torch.cat((scores, sink[:, None, None].expand(-1, len(q), 1)), dim=-1)
    if bounded and scores.numel() > 1 << 31:
        # Keep both contractions at their reference shapes. Normalize complete
        # rows in groups of heads and reuse the BF16 score buffer for weights.
        heads = 4  # Preserve FP32 vector alignment even for odd-width rows.
        for block in scores.split(heads):
            block.copy_(F.softmax(block, dim=-1, dtype=torch.float32))
        weights = scores[..., : len(kv)]
    else:
        weights = F.softmax(scores, dim=-1, dtype=torch.float32)[..., : len(kv)].to(q.dtype)
    values = v.view(-1, groups, spec.value_dim)
    return torch.einsum("hrtk,khd->thrd", weights.unflatten(0, (groups, -1)), values).reshape(len(q), -1)


def _weights(c, specs, dtype):
    """Checkpoint names and the shapes they occupy in the arena, excluding MTP and media encoders."""
    packed = bool(c.get("quantization_config"))
    hidden = c["hidden_size"]

    def matrix(name, rows, cols, expert=False, shards=1):
        if expert and packed:
            yield name + ".weight", (rows, cols // 2), torch.uint8
            yield name + ".weight_scale", (rows, cols // 32), torch.uint8
        else:
            yield name + ".weight", (rows, cols), dtype
            if packed:
                yield (
                    name + ".weight_scale_inv",
                    (shards * math.ceil(rows // shards / 128), math.ceil(cols / 128)),
                    torch.float32,
                )

    yield "model.embed_tokens.weight", (c["vocab_size"], hidden), dtype
    yield "lm_head.weight", (c["vocab_size"], hidden), dtype
    yield "model.norm.weight", (hidden,), dtype
    for i, spec in enumerate(specs):
        layer = f"model.layers.{i}."
        yield layer + "input_layernorm.weight", (hidden,), dtype
        yield layer + "post_attention_layernorm.weight", (hidden,), dtype
        yield from matrix(
            layer + "self_attn.qkv_proj", spec.heads * spec.dim + spec.kv, hidden, shards=c["num_key_value_heads"]
        )
        yield layer + "self_attn.o_proj.weight", (hidden, spec.heads * spec.value_dim), dtype
        if spec.sink:
            yield layer + "self_attn.attention_sink_bias", (spec.heads,), dtype
        sparse = c["moe_layer_freq"][i]
        if sparse:
            count = c["n_routed_experts"]
            yield layer + "mlp.gate.weight", (count, hidden), torch.float32
            yield layer + "mlp.gate.e_score_correction_bias", (count,), torch.float32
        middle = c["moe_intermediate_size" if sparse else "intermediate_size"]
        for expert in range(c["n_routed_experts"] if sparse else 1):
            name = layer + (f"mlp.experts.{expert}." if sparse else "mlp.")
            yield from matrix(name + "gate_proj", middle, hidden, sparse)
            yield from matrix(name + "up_proj", middle, hidden, sparse)
            yield from matrix(name + "down_proj", hidden, middle, sparse)


def _expand(matrix, scales, shards):
    """FP8 scales restart at each training shard, including a partial last block."""
    tiles = matrix.unflatten(0, (shards, -1))
    rows = scales.unflatten(0, (shards, -1)).repeat_interleave(128, 1)[:, : tiles.shape[1]]
    if matrix.shape[1] % 128:
        tiles.mul_(rows.repeat_interleave(128, 2)[:, :, : matrix.shape[1]])
    else:
        tiles.unflatten(-1, (-1, 128)).mul_(rows[..., None])


def _load(path, arena, c, specs, dtype):
    layout = _weights(c, specs, dtype)
    shapes = {name: (shape, dtype) for name, shape, dtype in layout}
    run = arena.reserve(weight_bytes(list(shapes.values())))
    weights = {name: run.tensor(*spec) for name, spec in shapes.items()}
    fp8 = {n.removesuffix("_scale_inv") for n in shapes if n.endswith(".weight_scale_inv")}
    for name, src in loader.tensors(path, shapes):
        shape, dtype = shapes.pop(name)
        if src.shape != shape or (src.dtype == torch.uint8) != (dtype == torch.uint8):
            raise ValueError(f"unexpected MiMo tensor {name}: {src.dtype} {tuple(src.shape)}")
        if (name in fp8) != (src.dtype == torch.float8_e4m3fn):
            raise ValueError(f"MiMo FP8 scales and weight disagree for {name}")
        weights[name].copy_(src)
    if shapes:
        raise ValueError(f"checkpoint lacks {next(iter(shapes))}")
    # Each packed layer has four [Q, K, V] chunks, including layers with
    # eight KV heads. The 3392 rows of a global chunk have 27 scales.
    for name, scales in weights.items():
        if not name.endswith(".weight_scale_inv"):
            continue
        matrix = weights[name.removesuffix("_scale_inv")]
        if ".qkv_proj." not in name:
            _expand(matrix, scales, 1)
            continue
        spec = specs[int(name.split(".")[2])]
        shards = c["num_key_value_heads"]
        _expand(matrix, scales, shards)
        parts = (spec.heads * spec.dim, spec.groups * spec.dim, spec.groups * spec.value_dim)
        chunks = matrix.unflatten(0, (shards, -1)).split([width // shards for width in parts], dim=1)
        matrix.copy_(torch.cat([part.flatten(0, 1) for part in chunks]))
    return weights


def _table(device):
    """One row per packed byte, low nibble first."""
    values = torch.tensor((*E2M1, *(-x for x in E2M1)), device=device, dtype=torch.float32)
    byte = torch.arange(256, device=device)
    return torch.stack((values[byte & 15], values[byte >> 4]), dim=1)


def _paired_linear(x, weight):
    # Preserve both cuBLAS algorithms while sharing the 48-layer traversal.
    return torch.cat([F.linear(part, weight) for part in x.split(512)])


def _swiglu(x, weights, name, table, linear=F.linear):
    def project(hidden, proj):
        key = name + proj + "_proj.weight"
        w = weights[key]
        if w.dtype == torch.uint8:
            scales = weights[key + "_scale"]
            blocks = table[w.long()].view(*scales.shape, 32)
            factors = torch.exp2(scales.float() - 127)
            w = (blocks * factors[..., None]).flatten(1).to(x.dtype)
        return linear(hidden, w)

    return project(F.silu(project(x, "gate")) * project(x, "up"), "down")


def _expert_views(weights, name, count, hidden, middle):
    """View each projection across the interleaved, arena-backed expert weights."""
    projections = []
    for proj, rows, cols in (("gate", middle, hidden), ("up", middle, hidden), ("down", hidden, middle)):
        pair = []
        for suffix, packing in (("weight", 2), ("weight_scale", 32)):
            matrices = [weights[f"{name}experts.{i}.{proj}_proj.{suffix}"] for i in range(count)]
            first = matrices[0]
            stride = matrices[1].storage_offset() - first.storage_offset()
            if stride < first.numel() or any(
                t.dtype != torch.uint8
                or not t.is_contiguous()
                or t.shape != (rows, cols // packing)
                or t.untyped_storage() is not first.untyped_storage()
                or t.storage_offset() != first.storage_offset() + i * stride
                for i, t in enumerate(matrices)
            ):
                return None
            pair.append(first.as_strided((count, *first.shape), (stride, *first.stride())))
        projections.append(tuple(pair))
    return tuple(projections)


def _projection_views(c, device, dtype, weights):
    if (
        device.type != "cuda"
        or dtype != torch.bfloat16
        or not c.get("quantization_config")
        or not any(c["moe_layer_freq"])
        or (c["hidden_size"], c["moe_intermediate_size"], c["n_routed_experts"], c["num_experts_per_tok"])
        != (4096, 2048, 256, 8)
        or os.environ.get("TRIO_REFERENCE_KERNELS")
        or torch.cuda.get_device_capability(device) != (10, 3)
    ):
        return {}
    layers = {}
    for i, sparse in enumerate(c["moe_layer_freq"]):
        if sparse:
            name = f"model.layers.{i}.mlp."
            matrices = _expert_views(weights, name, 256, 4096, 2048)
            gate = weights[name + "gate.weight"]
            if (
                matrices is not None
                and gate.is_cuda
                and all(t.device == gate.device for pair in matrices for t in pair)
            ):
                layers[i] = matrices
    return layers


def _decode_layers(c, device, dtype, weights, *, views=None):
    if views is None:
        views = _projection_views(c, device, dtype, weights)
    if not views:
        return {}
    try:
        from ..kernels.mimo_decode import _combine, decode
        from ..kernels.mimo_fused import bind
    except ImportError:
        return {}

    decode = bind(device, views, decode, _combine)
    return {i: (decode, matrices) for i, matrices in views.items()}


def _prefill_layers(c, device, dtype, weights, *, views=None, wide=False):
    if views is None:
        views = _projection_views(c, device, dtype, weights)
    if not views:
        return {}
    try:
        from ..kernels.mimo_prefill import prefill
    except ImportError:
        return {}
    try:
        from ..kernels import mimo_grouped
    except ImportError:
        mimo_grouped = None
    project = mimo_grouped.direct if mimo_grouped and mimo_grouped.supported(device, wide=wide) else prefill
    layers = {}
    for i, matrices in views.items():
        aligned = all(w.data_ptr() % 16 == 0 and w.stride(0) % 16 == 0 for w, _ in matrices)
        same_scale_stride = matrices[0][1].stride(0) == matrices[1][1].stride(0)
        layers[i] = (project if aligned and same_scale_stride else prefill, matrices)
    if mimo_grouped and any(fn is mimo_grouped.direct for fn, _ in layers.values()):
        mimo_grouped.warm_routes(device, wide=wide)
    return layers


def _mlp(x, weights, name, c, table, decoder=None, *, prefill=None, paired=False):
    linear = _paired_linear if paired else F.linear
    if name + "gate.weight" not in weights:
        return _swiglu(x, weights, name, table, linear)
    top = c["num_experts_per_tok"]
    scores = linear(x.float(), weights[name + "gate.weight"]).sigmoid()
    # The correction bias affects membership only.
    ids = (scores + weights[name + "gate.e_score_correction_bias"]).topk(top, sorted=False).indices
    if (
        decoder is not None
        and scores.shape == (1, 256)
        and ids.shape == (1, 8)
        and scores.is_cuda
        and top == 8
        and c["norm_topk_prob"]
        and c.get("routed_scaling_factor") is None
        and scores.dtype == torch.float32
        and scores.is_contiguous()
        and ids.is_contiguous()
        and (route := getattr(decoder[0], "route", None)) is not None
    ):
        decode, matrices = decoder
        ordered, mix = route(ids, scores)
        return decode(x, ordered, mix, matrices, ordered=True)
    mix = scores.gather(1, ids)
    if top > 1 and c["norm_topk_prob"]:
        mix = mix / (mix.sum(-1, keepdim=True) + 1e-20)
    if c.get("routed_scaling_factor") is not None:
        mix *= c["routed_scaling_factor"]
    if decoder is not None and len(x) == 1:
        decode, matrices = decoder
        return decode(x, ids, mix, matrices)
    if prefill is not None and 2 <= len(x) <= 1024:
        project, matrices = prefill
        if paired:
            return project(x, ids, mix, matrices, paired=True)
        return project(x, ids, mix, matrices)
    # Project all rows of each active expert together, without one-hot masks.
    counts = torch.bincount(ids.flatten(), minlength=scores.shape[1]).tolist()
    order = ids.flatten().argsort()
    rows = order // top
    factors = mix.flatten()[order, None]
    out = torch.zeros_like(x, dtype=torch.float32)
    offset = 0
    for expert, count in enumerate(counts):
        if count:
            span = slice(offset, offset + count)
            indices = rows[span]
            y = _swiglu(x.index_select(0, indices), weights, f"{name}experts.{expert}.", table)
            out.index_add_(0, indices, y * factors[span])
            offset += count
    return out.to(x.dtype)


@torch.inference_mode()
def _capture_experts(decoders, weights, c, table):
    """Capture in layer order for serial replay on the binding's worker.

    A step consumes each output before replaying the next graph. Concurrent
    calls on a single stepper would race on both the pool and input buffer.
    """
    if not decoders:
        return {}
    from ..graph import Captured

    pool = torch.cuda.graph_pool_handle()
    x = torch.zeros((1, c["hidden_size"]), device=table.device, dtype=torch.bfloat16)
    graphs = {}
    for i, decoder in decoders.items():
        run = partial(_mlp, weights=weights, name=f"model.layers.{i}.mlp.", c=c, table=table, decoder=decoder)
        graphs[i] = Captured(run, (x,), pool)
    # Finish Captured's initial replay before handing off to a worker stream.
    torch.cuda.synchronize(table.device)
    return graphs


class _WindowGraphs:
    """Capture consecutive SWA layers. Global attention keeps its exact changing K."""

    @torch.inference_mode()
    def __init__(self, model):
        from ..graph import Captured

        self.spec = spec = next(s for s in model.specs if s.window)
        self.x = model.local.new_zeros(1, model.c["hidden_size"])
        count = model.manifest.state_pages[1]
        self.rings = model.local.new_zeros(count, *model.local_shape)
        self.prior = torch.arange(spec.window - 1, device=model.device)
        self.write = self.prior.new_full((1,), spec.window - 1)
        self.angles = spec.angles(self.write)
        pool = torch.cuda.graph_pool_handle()
        self.runs = {}
        rings = iter(self.rings)
        rows = [(slice(0, 1), (0, self.prior, self.write), None)]
        first = 0
        while first < len(model.specs):
            if not model.specs[first].window:
                first += 1
                continue
            end = first
            layers = []
            while end < len(model.specs) and model.specs[end].window:
                layers.append((end, (next(rings),)))
                end += 1

            def run(x, layers=layers):
                for i, layer in layers:
                    x = model._block(x, i, layer, (), rows, self.angles, None)
                return x

            self.runs[first] = (end, Captured(run, (self.x,), pool))
            first = end
        torch.cuda.synchronize(model.device)

    def forward(self, model, x, slots, rows, angles, state):
        # Stage only live pages. Captures never address arena memory during
        # warmup and cannot pin a previous owner's page numbers.
        _, prior, write = rows[self.spec][0][1]
        self.prior.copy_(prior)
        self.write.copy_(write)
        for dst, src in zip(self.angles, angles[self.spec], strict=True):
            dst.copy_(src)
        pages = torch.tensor(state, device=model.device)
        chunks, offsets = pages // model.local.shape[1], pages % model.local.shape[1]
        self.rings.copy_(model.local[chunks, offsets])
        i = 0
        full = iter(model.layers)
        while i < len(model.specs):
            if i in self.runs:
                i, run = self.runs[i]
                self.x.copy_(x)
                x = run()
            else:
                spec = model.specs[i]
                x = model._block(x, i, next(full), slots, rows[spec], angles[spec], model.expert_graphs.get(i))
                i += 1
        model.local[chunks, offsets, write] = self.rings.index_select(1, write).squeeze(1)
        return x


@dataclass(frozen=True)
class Config:
    max_position: int
    eos: tuple[int, ...]


class MiMo(Stepper):
    def __init__(
        self, path, max_num_batched_tokens=512, *, dtype=torch.float32, tokens_per_page=4, compact_kv=False, eager=False
    ):
        if dtype not in (torch.float32, torch.bfloat16, torch.float16) or tokens_per_page <= 0:
            raise ValueError("expected floating point MiMo KV pages")
        self.path = Path(path)
        self.c = c = loader.config(self.path)
        if (
            c["model_type"] != "mimo_v2"
            or c["attention_projection_layout"] != "fused_qkv"
            or c.get("attention_bias")
            or c.get("tie_word_embeddings")
            or c.get("hidden_act", "silu") != "silu"
            or c.get("topk_method", "noaux_tc") != "noaux_tc"
            or c.get("scoring_func", "sigmoid") != "sigmoid"
            or c.get("n_shared_experts")
            or c["n_group"] != 1
            or c["topk_group"] != 1
            or (c.get("rope_parameters") or {}).get("rope_type", "default") != "default"
        ):
            raise ValueError("expected MiMo-V2 fused QKV and ungrouped sigmoid routing")
        quant = c.get("quantization_config")
        if quant and (
            quant.get("quant_method") != "fp8"
            or quant.get("weight_block_size") != [128, 128]
            or quant.get("store_dtype") != "mxfp4"
            or quant.get("mxfp4_block_size") != 32
            or c["hidden_size"] % 32
            or c["moe_intermediate_size"] % 32
        ):
            raise ValueError("expected FP8 projections and MXFP4 experts with blocks of 32")
        pattern = c["hybrid_layer_pattern"]
        if len(pattern) != c["num_hidden_layers"] or len(c["moe_layer_freq"]) != len(pattern) or set(pattern) - {0, 1}:
            raise ValueError("invalid MiMo hybrid layer pattern")
        if any(c["moe_layer_freq"]) and not 0 < c["num_experts_per_tok"] <= c["n_routed_experts"]:
            raise ValueError("invalid MiMo number of active experts")
        self.specs = [Attention.from_hf(c, local) for local in pattern]
        if quant and any(s.groups % c["num_key_value_heads"] for s in self.specs):
            raise ValueError("MiMo QKV shards must contain whole key/value heads")
        self.cfg = Config(c["max_position_embeddings"], (c["eos_token_id"],))
        self.dtype = dtype
        self.prefillers = {}
        self.paired_prefill = False
        self.decoders = {}
        self.expert_graphs = {}
        self.windows = None
        self.tpp = tokens_per_page
        # K and V have different widths, and SWA has twice as many KV heads.
        self.compact_kv = compact_kv
        self.eager = eager
        local = [s for s in self.specs if compact_kv and s.window]
        self.width = sum(spec.kv for spec in self.specs if not (compact_kv and spec.window))
        if compact_kv and (not local or not self.width):
            raise ValueError("compact MiMo KV needs both global and local layers")
        self.local_shape = (local[0].window, local[0].kv) if local else None
        size = self.width * dtype.itemsize
        self.manifest = Manifest(
            name="lm",
            autoregressive=True,
            max_num_batched_tokens=max_num_batched_tokens,
            kv_page_bytes=size * self.tpp,
            tokens_per_page=self.tpp,
            state_bytes_per_token=size,
            state_pages=(math.prod(self.local_shape) * dtype.itemsize, len(local)) if local else None,
            restores_prefix=compact_kv,
        )

    def warm_execution_thread(self):
        """Populate thread-local plans when a live worker steps outside the bind thread."""
        from ..kernels.mimo_online import warm_folded

        warm_folded(self.device)

    def bind(self, b: Binding):
        if self.manifest.kv_page_bytes > b.arena.chunk_bytes:
            raise ValueError("MiMo KV page exceeds one arena chunk, reduce tokens_per_page")
        # A rebind can disable capture or change the arena backing the weights.
        self.windows = None
        self.paired_prefill = False
        self.device = b.device
        self.weights = _load(self.path, b.arena, self.c, self.specs, self.dtype)
        self.table = _table(b.device)
        views = _projection_views(self.c, b.device, self.dtype, self.weights)
        self.decoders = _decode_layers(self.c, b.device, self.dtype, self.weights, views=views)
        self.expert_graphs = {} if self.eager else _capture_experts(self.decoders, self.weights, self.c, self.table)
        self.prefillers = _prefill_layers(
            self.c, b.device, self.dtype, self.weights, views=views, wide=self.manifest.max_num_batched_tokens > 512
        )
        if self.manifest.max_num_batched_tokens > 512 and self.compact_kv and self.prefillers:
            try:
                from ..kernels import mimo_grouped
            except ImportError:
                pass
            else:
                self.paired_prefill = all(fn is mimo_grouped.direct for fn, _ in self.prefillers.values())
                online = _online_prefill()
                if self.paired_prefill and self.manifest.max_num_batched_tokens == 1024:
                    # One real layer compiles the projection shared by all 47
                    # layers. Only warm the wide mode selected at bind.
                    _, matrices = next(iter(self.prefillers.values()))
                    mimo_grouped.warm_direct(b.device, matrices, paired=not online)
                if self.paired_prefill and online:
                    from ..kernels.mimo_online import warm

                    warm(b.device)
        self.rope = select("rope", b.device)
        self.norm = select("rms_norm", b.device)
        pages = b.arena.pages(b.kv_class, (self.tpp, self.width), self.dtype)
        self.ppc = pages.shape[1]
        self.layers = pages.split([s.kv for s in self.specs if not (self.compact_kv and s.window)], dim=-1)
        if self.compact_kv:
            self.local = b.arena.pages(b.state_class, self.local_shape, self.dtype)
        if (
            self.compact_kv
            and self.expert_graphs
            and all(i in self.decoders for i, spec in enumerate(self.specs) if spec.window)
        ):
            self.windows = _WindowGraphs(self)
        feed = b.arena.named.get("encoder.emit")
        self.feeds = b.arena.pages(feed, (self.c["hidden_size"],), torch.float32) if feed is not None else None

    def check_live_capacity(self, engine, graph: pipeline.Pipeline, *, limit: int) -> int:
        """Check arena bytes for one serial, snapshot-free stream before the first open.

        Use this graph and the same limit for every inject. Drain the stream before reopening.
        The buffer covers outstanding media. The encoder stride must cover cumulative media.
        This check does not reserve memory, enforce future limits or cover GPU workspace.
        """
        if not self.compact_kv or type(limit) is not int or not 0 < limit <= self.cfg.max_position:
            raise ValueError("expected compact MiMo and a valid live context limit")
        if (
            engine.next_id != 1
            or len(engine.arenas) != 1
            or len(engine.steppers) != 2
            or engine.steppers[1] is not self
        ):
            raise ValueError("check after binding the encoder and decoder in one arena, before opening any session")
        encoder = engine.steppers[0].manifest
        if (
            not encoder.stride
            or encoder.first
            or encoder.lookback
            or encoder.state_pages
            or encoder.emit_beside
            or self.feeds is None
        ):
            raise ValueError("expected a stateless media encoder")
        buffer = next((s.buffer for s in graph.inputs if s.name == "media"), 0)
        if type(buffer) is not int or buffer <= 0 or graph != pipeline.llm("lm", "encoder", buffer=buffer):
            raise ValueError("expected a live MiMo pipeline with a positive media buffer")

        # Each chunk holds whole pages of just one class. The last partial chunk cannot be shared.
        arena = engine.arena
        chunks = arena.chunks - engine.core.free_chunks()
        chunks += math.ceil(limit / (self.ppc * self.tpp))
        chunks += math.ceil(self.manifest.state_pages[1] / self.local.shape[1])
        chunks += math.ceil(buffer / self.feeds.shape[1])
        needed = chunks * arena.chunk_bytes
        if needed > arena.nbytes:
            raise MemoryError(f"live MiMo needs {needed} arena bytes for {limit} positions, got {arena.nbytes}")
        return needed

    def _session_layers(self, steps):
        """Resident pages belong to sessions. A restored prefix is read-only."""
        ppc = self.local.shape[1]
        count = self.manifest.state_pages[1]
        windows = [[] for _ in range(count)]
        for step in steps:
            state, restore = step.state, step.restore
            if len(state) != count or (restore and len(restore) != count):
                raise ValueError("invalid MiMo sliding state")
            for i, page in enumerate(state):
                ring = self.local[divmod(page, ppc)]
                if restore:
                    ring.copy_(self.local[divmod(restore[i], ppc)])
                windows[i].append(ring)
        local, full = iter(windows), iter(self.layers)
        return [next(local if s.window else full) for s in self.specs]

    def _attention(self, x, slots, layer, spec, name, rows, angles, *, paired=False):
        linear = _paired_linear if paired else F.linear
        qkv = linear(x, self.weights[name + "qkv_proj.weight"])
        q, k, v = qkv.split((spec.heads * spec.dim, spec.groups * spec.dim, spec.groups * spec.value_dim), dim=-1)
        q, k = (t.view(len(x), -1, spec.dim) for t in (q, k))
        d = spec.rotary
        qr, kr = self.rope(q[..., :d], k[..., :d], *angles)
        q[..., :d], k[..., :d] = qr, kr
        scale = self.c.get("attention_value_scale")
        if scale is not None:
            v.mul_(scale)
        current = qkv[:, -spec.kv :]
        sink = self.weights.get(name + "attention_sink_bias")
        if self.compact_kv and spec.window:
            if (
                self.paired_prefill
                and _online_prefill()
                and 512 < len(q) <= 1024
                and len(layer) == 1
                and len(rows[0][1][1]) == 127
                and (spec.window, spec.heads, spec.groups, spec.dim, spec.value_dim) == (128, 64, 8, 192, 128)
                and sink is not None
                and sink.is_contiguous()
                and sink.shape == (64,)
                and q.stride() == (14848, 192, 1)
                and sink.dtype == q.dtype == torch.bfloat16
                and not torch.are_deterministic_algorithms_enabled()
                and not torch.cuda.is_current_stream_capturing()
            ):
                from ..kernels.mimo_online import sliding

                return linear(sliding(q, current, layer[0], rows, sink), self.weights[name + "o_proj.weight"])
            result = []
            for span, (i, prior, write), mask in rows:
                # Read the previous tail before writing a tile of up to one
                # window. A full prefill can wrap the same ring many times.
                ring = layer[i]
                if not slots and ring.is_cuda and ring.shape == (128, 2560):
                    # Only _WindowGraphs uses empty global slots. Its private staging
                    # ring always supplies 127 prior rows and one disjoint write.
                    from ..kernels.mimo_decode import append_window

                    kv = append_window(ring, prior, write, current)
                else:
                    kv = torch.cat((ring[prior], current[span]))
                    ring[write] = current[span]
                result.append(_attend(q[span], kv, spec, mask, sink))
        else:
            layer[slots] = current
            if self.decoders and len(q) == 1 and not spec.window and spec.kv == 1280:
                from ..kernels.mimo_decode import gather, project

                address = rows[0][1]
                n = address[0].numel()
                product = _global_pv(n)
                supported = (
                    (spec.heads, spec.groups, spec.dim, spec.value_dim) == (64, 4, 192, 128)
                    and sink is None
                    and torch.__version__ == "2.14.0+cu130"
                    and torch.version.cuda == "13.0"
                    and torch.cuda.get_device_name(q.device).startswith("NVIDIA B300")
                    and not torch.are_deterministic_algorithms_enabled()
                    and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                    and not os.environ.get("CUBLAS_WORKSPACE_CONFIG")
                )
                if (
                    supported
                    and 61441 <= n <= 524288
                    and os.environ.get("TRIO_MIMO_PAGED_DECODE") == "1"
                    and q.dtype == layer.dtype == torch.bfloat16
                    and layer.stride(-1) == 1
                    and q.is_contiguous()
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    from ..kernels.mimo_decode import paged_decode

                    result = [paged_decode(q, layer, address)]
                elif supported and product is not None:
                    scores, values = project(q, layer, address)
                    weights = F.softmax(scores.mul_(spec.dim**-0.5), dim=-1, dtype=torch.float32).to(q.dtype)
                    result = [product(weights, values)]
                else:
                    result = [_attend(q, gather(layer, address), spec, None, sink)]
            else:
                result = []
                for span, address, mask in rows:
                    if self.decoders and self.compact_kv and 512 < len(q) <= 1024 and spec.kv == 1280:
                        kv = _read_prefill(layer, address)
                    else:
                        kv = layer[address]
                    result.append(_attend(q[span], kv, spec, mask, sink, bounded=self.compact_kv))
        return linear(torch.cat(result), self.weights[name + "o_proj.weight"])

    def _block(self, x, i, layer, slots, rows, angles, graph, *, paired=False):
        name = f"model.layers.{i}."
        w, eps = self.weights, self.c["layernorm_epsilon"]
        h = self.norm(x, w[name + "input_layernorm.weight"], eps)
        x = x + self._attention(h, slots, layer, self.specs[i], name + "self_attn.", rows, angles, paired=paired)
        h = self.norm(x, w[name + "post_attention_layernorm.weight"], eps)
        if graph is not None:
            graph.inputs[0].copy_(h)
            return x + graph()
        return x + _mlp(
            h, w, name + "mlp.", self.c, self.table, self.decoders.get(i), prefill=self.prefillers.get(i), paired=paired
        )

    @torch.inference_mode()
    def forward(self, batch: ArBatch, feeds=(), *, steps=()):
        if batch.hole is not None:
            raise ValueError("MiMo does not support skipping a span of cached positions")
        w = self.weights
        x = w["model.embed_tokens.weight"][batch.input_ids.clamp(min=0)]
        if feeds:
            if self.feeds is None:
                raise ValueError("MiMo media embeddings require an encoder")
            ppc = self.feeds.shape[1]
            ids = torch.tensor(feeds, device=self.feeds.device)
            x[batch.input_ids < 0] = self.feeds[ids // ppc, ids % ppc].to(x)
        slots = batch.slots.unbind(1)
        lengths, offsets = batch.seq_lens.tolist(), batch.cu_seqlens_q.tolist()
        rows = {
            s: list(_rows(batch, lengths, offsets, self.ppc, self.tpp, s.window, self.compact_kv))
            for s in set(self.specs)
        }
        if self.decoders and (len(x) == 1 or (self.compact_kv and 512 < len(x) <= 1024)):
            # _rows bounds the inner two indices with modulo. Validate the
            # chunk IDs once before handing the shared addresses to Triton.
            for spec, spans in rows.items():
                if not spec.window and spec.kv == 1280:
                    for _, address, _ in spans:
                        chunk = address[0]
                        torch._assert_async(((chunk >= 0) & (chunk < len(self.layers[0]))).all())
        # A one-row tail would have used the separate decode kernels.
        paired = self.paired_prefill and len(lengths) == 1 and 514 <= len(x) <= 1024 and not _online_prefill()
        angles = {s: s.angles(batch.positions) for s in rows}
        eps = self.c["layernorm_epsilon"]
        if (
            self.windows is not None
            and len(x) == len(steps) == 1
            and lengths[0] >= self.windows.spec.window
            and not steps[0].restore
            and len(steps[0].state) == self.manifest.state_pages[1]
        ):
            x = self.windows.forward(self, x, slots, rows, angles, steps[0].state)
        else:
            layers = self._session_layers(steps) if self.compact_kv else self.layers
            for i, (spec, layer) in enumerate(zip(self.specs, layers, strict=True)):
                graph = self.expert_graphs.get(i) if len(x) == 1 else None
                x = self._block(x, i, layer, slots, rows[spec], angles[spec], graph, paired=paired)
        if not batch.sampling.rows:
            return None
        h = self.norm(x[batch.logits_idx], w["model.norm.weight"], eps)
        return F.linear(h, w["lm_head.weight"]).float()

    @torch.inference_mode()
    def step(self, steps):
        batch = ArBatch.build(steps, self.tpp, self.ppc, self.device)
        feeds = [p for step in steps for p in step.embeds]
        logits = self.forward(batch, feeds, steps=steps) if self.compact_kv else self.forward(batch, feeds)
        sampling = batch.sampling
        out = [None] * len(steps)
        if sampling.rows:
            penalize(logits, sampling)
            for row, token in zip(sampling.rows, sample(logits, sampling).tolist(), strict=True):
                out[row] = token
        return out
