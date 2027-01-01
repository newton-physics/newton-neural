# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Jingyu Zhou, Chenyang Zhou, Anka He Chen

"""Fuse the encoder, graph block and heads of the deployed deformable optimizer.

Adapted from zhojyu/nedo nn/fused.py at b857e45. Preserve Newton's FP32
residual stream, layer norms and neighbor reductions. Only linear layers
use the selected product precision. G12 uses only local messages and fuses
both per-vertex heads into the update kernel.
The regular Torch path remains the reference.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    import triton.language.extra.cuda.libdevice as libdevice
except ModuleNotFoundError as error:
    if error.name != "triton":
        raise
    triton = tl = libdevice = None


def _jit(function):
    """Allow package discovery on hosts without Triton."""
    return triton.jit(function) if triton is not None else None


@_jit
def _tile(W, k0, K: tl.constexpr, N: tl.constexpr):
    k = k0 + tl.arange(0, K)
    n = tl.arange(0, N)
    return tl.load(W + k[:, None] * N + n[None, :])


@_jit
def _dot(a, b, acc=None):
    # Small encoder errors can propagate through the entire one-ring. Keep IEEE
    # products here and opt into TF32 explicitly for the wider projections.
    if a.dtype == tl.float32:
        return tl.dot(a, b, acc, input_precision="ieee")
    else:
        return tl.dot(a, b, acc)


@_jit
def _linear_tile(xa, xb, W_TILE, B, n0, N: tl.constexpr, TENSOR_CORES: tl.constexpr = False):
    # Use TF32 for the MLP and wide head projections. Keep the encoders, neighbor
    # projection and final three-channel readout on the sensitive path.
    if TENSOR_CORES:
        acc = tl.dot(xa, _tile(W_TILE, 0, 64, N))
        acc = tl.dot(xb, _tile(W_TILE, 64, 32, N), acc)
    else:
        acc = _dot(xa, _tile(W_TILE, 0, 64, N))
        acc = _dot(xb, _tile(W_TILE, 64, 32, N), acc)
    return acc + tl.load(B + n0 + tl.arange(0, N))[None, :]


@_jit
def _normalize(a, b, EPS: tl.constexpr):
    mean = (tl.sum(a, 1) + tl.sum(b, 1)) * (1.0 / 96.0)
    a = a - mean[:, None]
    b = b - mean[:, None]
    variance = (tl.sum(a * a, 1) + tl.sum(b * b, 1)) * (1.0 / 96.0)
    scale = 1.0 / tl.sqrt(variance + EPS)
    return a * scale[:, None], b * scale[:, None]


@_jit
def _silu(x):
    return x * tl.sigmoid(x)


@_jit
def _gelu(x):
    return 0.5 * x * (1.0 + libdevice.erf(x * 0.7071067811865476))


@_jit
def _affine_norm(a, b, gamma, beta):
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    a, b = _normalize(a.to(tl.float32), b.to(tl.float32), 1.0e-5)
    a = a * tl.load(gamma + ca)[None, :] + tl.load(beta + ca)[None, :]
    b = b * tl.load(gamma + cb)[None, :] + tl.load(beta + cb)[None, :]
    return a, b


@_jit
def _linear(a, b, weights, bias, TENSOR_CORES: tl.constexpr = False):
    x = _linear_tile(a, b, weights, bias, 0, 64, TENSOR_CORES)
    y = _linear_tile(a, b, weights + 6144, bias, 64, 32, TENSOR_CORES)
    return x.to(weights.dtype.element_ty), y.to(weights.dtype.element_ty)


@_jit
def _activate(a, b):
    return _silu(a.to(tl.float32)).to(a.dtype), _silu(b.to(tl.float32)).to(b.dtype)


@_jit
def _encode(
    X,
    W1,
    B1,
    W2,
    B2,
    GAMMA,
    BETA,
    S1,
    SB1,
    S2,
    SB2,
    H,
    V,
    N,
    CHANNELS: tl.constexpr,
    BM: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    col = tl.arange(0, 32)
    keep = (rows < N)[:, None]
    x = tl.load(X + rows[:, None] * CHANNELS + col[None, :], keep & (col < CHANNELS)[None, :], 0).to(
        W1.dtype.element_ty
    )
    a = _dot(x, _tile(W1, 0, 32, 64)) + tl.load(B1 + ca)[None, :]
    b = _dot(x, _tile(W1 + 2048, 0, 32, 32)) + tl.load(B1 + cb)[None, :]
    a, b = _activate(a.to(W1.dtype.element_ty), b.to(W1.dtype.element_ty))
    a, b = _linear(a, b, W2, B2)
    tl.store(H + rows[:, None] * 96 + ca[None, :], a, keep)
    tl.store(H + rows[:, None] * 96 + cb[None, :], b, keep)
    a, b = _linear(a, b, S1, SB1)
    a, b = _activate(a, b)
    a, b = _linear(a, b, S2, SB2)
    a, b = _affine_norm(a, b, GAMMA, BETA)
    tl.store(V + rows[:, None] * 96 + ca[None, :], a, keep)
    tl.store(V + rows[:, None] * 96 + cb[None, :], b, keep)


@_jit
def _update(
    H,
    V,
    NEIGHBORS,
    DEGREE,
    INV,
    P,
    BP,
    G2,
    B2,
    W3,
    B3,
    W4,
    B4,
    GO,
    BO,
    DW,
    DB,
    DP,
    DBIAS,
    SW,
    SB,
    SP,
    SBIAS,
    NEW_SCALE,
    OUT,
    N,
    PADDED: tl.constexpr,
    BM: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    keep = (rows < N)[:, None]
    ma = tl.full((BM, 64), 0.0, tl.float32)
    mb = tl.full((BM, 32), 0.0, tl.float32)
    for slot in range(tl.load(DEGREE + pid)):
        source = tl.load(NEIGHBORS + slot * PADDED + rows)
        valid = (source < N)[:, None]
        ma += tl.load(V + source[:, None] * 96 + ca[None, :], valid, 0).to(tl.float32)
        mb += tl.load(V + source[:, None] * 96 + cb[None, :], valid, 0).to(tl.float32)

    inverse = tl.load(INV + rows, rows < N, 0)[:, None]
    ra, rb = _linear((ma * inverse).to(W3.dtype.element_ty), (mb * inverse).to(W3.dtype.element_ty), P, BP)
    ra = ra.to(tl.float32) + tl.load(H + rows[:, None] * 96 + ca[None, :], keep, 0)
    rb = rb.to(tl.float32) + tl.load(H + rows[:, None] * 96 + cb[None, :], keep, 0)
    xa, xb = _affine_norm(ra, rb, G2, B2)
    xa, xb = xa.to(W3.dtype.element_ty), xb.to(W3.dtype.element_ty)
    ha = tl.full((BM, 64), 0.0, tl.float32)
    hb = tl.full((BM, 32), 0.0, tl.float32)
    for chunk in range(6):
        t = _linear_tile(xa, xb, W3 + chunk * 6144, B3, chunk * 64, 64, True)
        t = _gelu(t.to(W3.dtype.element_ty).to(tl.float32)).to(W3.dtype.element_ty)
        ha = tl.dot(t, _tile(W4 + chunk * 4096, 0, 64, 64), ha)
        hb = tl.dot(t, _tile(W4 + 24576 + chunk * 2048, 0, 64, 32), hb)
    ra += (ha + tl.load(B4 + ca)[None, :]).to(W3.dtype.element_ty)
    rb += (hb + tl.load(B4 + cb)[None, :]).to(W3.dtype.element_ty)
    a, b = _affine_norm(ra, rb, GO, BO)
    # G12's per-node head, without materializing another N x 96 activation.
    da, db = _linear(a.to(DW.dtype.element_ty), b.to(DW.dtype.element_ty), DW, DB, True)
    da, db = _activate(da, db)
    direction = _linear_tile(da, db, DP, DBIAS, 0, 16).to(DW.dtype.element_ty)
    cols = tl.arange(0, 16)
    raw = direction.to(tl.float32)
    sa, sb = _linear(a.to(SW.dtype.element_ty), b.to(SW.dtype.element_ty), SW, SB, True)
    sa, sb = _activate(sa, sb)
    scale = _linear_tile(sa, sb, SP, SBIAS, 0, 16).to(SW.dtype.element_ty)
    tl.store(NEW_SCALE + rows[:, None] + cols[None, :], scale, keep & (cols == 0)[None, :])
    radius = tl.maximum(tl.sqrt(tl.sum(raw * raw, 1)), 1.0e-6)
    result = raw * (libdevice.asinh(radius) / radius)[:, None]
    tl.store(OUT + rows[:, None] * 3 + cols[None, :], result, keep & (cols < 3)[None, :])


def _pack(linear, rows=96):
    # The kernels consume consecutive output tiles of 64, then 32 for a 96-wide layer.
    # Pad the encoder input to one 32-channel tile only when packing its weights.
    # G12 appends three zero position channels to every sender. Omit their weights.
    w = linear.weight.detach().T[:rows]
    if len(w) < rows:
        w = torch.nn.functional.pad(w, (0, 0, 0, rows - len(w)))
    if w.shape[1] == 384:
        tiles = w.reshape(96, 6, 64).transpose(0, 1).contiguous()
    else:
        tiles = torch.cat((w[:, :64].reshape(-1), w[:, 64:].reshape(-1)))
    return [tiles, linear.bias.detach().float()]


def _pack_head(head):
    pad = 16 - head[2].out_features
    w = torch.nn.functional.pad(head[2].weight.detach().T, (0, pad)).contiguous()
    b = torch.nn.functional.pad(head[2].bias.detach().float(), (0, pad))
    return [*_pack(head[0]), w, b]


def _norm(layer):
    return [layer.weight.detach().float(), layer.bias.detach().float()]


class FusedBlock:
    """Static weights and neighborhood for one captured solver instance."""

    @torch.no_grad()
    def __init__(self, network, graph, max_degree):
        n = len(graph.row_ptr) - 1
        fp32_weights = network.input_encoder[0].weight.dtype == torch.float32
        self.block = 32 if fp32_weights or n < 12000 else 64
        self.warps = 4 if fp32_weights else self.block // 16
        self.encoder_block = 32 if fp32_weights else 64
        self.stages = 1 if fp32_weights else 3
        padded = triton.cdiv(n, self.block) * self.block
        counts = graph.row_ptr.diff()
        rows = graph.target
        slots = torch.arange(len(rows), device=rows.device) - graph.row_ptr[rows]
        # Transpose CSR for coalesced gathers. Each tile loops over its own maximum
        # degree. The sentinel n masks both missing neighbors and the final partial tile.
        neighbors = torch.full((max_degree, padded), n, device=rows.device, dtype=torch.int32)
        neighbors[slots, rows] = graph.source.int()
        degrees = torch.nn.functional.pad(counts.int(), (0, padded - n)).view(-1, self.block).amax(1)
        inverse = graph.inv_degree.flatten()
        encoder = network.input_encoder
        b = network.blocks[0]
        self.encoder = _pack(encoder[0], 32) + _pack(encoder[2])
        self.encoder += _norm(b.norm1)
        self.update = [neighbors, degrees, inverse, *_pack(b.projection), *_norm(b.norm2)]
        self.update += _pack(b.mlp[0]) + _pack(b.mlp[2], 384) + _norm(network.output_norm)

        self.hidden = torch.empty((n, 96), device=rows.device, dtype=torch.float32)
        self.values = torch.empty_like(self.hidden)
        self.output = self.hidden.new_empty((n, 3))
        self.new_scale = self.hidden.new_empty((n, 1))
        self.update += _pack_head(network.direction_head)
        scale = network.scale_head
        sender = network.position_encoder
        self.encoder += _pack(sender[0]) + _pack(sender[2])
        self.update += _pack_head(scale)

    def __call__(self, features):
        n = len(features)
        _encode[(triton.cdiv(n, self.encoder_block),)](
            features,
            *self.encoder,
            self.hidden,
            self.values,
            n,
            features.shape[1],
            self.encoder_block,
            num_warps=4,
            num_stages=self.stages,
        )
        blocks = triton.cdiv(n, self.block)
        _update[(blocks,)](
            self.hidden,
            self.values,
            *self.update,
            self.new_scale,
            self.output,
            n,
            blocks * self.block,
            self.block,
            num_warps=self.warps,
            num_stages=self.stages,
        )
        return self.output, self.new_scale


def prepare_fused(network, graph, precision, backend):
    """Resolve the inference backend before the first step, with no graph-time device reads."""
    device = graph.source.device
    supported = (
        triton is not None
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and precision.value in ("fp16", "bf16", "tf32")
        and len(network.blocks) == 1
        and graph.node_count > 0
    )
    if not network.per_vertex:
        if (
            supported
            and network.fully_local
            and network.width == 256
            and network.input_size == 46
            and precision.value in ("fp16", "tf32")
        ):
            from .fused_rigid import FusedRigid  # noqa: PLC0415

            return FusedRigid(network, graph)
        if backend == "fused":
            raise ValueError(
                "Fused NeDO rigid needs Triton on CUDA SM80+, fp16/tf32 and local 46-input, width-256 weights."
            )
        return None
    if supported and network.width == 96:
        degree = int(graph.row_ptr.diff().max())
        if degree <= 64:
            return FusedBlock(network, graph, degree)
    if backend == "fused":
        raise ValueError(
            "Fused NeDO deformable needs Triton on CUDA SM80+, fp16/bf16/tf32, "
            "G12 weights and at most 64 neighbors including self."
        )
    return None
