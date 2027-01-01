# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run the fully local rigid network with static buffers and fused CUDA kernels.

The 256-channel block is too wide for the G12 kernel. Tile the output channels
of the linear layers and fuse each activation into the preceding product.
"""

from __future__ import annotations

import torch

from .fused import _gelu, _jit, _silu, libdevice, tl, triton


@_jit
def _linear(
    X,
    W,
    B,
    Y,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    ACT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for i in range(tl.cdiv(K, BK)):
        k = i * BK + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), 0.0)
        w = tl.load(W + cols[:, None] * K + k[None, :], k[None, :] < K, 0.0)
        if W.dtype.element_ty == tl.float32:
            # Tensor cores truncate FP32 inputs. Round first, as for the packed weights.
            x = tl.inline_asm_elementwise(
                "cvt.rna.tf32.f32 $0, $1;", constraints="=r,f", args=[x], dtype=tl.float32, is_pure=True, pack=1
            )
        acc = tl.dot(x.to(w.dtype), tl.trans(w), acc)
    y = (acc + tl.load(B + cols)[None, :]).to(W.dtype.element_ty)
    if ACT == "silu":
        y = _silu(y.to(tl.float32))
    elif ACT == "gelu":
        y = _gelu(y.to(tl.float32))
    tl.store(Y + rows[:, None] * N + cols[None, :], y, rows[:, None] < M)


@_jit
def _norm(X, R, G, B, Y):
    c = tl.arange(0, 256)
    i = tl.program_id(0) * 256 + c
    x = tl.load(X + i).to(tl.float32)
    if R is not None:
        x += tl.load(R + i)
        tl.store(R + i, x)
    x -= tl.sum(x, 0) / 256.0
    x *= tl.rsqrt(tl.sum(x * x, 0) / 256.0 + 1.0e-5)
    tl.store(Y + i, x * tl.load(G + c) + tl.load(B + c))


@_jit
def _gather(X, PTR, SRC, INV, Y):
    row = tl.program_id(0)
    c = tl.arange(0, 256)
    acc = tl.full((256,), 0.0, tl.float32)
    for i in range(tl.load(PTR + row), tl.load(PTR + row + 1)):
        acc += tl.load(X + tl.load(SRC + i) * 256 + c)
    tl.store(Y + row * 256 + c, acc * tl.load(INV + row))


@_jit
def _readout(X, W, B, D, S):
    # The first six rows project the direction features, the final two project
    # scale features. Compress translation and rotation as separate 3-vectors.
    row = tl.program_id(0)
    k = tl.arange(0, 256)
    c = tl.arange(0, 8)
    x = tl.load(X + row * 512 + k[None, :] + tl.where(c < 6, 0, 256)[:, None])
    w = tl.load(W + c[:, None] * 256 + k[None, :])
    raw = (tl.sum(x.to(tl.float32) * w.to(tl.float32), 1) + tl.load(B + c)).to(w.dtype).to(tl.float32)
    tl.store(S + row * 2 + c - 6, raw, c >= 6)
    sq = raw * raw
    t = tl.maximum(tl.sqrt(tl.sum(tl.where(c < 3, sq, 0.0), 0)), 1.0e-6)
    r = tl.maximum(tl.sqrt(tl.sum(tl.where((c >= 3) & (c < 6), sq, 0.0), 0)), 1.0e-6)
    direction = raw * tl.where(c < 3, libdevice.asinh(t) / t, libdevice.asinh(r) / r)
    tl.store(D + row * 6 + c, direction, c < 6)


def _pack(*layers):
    """Combine independent projections that take the same input. Keep the reference weights intact."""
    weight = torch.cat([layer.weight for layer in layers]) if len(layers) > 1 else layers[0].weight
    bias = torch.cat([layer.bias for layer in layers]) if len(layers) > 1 else layers[0].bias
    if weight.dtype == torch.float32:
        # Round finite FP32 weights to 10 mantissa bits, ties away from zero.
        # The narrow output projections bypass this packing and stay in FP32.
        weight = ((weight.view(torch.int32) + (1 << 12)) & (-1 << 13)).view(torch.float32)
    return weight, bias


class FusedRigid:
    """Prepack both local heads and reuse the large intermediate tensors."""

    @torch.no_grad()
    def __init__(self, network, graph):
        self.n = n = graph.node_count
        self.graph = graph
        self.encoder = (_pack(network.input_encoder[0]), _pack(network.input_encoder[2]))
        self.sender = (_pack(network.sender_encoder[0]), _pack(network.sender_encoder[2]))
        block = network.blocks[0]
        self.projection = _pack(block.projection)
        self.mlp = (_pack(block.mlp[0]), _pack(block.mlp[2]))
        self.norm1, self.norm2, self.output_norm = block.norm1, block.norm2, network.output_norm
        direction, scale = network.direction_head, network.scale_head
        self.heads = _pack(direction[0], scale[0])
        self.readout = (
            torch.cat((direction[2].weight, scale[2].weight)),
            torch.cat((direction[2].bias, scale[2].bias)),
        )
        # Small scenes need more independent tiles. Larger tiles reuse weights across bodies.
        self.tile = (16, 32) if n <= 256 else (32, 64) if n < 2048 else (64, 64)
        w = network.input_encoder[0].weight
        self.hidden = w.new_empty((n, 256), dtype=torch.float32)
        self.messages = torch.empty_like(self.hidden)
        self.a = w.new_empty((n, 256))
        self.b = torch.empty_like(self.a)
        self.wide = w.new_empty((n, 1024))
        self.head = w.new_empty((n, 512))
        self.direction = self.hidden.new_empty((n, 6))
        self.scale = self.hidden.new_empty((n, 2))

    def _project(self, x, layer, y, act="none"):
        w, b = layer
        n, k = w.shape
        bm, bn = self.tile
        _linear[(triton.cdiv(self.n, bm), n // bn)](
            x, w, b, y, self.n, k, n, act, bm, bn, 32, num_warps=2 if bm == 16 else 4
        )

    def __call__(self, features):
        grid = (self.n,)
        self._project(features, self.encoder[0], self.a, "silu")
        self._project(self.a, self.encoder[1], self.hidden)
        self._project(self.hidden, self.sender[0], self.a, "silu")
        self._project(self.a, self.sender[1], self.b)
        _norm[grid](self.b, None, self.norm1.weight, self.norm1.bias, self.messages, num_warps=1)
        g = self.graph
        _gather[grid](self.messages, g.row_ptr, g.source, g.inv_degree, self.a, num_warps=1)
        self._project(self.a, self.projection, self.b)
        _norm[grid](self.b, self.hidden, self.norm2.weight, self.norm2.bias, self.a, num_warps=1)
        self._project(self.a, self.mlp[0], self.wide, "gelu")
        self._project(self.wide, self.mlp[1], self.b)
        _norm[grid](self.b, self.hidden, self.output_norm.weight, self.output_norm.bias, self.a, num_warps=1)
        self._project(self.a, self.heads, self.head, "silu")
        _readout[grid](self.head, *self.readout, self.direction, self.scale, num_warps=2)
        return self.direction, self.scale
