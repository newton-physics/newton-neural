# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``NeDONetwork``: the trained network of both NeDO optimizers, with its node graph.

This serves NeDO rigid (6 + 12 ``history_window`` inputs, width 192 or 256, 6 outputs, two step scales: translation
and rotation) and NeDO deformable (3 + 6 ``history_window`` inputs and one more for a network that reads the
gradient size, width 96, 3 outputs, one step scale). Its parameter names are the keys of the training files, so
the weights of a training load unchanged.
All group operations are index based (scatter and gather), so the nodes of a normalisation group need not be
contiguous.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

Tensor = torch.Tensor

RIGID_WIDTHS = (192, 256)

SOFT_CLIP = 10.0
"""Every network input ``x`` is limited smoothly to ``SOFT_CLIP tanh(x / SOFT_CLIP)``."""

SCALE_RESPONSE = ("original", "log_reciprocal")
"""Values of ``scale_response``: how the output ``c`` of the scale head changes the log step scale in one iteration.
``"original"`` adds ``2 tanh(c / 2) - 1``, a value in (-3, 1). ``"log_reciprocal"`` adds
``sign(c) log(1 + log(1 + |c|))``: the same size for a longer and for a shorter step, and no bound."""


def group_sum(value: Tensor, group: Tensor, group_count: int) -> Tensor:
    """Sum of the rows of ``value`` [N, ...] per group -> [G, ...]; one scatter-add."""
    out = torch.zeros((group_count, *value.shape[1:]), dtype=value.dtype, device=value.device)
    return out.index_add_(0, group, value)


class Graph:
    """Directed edges of a node graph (both directions of every pair plus self loops), the inverse in-degree and
    the normalisation groups. Built once per model by ``bind``; plain tensors, no parameters."""

    def __init__(self, pairs: Tensor, node_count: int, group: Tensor, free: Tensor):
        """``pairs`` [M, 2] undirected node pairs; ``group`` [N] group of each node; ``free`` [N] bool."""
        device = group.device
        pairs = pairs.to(device=device, dtype=torch.long).reshape(-1, 2)
        loops = torch.arange(node_count, device=device)
        source = torch.cat((pairs[:, 0], pairs[:, 1], loops))
        target = torch.cat((pairs[:, 1], pairs[:, 0], loops))
        order = torch.argsort(target, stable=True)  # CSR by target, as the graph of the training
        self.source = source[order].contiguous()
        self.target = target[order].contiguous()
        degree = torch.bincount(self.target, minlength=node_count)
        self.row_ptr = torch.cat((degree.new_zeros(1), degree.cumsum(0))).contiguous()
        self.inv_degree = (1.0 / degree.clamp_min(1).to(torch.float32))[:, None]
        self.node_count = int(node_count)
        self.group = group.to(torch.long).contiguous()
        self.group_count = int(self.group.max()) + 1 if node_count else 0
        self.free = free.to(torch.bool)
        self.free_count = group_sum(self.free.to(torch.float32), self.group, self.group_count)
        nodes = torch.bincount(self.group, minlength=self.group_count).clamp_min(1)
        self.inv_group_size = (1.0 / nodes.to(torch.float32))[:, None]

    def neighbour_mean(self, value: Tensor) -> Tensor:
        """Mean of ``value`` [N, W] over the in-neighbours of each node (self loop included)."""
        out = torch.zeros_like(value).index_add_(0, self.target, value[self.source])
        return out * self.inv_degree.to(value.dtype)

    def group_mean(self, value: Tensor) -> Tensor:
        """Mean of ``value`` [N, W] over all nodes of each group -> [G, W]."""
        return group_sum(value, self.group, self.group_count) * self.inv_group_size.to(value.dtype)


class _MeanBlock(nn.Module):
    """``x += projection(mean of norm1(x) over the neighbours)``; ``x += mlp(norm2(x))``."""

    def __init__(self, width: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))


class NeDONetwork(nn.Module):
    """Encoder, ``depth`` neighbour-mean blocks, output norm, a direction head and a step-scale head.

    Args:
        input_size: Numbers per node (deformable: 3 + 6 ``history_window``, and one more with the gradient size;
            rigid: 6 + 12 ``history_window``).
        width: Hidden width.
        vector_size: Outputs of the direction head per node (3 or 6).
        scale_size: Outputs of the scale head per group: 1 (one step scale, NeDO deformable) or 2 (one for the
            translation and one for the rotation of a body, NeDO rigid).
        depth: Number of blocks.
        initial_scale: Start step scale [m]; with two step scales, that of the translation.
        history_window: Number of earlier iterations whose gradient and update the network reads.
        initial_rotational_scale: NeDO rigid only: start step scale of the rotation [rad]. ``None`` for a network
            with one step scale.
        scale_carry_ratio: NeDO rigid only; the optimizer applies it. At the start of a time step a step scale
            that the last step left outside ``[initial / ratio, initial * ratio]`` moves to the nearer bound.
            ``None`` for a network with one step scale.
        scale_response: One of :data:`SCALE_RESPONSE`, the value that the network trained with. A network with one
            step scale has ``"original"`` only.
    """

    def __init__(
        self,
        input_size: int,
        width: int,
        vector_size: int,
        scale_size: int,
        depth: int = 1,
        initial_scale: float = 1.0e-4,
        history_window: int = 1,
        initial_rotational_scale: float | None = None,
        scale_carry_ratio: float | None = None,
        scale_response: str = "original",
    ):
        super().__init__()
        if scale_response not in SCALE_RESPONSE:
            raise ValueError(f"scale_response must be one of {SCALE_RESPONSE}, got {scale_response!r}")
        if scale_response != "original" and scale_size != 2:
            raise ValueError("only a network with two step scales has a scale_response other than 'original'")
        self.scale_response = scale_response
        if (scale_size == 2) != (initial_rotational_scale is not None) or (scale_size == 2) != (
            scale_carry_ratio is not None
        ):
            raise ValueError("a network with two step scales, and no other, has a rotational scale and a carry ratio")
        self.history_window = history_window
        self.initial_rotational_scale = None if initial_rotational_scale is None else float(initial_rotational_scale)
        self.scale_carry_ratio = None if scale_carry_ratio is None else float(scale_carry_ratio)
        self.input_size, self.width, self.vector_size, self.scale_size = input_size, width, vector_size, scale_size
        self.depth = depth
        self.initial_scale = float(initial_scale)
        self.input_encoder = nn.Sequential(nn.Linear(input_size, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(_MeanBlock(width) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, vector_size))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, scale_size))

    @property
    def initial_log_scale(self) -> list[float]:
        """Logarithm of each start step scale, ``scale_size`` values."""
        if self.initial_rotational_scale is None:
            return [math.log(self.initial_scale)]
        return [math.log(self.initial_scale), math.log(self.initial_rotational_scale)]

    def settings(self) -> dict[str, Any]:
        """The constructor arguments as plain data; a checkpoint stores them and ``NeDONetwork(**settings)``
        rebuilds the network."""
        return {
            "input_size": self.input_size,
            "width": self.width,
            "vector_size": self.vector_size,
            "scale_size": self.scale_size,
            "depth": self.depth,
            "initial_scale": self.initial_scale,
            "history_window": self.history_window,
            "initial_rotational_scale": self.initial_rotational_scale,
            "scale_carry_ratio": self.scale_carry_ratio,
            "scale_response": self.scale_response,
        }

    def trunk(self, features: Tensor, source: Tensor, target: Tensor, inv_degree: Tensor) -> Tensor:
        """Hidden state of each node [N, width] after the encoder, the blocks and the output norm."""
        # The residual stream is float32 in every precision: under the 16-bit precisions only the linear layers
        # compute in 16 bits, and ``float()`` returns a float32 tensor as it is.
        hidden = self.input_encoder(features).float()
        for block in self.blocks:
            mean = torch.zeros_like(hidden).index_add_(0, target, block.norm1(hidden)[source]) * inv_degree
            hidden = hidden + block.projection(mean).float()
            hidden = hidden + block.mlp(block.norm2(hidden)).float()
        return self.output_norm(hidden)

    def forward(
        self,
        features: Tensor,
        source: Tensor,
        target: Tensor,
        inv_degree: Tensor,
        group: Tensor,
        inv_group_size: Tensor,
        log_scale: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """(direction [N, V] in (-1, 1), new log step scale [G, S]) from the node inputs and the old log scale."""
        hidden = self.trunk(features, source, target, inv_degree)
        direction = torch.tanh(self.direction_head(hidden).float())
        pooled = torch.zeros((log_scale.shape[0], hidden.shape[1]), dtype=hidden.dtype, device=hidden.device)
        pooled = pooled.index_add_(0, group, hidden) * inv_group_size
        controller = self.scale_head(pooled).float()
        if self.scale_response == "log_reciprocal":
            # The value of ``abs``, with the derivative of the positive branch at zero: ``abs`` has the derivative
            # zero there, and the scale head of a new training starts at exactly zero.
            positive = controller >= 0
            magnitude = torch.log1p(torch.log1p(torch.where(positive, controller, -controller)))
            change = torch.where(positive, magnitude, -magnitude)
        else:
            change = 2.0 * torch.tanh(controller / 2.0) - 1.0
        return direction, log_scale + change.to(log_scale.dtype)
