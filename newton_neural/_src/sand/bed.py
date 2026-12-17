# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The top of the sand that is connected to the bed (:func:`bed_top`).

A sand surface read from particles must not follow a grain that was thrown up and is still in flight, or a clump of
them: the sand under a body is the bed, and what flies is not part of it. Two particles closer than one and a half
spacings are in contact, the bed is everything that is connected through contacts to the lowest layer of particles, and
the height of a cell is the top of the highest bed particle that reaches it.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

LINK = 1.5
"""Two particles closer than this many spacings are in contact."""

FLOOR_LAYER = 0.75
"""Particles lower than this many spacings above the floor level are the lowest layer, where the bed starts."""

SWEEPS = 4
"""Passes of the flood fill between two looks at whether it has finished: a look reads a number back to the host."""

OFFSETS_PER_CHUNK = 5
"""Neighbor voxels that are searched together: more is faster up to the memory the candidate pairs take."""

NEIGHBORS = [(0, 0, 0)] + [(a, b, c) for a in (0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]
"""A voxel and the 13 neighbors that come after it: every pair of adjacent voxels is visited once."""


def bed_top(
    position: Tensor,
    tray: Tensor,
    count: int,
    lower: tuple[float, float],
    cell: float,
    shape: tuple[int, int],
    floor: float,
    spacing: float,
) -> Tensor:
    """Height of the top of the bed-connected sand in every cell of every tray.

    The height of a cell is the highest top (center plus radius) among the bed particles whose center is within half a
    cell diagonal of the center of the cell, so a particle counts for the cells around it. A cell that no bed particle
    reaches holds the floor level.

    Args:
        position: Particle centers ``[particles, 3]``: ``x`` and ``y`` in the frame of their tray, ``z`` in the frame
            ``floor`` is in.
        tray: Which tray every particle is in, ``[particles]`` integers.
        count: Number of trays.
        lower: Corner ``(x, y)`` of the grid in the tray frame [m]. Cell ``(i, j)`` is centered at
            ``lower + (i + 1/2, j + 1/2) * cell``.
        cell: Edge of a cell [m].
        shape: Number of cells ``(nx, ny)``.
        floor: Height of the lowest particle centers [m], and of a cell no bed particle reaches.
        spacing: Distance between particles at rest [m]. The radius is half of it.

    Returns:
        Heights ``[count, nx, ny]`` [m].
    """
    nx, ny = shape
    bed = _connected(position, tray, lower, floor, spacing)
    reach = 0.5 * math.sqrt(2.0) * cell
    top = position[:, 2] + 0.5 * spacing
    x = (position[:, 0] - lower[0]) / cell - 0.5
    y = (position[:, 1] - lower[1]) / cell - 0.5
    steps = torch.tensor([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)], device=position.device)
    i = torch.round(x).long()[None] + steps[:, :1]  # the cells around the one a particle is in: [9, particles]
    j = torch.round(y).long()[None] + steps[:, 1:]
    near = bed[None] & (i >= 0) & (i < nx) & (j >= 0) & (j < ny) & (((i - x) ** 2 + (j - y) ** 2) * cell**2 <= reach**2)
    cell_of = torch.where(near, (tray[None] * nx + i) * ny + j, 0)  # what is not near adds the floor level to cell 0
    value = torch.where(near, top[None], floor)
    height = torch.full((count * nx * ny,), floor, dtype=position.dtype, device=position.device)
    height.scatter_reduce_(0, cell_of.reshape(-1), value.reshape(-1), "amax", include_self=True)
    return height.reshape(count, nx, ny)


def _connected(position: Tensor, tray: Tensor, lower: tuple[float, float], floor: float, spacing: float) -> Tensor:
    """Which particles are connected through contacts to the lowest layer of their tray, ``[particles]`` bool."""
    first, second = _contacts(position, tray, lower, floor, LINK * spacing)
    connected = position[:, 2] < floor + FLOOR_LAYER * spacing
    while True:  # one contact further every pass, so as many passes as the bed is thick, plus what is heaped on it
        before = connected.sum()
        for _ in range(SWEEPS):  # a pass that changes nothing changes nothing again: no look is needed in between
            reached = torch.zeros(len(position), dtype=torch.int32, device=position.device)
            reached.index_add_(0, second, connected[first].to(torch.int32))
            reached.index_add_(0, first, connected[second].to(torch.int32))
            connected = connected | (reached > 0)
        if bool(connected.sum() == before):
            return connected


def _contacts(
    position: Tensor, tray: Tensor, lower: tuple[float, float], floor: float, link: float
) -> tuple[Tensor, Tensor]:
    """Pairs of particles of one tray closer than ``link``, found on a grid of voxels ``link`` wide.

    Every pair is in the result at least once, in one order or both, and a particle may be paired with itself: a flood
    fill does not mind either.
    """
    pad = 2
    voxel = torch.stack(
        [
            torch.floor((position[:, 0] - lower[0]) / link).long() + pad,
            torch.floor((position[:, 1] - lower[1]) / link).long() + pad,
            torch.floor((position[:, 2] - floor) / link).long() + pad,
        ]
    )
    size_i, size_j, size_k = (voxel.amax(dim=1) + pad + 1).tolist()
    key = ((tray * size_i + voxel[0]) * size_j + voxel[1]) * size_k + voxel[2]
    order = torch.argsort(key)
    sorted_key = key[order]
    particle = torch.arange(len(position), device=position.device)
    shifts = torch.tensor([(a * size_j + b) * size_k + c for a, b, c in NEIGHBORS], device=position.device)
    firsts, seconds = [], []
    for chunk in range(0, len(NEIGHBORS), OFFSETS_PER_CHUNK):
        wanted = (key[None] + shifts[chunk : chunk + OFFSETS_PER_CHUNK, None]).reshape(-1)
        start = torch.searchsorted(sorted_key, wanted, right=False)
        number = torch.searchsorted(sorted_key, wanted, right=True) - start
        total = int(number.sum())
        first = particle.repeat(len(wanted) // len(particle)).repeat_interleave(number, output_size=total)
        before = (torch.cumsum(number, 0) - number).repeat_interleave(number, output_size=total)  # where a run starts
        second = order[
            start.repeat_interleave(number, output_size=total) + torch.arange(total, device=first.device) - before
        ]
        close = (position[first] - position[second]).norm(dim=-1) < link
        firsts.append(first[close])
        seconds.append(second[close])
    return torch.cat(firsts), torch.cat(seconds)
