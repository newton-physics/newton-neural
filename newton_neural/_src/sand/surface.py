# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sand surface as a height field on a regular grid (:class:`SandSurface`).

The contact model sees the sand only through the height of its top surface, as a robot's terrain map would give it.
This module holds that field and reads it at arbitrary points.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass
class SandSurface:
    """Top height of the sand on a regular grid, one field per batch row.

    The model sees the sand only through this field: the height of the highest sand in every cell, nothing below. A
    value is the height at the cell center, so cell ``(i, j)`` sits at ``lower + (i + 0.5, j + 0.5) * cell``. Heights
    are measured from the level the sand has at rest on a flat tray, so a flat undisturbed bed is all zeros.
    """

    height: Tensor
    """Top height [m], shaped ``[batch, nx, ny]``."""

    lower: tuple[float, float]
    """Position of the lower corner of the grid, in the frame the body poses are given in [m]."""

    cell: float
    """Cell edge length [m]."""

    floor: float | None = None
    """Height of the floor under the sand [m], in the same frame as the heights, or ``None`` if the floor is not known
    or lies out of reach. Bodies close to the floor are held by it and not by the sand, which the model can see."""

    def sample(self, xy: Tensor) -> Tensor:
        """Read the height at points by bilinear interpolation, clamped at the edge of the grid.

        Args:
            xy: Points ``[batch, points, 2]`` [m].

        Returns:
            Heights ``[batch, points]`` [m].
        """
        nx, ny = self.height.shape[1:]
        grid = (xy - xy.new_tensor(self.lower)) / self.cell - 0.5
        gx = grid[..., 0].clamp(0, nx - 1 - 1e-4)
        gy = grid[..., 1].clamp(0, ny - 1 - 1e-4)
        i, j = gx.floor().long(), gy.floor().long()
        fx, fy = gx - i, gy - j
        flat = self.height.reshape(self.height.shape[0], -1)

        def at(ii: Tensor, jj: Tensor) -> Tensor:
            return flat.gather(1, ii * ny + jj)

        return (
            at(i, j) * (1 - fx) * (1 - fy)
            + at(i + 1, j) * fx * (1 - fy)
            + at(i, j + 1) * (1 - fx) * fy
            + at(i + 1, j + 1) * fx * fy
        )

    def select(self, rows: Tensor) -> SandSurface:
        """The surfaces of some batch rows, selected by an index tensor."""
        return SandSurface(self.height[rows], self.lower, self.cell, self.floor)
