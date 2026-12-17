# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Rigid bodies sampled into small flat surface elements (:class:`BodyElements`).

The sand contact law is written for one element at a time, so a body of any shape gets a force once its surface is
sampled. This module holds that sampling and the element sets of the box and the cylinder; the other modules of the
sand package take a :class:`BodyElements` and never look at a body's shape.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

ELEMENT_SPACING = 0.02
"""Default target edge length [m] of a surface element."""

CONFINEMENT_RADII = (0.03, 0.08)
"""Radii [m] of the two neighborhoods over which an element's confinement is measured."""


class BodyElements:
    """Surfaces of one or more rigid bodies, each sampled into elements.

    An element is a small flat patch of the body surface: a point, an outward unit normal, and an area, all in the body
    frame. The terrain contact force is a sum over elements of one local law, so any body that can be sampled this way
    gets a force from the same model. Several bodies are stored together, padded to the same element count; a padded
    element has zero area. Select a body per batch row with an integer ``body`` index.

    Args:
        points: Element centers in the body frame [m], shaped ``[bodies, elements, 3]``.
        normals: Outward unit normals in the body frame, shaped ``[bodies, elements, 3]``.
        areas: Element areas [m^2], shaped ``[bodies, elements]``. Zero marks padding.
    """

    def __init__(self, points: Tensor, normals: Tensor, areas: Tensor) -> None:
        if (
            points.ndim != 3
            or points.shape[-1] != 3
            or normals.shape != points.shape
            or areas.shape != points.shape[:2]
        ):
            raise ValueError(
                "Pass points and normals shaped [bodies, elements, 3] and areas shaped [bodies, elements]; "
                f"got {tuple(points.shape)}, {tuple(normals.shape)} and {tuple(areas.shape)}."
            )
        self.points = points
        self.normals = normals
        self.areas = areas
        self._kernels: dict[str, Tensor] = {}

    @property
    def element_count(self) -> int:
        """Elements per body, padding included."""
        return self.points.shape[1]

    @property
    def mask(self) -> Tensor:
        """Boolean ``[bodies, elements]``, true where the element is real and not padding."""
        return self.areas > 0.0

    def lowest(self, rotation: Tensor, body: int = 0) -> Tensor:
        """Height [m] of the lowest element of ``body`` above the body origin, for every orientation in ``rotation``.

        Args:
            rotation: Rotation matrices ``[..., 3, 3]`` of the body, body frame to world.
            body: Index of the body.

        Returns:
            Heights ``[...]``, at most zero for a body that surrounds its origin. Padding elements count as the origin.
        """
        return (self.points[body] @ rotation.transpose(-1, -2))[..., 2].amin(dim=-1)

    @property
    def confinement_kernel(self) -> Tensor:
        """How much of the engaged surface of the same facing lies around each element, as a kernel over elements.

        Shaped ``[bodies, radii, elements, elements]``, one slice per radius, 3 cm and 8 cm. Element ``j``
        counts for element ``i`` with a Gaussian of their distance, weighted by how much their normals agree (zero
        for opposite normals), in units of a full disc: summed against the areas of a wide loaded face it is one in the
        middle of the face, one half at a straight edge, and less at a corner or on a narrow sole.
        """
        if "confinement" not in self._kernels:
            squared = (self.points[:, :, None] - self.points[:, None]).pow(2).sum(-1)
            facing = (self.normals @ self.normals.transpose(1, 2)).clamp(min=0.0)
            radii = squared.new_tensor(CONFINEMENT_RADII)[None, :, None, None]
            kernel = (
                torch.exp(-squared[:, None] / (2 * radii * radii)) * facing[:, None] / (2 * math.pi * radii * radii)
            )
            self._kernels["confinement"] = kernel * self._pair_mask[:, None]
        return self._kernels["confinement"]

    @property
    def facing_kernel(self) -> Tensor:
        """Which elements face the same way as each element, and which the opposite way, as a kernel over elements.

        Shaped ``[bodies, 2, elements, elements]``: slice 0 holds the agreement of the normals where they point the
        same way, slice 1 where they point opposite ways (zero elsewhere). Summed against the engaged areas it gives an
        element the engaged area that faces its own way and the engaged area that faces against it, over the whole body.
        """
        if "facing" not in self._kernels:
            agreement = self.normals @ self.normals.transpose(1, 2)
            kernel = torch.stack([agreement.clamp(min=0.0), (-agreement).clamp(min=0.0)], dim=1)
            self._kernels["facing"] = kernel * self._pair_mask[:, None]
        return self._kernels["facing"]

    @property
    def _pair_mask(self) -> Tensor:
        mask = self.mask.to(self.points.dtype)
        return mask[:, :, None] * mask[:, None, :]

    def to(self, device: torch.device | str) -> BodyElements:
        """Return a copy on ``device``."""
        return BodyElements(self.points.to(device), self.normals.to(device), self.areas.to(device))

    @classmethod
    def box(cls, size: Sequence[float], *, spacing: float = ELEMENT_SPACING) -> BodyElements:
        """Sample a box centered on the body origin.

        Args:
            size: Edge lengths along x, y and z [m].
            spacing: Target element edge length [m]. Every face gets at least one element per direction.
        """
        half = [0.5 * float(s) for s in size]
        points, normals, areas = [], [], []
        for axis in range(3):
            u, v = (a for a in range(3) if a != axis)
            nu, nv = max(round(2 * half[u] / spacing), 1), max(round(2 * half[v] / spacing), 1)
            cu = (torch.arange(nu, dtype=torch.float64) + 0.5) / nu * 2 * half[u] - half[u]
            cv = (torch.arange(nv, dtype=torch.float64) + 0.5) / nv * 2 * half[v] - half[v]
            gu, gv = torch.meshgrid(cu, cv, indexing="ij")
            for sign in (-1.0, 1.0):
                point = torch.zeros(gu.numel(), 3, dtype=torch.float64)
                point[:, u], point[:, v], point[:, axis] = gu.reshape(-1), gv.reshape(-1), sign * half[axis]
                normal = torch.zeros_like(point)
                normal[:, axis] = sign
                points.append(point)
                normals.append(normal)
                areas.append(torch.full((gu.numel(),), 4 * half[u] * half[v] / gu.numel(), dtype=torch.float64))
        return cls._single(points, normals, areas)

    @classmethod
    def cylinder(cls, radius: float, height: float, *, spacing: float = ELEMENT_SPACING) -> BodyElements:
        """Sample a cylinder whose axis is the body z axis, centered on the body origin.

        Args:
            radius: Radius [m].
            height: Height [m].
            spacing: Target element edge length [m].
        """
        points, normals, areas = [], [], []
        around, along = max(round(2 * math.pi * radius / spacing), 8), max(round(height / spacing), 1)
        angle = (torch.arange(around, dtype=torch.float64) + 0.5) / around * 2 * math.pi
        z = (torch.arange(along, dtype=torch.float64) + 0.5) / along * height - 0.5 * height
        ga, gz = torch.meshgrid(angle, z, indexing="ij")
        normal = torch.stack(
            [ga.cos().reshape(-1), ga.sin().reshape(-1), torch.zeros(ga.numel(), dtype=torch.float64)], dim=1
        )
        points.append(torch.stack([radius * normal[:, 0], radius * normal[:, 1], gz.reshape(-1)], dim=1))
        normals.append(normal)
        areas.append(torch.full((ga.numel(),), 2 * math.pi * radius * height / ga.numel(), dtype=torch.float64))
        rings = max(round(radius / spacing), 1)
        for sign in (-1.0, 1.0):
            for ring in range(rings):  # equal-width rings with an element count proportional to the ring area
                r0, r1 = radius * ring / rings, radius * (ring + 1) / rings
                count = max(round(math.pi * (r1 * r1 - r0 * r0) / spacing**2), 1)
                phi = (torch.arange(count, dtype=torch.float64) + 0.5) / count * 2 * math.pi
                rm = math.sqrt(0.5 * (r0 * r0 + r1 * r1))
                points.append(
                    torch.stack([rm * phi.cos(), rm * phi.sin(), torch.full_like(phi, 0.5 * sign * height)], dim=1)
                )
                normals.append(torch.tensor([0.0, 0.0, sign], dtype=torch.float64).repeat(count, 1))
                areas.append(torch.full((count,), math.pi * (r1 * r1 - r0 * r0) / count, dtype=torch.float64))
        return cls._single(points, normals, areas)

    @classmethod
    def stack(cls, bodies: Sequence[BodyElements]) -> BodyElements:
        """Join bodies into one set, padding each to the largest element count."""
        count = max(body.element_count for body in bodies)
        points, normals, areas = [], [], []
        for body in bodies:
            pad = count - body.element_count
            points.append(torch.nn.functional.pad(body.points, (0, 0, 0, pad)))
            normals.append(torch.nn.functional.pad(body.normals, (0, 0, 0, pad)))
            areas.append(torch.nn.functional.pad(body.areas, (0, pad)))
        return cls(torch.cat(points), torch.cat(normals), torch.cat(areas))

    @classmethod
    def _single(cls, points: list[Tensor], normals: list[Tensor], areas: list[Tensor]) -> BodyElements:
        return cls(
            torch.cat(points).float()[None],
            torch.cat(normals).float()[None],
            torch.cat(areas).float()[None],
        )
