# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Where a body's surface elements are relative to the sand (:func:`contact_geometry`).

Placing a body in a sand surface and measuring how deep each element is under the free surface does not depend on
how the body moves, so it is done once per step and shared by every candidate motion the reaction solve tries. The
result feeds ``NeSC``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ..core.rotation import to_matrix
from .elements import BodyElements
from .surface import SandSurface

RING_POINTS = 24
"""Number of points where the free sand surface beside a body is read."""

RING_OFFSET = 0.04
"""Distance [m] of the ring points outside the outline of the body."""

ENGAGED_BAND = 0.03
"""Elements farther than this [m] above the engagement level carry no force and are left out of the network."""

ENGAGEMENT_LIMIT = 0.5
"""No element is deeper in the sand than this [m]."""

GUARD_MEDIAN = 0.10
"""The guard reads the ring samples within this distance [m] of their median ..."""

GUARD_PLANE = 0.04
"""... and then within this distance [m] of the plane through them."""

GUARD_COLUMN = 0.03
"""Sand that lies on an up-facing element counts up to this height [m] above the guarded free surface beside it ..."""

GUARD_MARGIN = 0.05
"""... and no element is deeper than the guarded free surface beside it plus this [m]."""

GUARD_SHARPNESS = 3.0
"""How strongly an element's side of the ring weighs in the guarded free surface beside it."""


@dataclass
class SandContact:
    """Everything about a batch of bodies and the sand that does not depend on how the bodies move.

    Element fields are shaped ``[batch, elements]``, in world axes. ``row`` and ``column`` list the elements that are
    close enough to the sand to carry force; only those go through the network.
    """

    offset: Tensor
    """Element positions relative to the center of mass [m], ``[batch, elements, 3]``."""

    normal: Tensor
    """Outward unit normals, ``[batch, elements, 3]``."""

    area: Tensor
    """Element areas [m^2], zero for padding."""

    engaged_area: Tensor
    """Area [m^2] weighted by how deep the element is in the sand (a smooth count of the touching area)."""

    depth: Tensor
    """Depth of the element below the free surface beside the body [m], negative above it."""

    above: Tensor
    """Height of the sand at the element's own place above the element [m], negative where the sand is below it."""

    engagement: Tensor
    """How deep the element is in the sand [m]. A down- or side-facing element is as deep as the free surface beside the
    body is above it; an up-facing element is as deep as the sand that actually lies on it, so a body pushed below
    the level of the free surface does not count as buried by an open hole above it. The guard keeps one thrown
    particle, or a heap of them, from making an element look buried (see :func:`contact_geometry`). Negative above the
    sand."""

    gate: Tensor
    """Zero for an element above the sand, one for an element at least a centimeter into it, and in between a ramp."""

    bearing: Tensor
    """How much sand there is at the element's own place, from zero to one. A down- or side-facing element with no
    sand at its place (a body held inside an old footprint) carries nothing; an up-facing element is always one."""

    confinement: Tensor
    """Engaged surface of the same facing around the element, in units of a full disc, at the two radii of
    :attr:`~newton_neural.sand.BodyElements.confinement_kernel`, ``[batch, elements, 2]``."""

    facing_area: Tensor
    """Engaged area [m^2] that faces the element's own way and the engaged area that faces against it, over the whole
    body, ``[batch, elements, 2]``."""

    height: Tensor
    """Height of the element above the floor under the sand [m]; infinite where the floor is not known."""

    row: Tensor
    """Batch index of every element that can carry force."""

    column: Tensor
    """Element index of every element that can carry force."""


def _spread(kernel: Tensor, body: Tensor, values: Tensor) -> Tensor:
    """``out[b, i, k] = sum_j kernel[body[b], k, i, j] * values[b, j]``, one body at a time."""
    out = values.new_zeros(*values.shape, kernel.shape[1])
    kernel = kernel.to(values.dtype)
    for index in range(kernel.shape[0]):
        rows = (body == index).nonzero(as_tuple=True)[0]
        if rows.numel():
            out = out.index_copy(0, rows, torch.einsum("kij,bj->bik", kernel[index], values[rows]))
    return out


def contact_geometry(elements: BodyElements, body: Tensor, pose: Tensor, surface: SandSurface) -> SandContact:
    """Place bodies in the sand and measure how deep each of their elements is.

    The free surface beside a body is read at points on a ring around its outline: the level there is the median of
    the heights of the ring, so a single disturbed cell cannot change it. A down- or side-facing element is as deep as
    that level is above it. An up-facing element is as deep as the sand lying on it, read directly above it, and a
    tilted element is in between. Elements with no sand at their own place carry nothing.

    A guard caps the engagement of every element, so that no surface, however spiked, can make a body above the sand
    carry force. It reads the ring again, limited to ``GUARD_MEDIAN`` around its median and then to ``GUARD_PLANE``
    around the plane through it, and takes from it the free surface on each element's own side (the ring points in
    the direction the element lies weigh most). An element is not deeper than that surface plus ``GUARD_MARGIN``, and
    the sand that lies on it counts up to ``GUARD_COLUMN`` above that surface. On a surface without spikes the guard
    changes nothing. It acts on the engagement only: the depth the network reads is the unguarded one. The body origin
    must lie inside the outline of the body.

    Args:
        elements: Element sets of all bodies.
        body: Which element set each row uses, ``[batch]`` integers.
        pose: Body poses ``[batch, 7]``: center of mass position and quaternion ``(x, y, z, w)``, in the frame of the
            surface.
        surface: Sand surfaces, one per row.

    Returns:
        The :class:`SandContact` of every row.
    """
    position = pose[:, :3]
    rotation = to_matrix(pose[:, 3:])
    offset = elements.points[body] @ rotation.transpose(1, 2)
    normal = elements.normals[body] @ rotation.transpose(1, 2)
    area = elements.areas[body]
    mask = area > 0
    height = position[:, None, 2] + offset[..., 2]

    angle = (torch.arange(RING_POINTS, dtype=pose.dtype, device=pose.device) + 0.5) / RING_POINTS * 2 * math.pi
    ring = torch.stack([angle.cos(), angle.sin()], dim=1)
    reach = (offset[..., :2] @ ring.T - 1e3 * (~mask)[..., None]).amax(dim=1)
    around = (reach + RING_OFFSET)[..., None] * ring
    samples = surface.sample(position[:, None, :2] + around)
    level = samples.median(dim=1, keepdim=True).values
    centered = around - around.mean(dim=1, keepdim=True)
    fit = centered.transpose(1, 2) @ centered + 1e-9 * torch.eye(2, dtype=pose.dtype, device=pose.device)

    depth = level - height
    above = surface.sample(position[:, None, :2] + offset[..., :2]) - height
    up = normal[..., 2].clamp(0, 1)
    engagement = (1 - up) * depth + up * above

    near = samples.clamp(level - GUARD_MEDIAN, level + GUARD_MEDIAN)
    fit_centered = near - near.mean(dim=1, keepdim=True)
    plane_slope = torch.linalg.solve(fit, (centered * fit_centered[..., None]).sum(dim=1))
    plane = near.mean(dim=1, keepdim=True) + (centered * plane_slope[:, None, :]).sum(-1)
    guarded = samples.clamp(plane - GUARD_PLANE, plane + GUARD_PLANE)
    weight = torch.softmax(GUARD_SHARPNESS * (offset[..., :2] @ ring.T) / reach[:, None, :], dim=2)
    guarded_depth = (weight * guarded[:, None, :]).sum(dim=2) - height
    cap = (1 - up) * guarded_depth + up * torch.minimum(above, guarded_depth + GUARD_COLUMN)
    engagement = torch.minimum(engagement, cap + GUARD_MARGIN).clamp(max=ENGAGEMENT_LIMIT)
    bearing = up + (1 - up) * ((above + 0.02) / 0.015).clamp(0, 1)
    gate = ((engagement + 0.01) / 0.02).clamp(0, 1) * bearing * mask
    engaged_area = torch.sigmoid((engagement + 0.01) / 0.01) * bearing * area
    confinement = _spread(elements.confinement_kernel, body, engaged_area)
    facing_area = _spread(elements.facing_kernel, body, engaged_area)
    floor = -math.inf if surface.floor is None else surface.floor
    row, column = ((engagement > -ENGAGED_BAND) & mask).nonzero(as_tuple=True)
    return SandContact(
        offset,
        normal,
        area,
        engaged_area,
        depth,
        above,
        engagement,
        gate,
        bearing,
        confinement,
        facing_area,
        height - floor,
        row,
        column,
    )
