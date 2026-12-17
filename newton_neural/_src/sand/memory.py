# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The memory of a body's motion through the sand (:class:`ContactMemory`).

The sand a body meets depends on what the body did a moment ago, not only on how it moves now: a foot that has just
stopped still rests on sand that is packed and sheared in the direction it came from. The model gets this as a small
memory of ten numbers per body that has no parameters and is updated from the body's twist alone: the direction the body
was last moving in, which follows the motion over a few millimeters of travel and stays when the body stops, and four
numbers that say how long ago the body was moving. This module holds the state and the functions that advance it, so a
solver can carry it from step to step and a training loop can compute it for whole recorded episodes at once.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .solve import twist_size

TRAVEL = 0.003
"""Travel [m] over which the remembered direction follows the motion: after this far it has moved to 63 % of the way
to the direction the body is moving in. A body that stands still keeps its remembered direction."""

MOVING_SPEED = 0.02
"""Size of the twist [m/s] at which a body counts as half moving."""

TIME_CONSTANTS = (0.03, 0.1, 0.5, 2.0)
"""Time constants [s] of the four averages of how much the body has been moving."""


@dataclass(frozen=True)
class ContactMemory:
    """What a body remembers of its motion: ten numbers per body, no parameters.

    The state of one body is the direction it was last moving in and four averages of how much it has been moving.
    Leading dimensions are free: ``[batch]`` for the bodies of one step, ``[worlds, frames]`` for recorded episodes.
    """

    direction: Tensor
    """Remembered direction ``[..., 6]``: a twist (linear, angular velocity, world axes) of size at most one, where the
    size of a twist is ``|linear| + 0.1 |angular|``. Zero for a body that has not moved yet."""

    moving: Tensor
    """How much the body has been moving ``[..., 4]``, between 0 and 1: averages, over time constants of 0.03, 0.1, 0.5
    and 2 s, of the size of the twist against 0.02 m/s."""

    @property
    def strength(self) -> Tensor:
        """Size of the remembered direction ``[...]``, at most one: how sure the memory is that the body was moving."""
        return twist_size(self.direction).clamp(max=1.0)

    def select(self, rows: Tensor) -> ContactMemory:
        """The memory of the bodies at ``rows`` of the leading dimension."""
        return ContactMemory(self.direction[rows], self.moving[rows])

    @classmethod
    def at_rest(
        cls,
        shape: tuple[int, ...] = (),
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> ContactMemory:
        """The memory of bodies that have not moved: all zeros. ``shape`` is the leading dimensions."""
        return cls(
            torch.zeros(*shape, 6, dtype=dtype, device=device), torch.zeros(*shape, 4, dtype=dtype, device=device)
        )

    @classmethod
    def held(
        cls,
        shape: tuple[int, ...] = (),
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> ContactMemory:
        """The memory of bodies that have moved for a long time: full strength, all four averages at one.

        This is the memory a free body is given, whatever it did before. Its direction is not read, because the
        reaction solve of a free body tries directions of its own; it is a unit twist along ``x``.
        """
        direction = torch.zeros(*shape, 6, dtype=dtype, device=device)
        direction[..., 0] = 1.0
        return cls(direction, torch.ones(*shape, 4, dtype=dtype, device=device))


def advance_memory(memory: ContactMemory, twist: Tensor, dt: float) -> ContactMemory:
    """The memory after the body has moved with ``twist`` for ``dt`` seconds.

    Both parts are exponential filters in travel and in time, so a body that moves steadily has the same memory
    whatever the step length. A body that stands still keeps the remembered direction exactly and lets the four
    averages decay.

    Args:
        memory: The memory before the step.
        twist: The body's twist ``[..., 6]`` (linear, angular velocity, world axes): its own at the start of the step,
            never a trial or candidate twist of a solver.
        dt: Step length [s].
    """
    rate = twist_size(twist)
    direction = twist / (rate + 1e-9)[..., None]
    gain = -torch.expm1(-rate * dt / TRAVEL)
    remembered = memory.direction + gain[..., None] * (direction - memory.direction)
    constants = twist.new_tensor(TIME_CONSTANTS)
    averaged = memory.moving + -torch.expm1(-dt / constants) * (
        (rate / (rate + MOVING_SPEED))[..., None] - memory.moving
    )
    return ContactMemory(remembered, averaged)


def reset_memory(memory: ContactMemory, mask: Tensor) -> ContactMemory:
    """The memory with the bodies where ``mask`` is true set to rest, as at the start of an episode."""
    keep = ~mask
    return ContactMemory(memory.direction * keep[..., None], memory.moving * keep[..., None])


def scan_memory(twist: Tensor, episode_start: Tensor | None = None, *, dt: float) -> ContactMemory:
    """The memory of every frame of recorded episodes: frame ``k`` has seen the twist of frame ``k``.

    This is the memory a solver has at the start of step ``k`` after advancing it with the body's twist, which is what
    :meth:`~newton_neural.sand.NeSC.wrench` is given. It starts at rest at the first frame and at every frame where
    ``episode_start`` is true.

    Args:
        twist: Twists ``[worlds, frames, 6]`` in time order, frames of equal length ``dt``.
        episode_start: Which frames begin an episode, ``[worlds, frames]`` bool. ``None``: only the first frame does.
        dt: Frame length [s].

    Returns:
        The memory ``[worlds, frames]``.
    """
    worlds, frames = twist.shape[:2]
    memory = ContactMemory.at_rest((worlds,), dtype=twist.dtype, device=twist.device)
    direction, moving = [], []
    for k in range(frames):
        if episode_start is not None:
            memory = reset_memory(memory, episode_start[:, k])
        memory = advance_memory(memory, twist[:, k], dt)
        direction.append(memory.direction)
        moving.append(memory.moving)
    return ContactMemory(torch.stack(direction, dim=1), torch.stack(moving, dim=1))
