# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reaction solve for a free rigid body resting on or moving through sand (:func:`reaction_solve`).

A network gives the most the sand can oppose to a motion, which is the whole force on a body whose motion is
prescribed. A free body is held back only as far as it needs, and this module finds that wrench for a given limit. It
knows nothing about sand or networks: it takes the limit as a function, so mass and inertia enter in this one place.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

TORQUE_LENGTH = 0.1
"""Lever arm [m] that weighs a rotation against a translation when the size of a twist is measured."""


def twist_size(twist: Tensor) -> Tensor:
    """Size of twists ``[..., 6]`` as ``|linear| + TORQUE_LENGTH * |angular|``, shaped ``[...]``."""
    return twist[..., :3].norm(dim=-1) + TORQUE_LENGTH * twist[..., 3:].norm(dim=-1)


def reaction_solve(
    limit: Callable[[Tensor], Tensor],
    trial_twist: Tensor,
    inverse_mass: Tensor,
    inverse_inertia_tensor: Tensor,
    dt: float,
    iterations: int,
) -> tuple[Tensor, Tensor]:
    """Find the wrench the sand exerts on a free body during one step.

    The sand can oppose a motion with at most a limit wrench, which depends on the direction the body is moving
    (see :class:`newton_neural.sand.NeSC`). A body that the limit can stop is stopped by a smaller wrench: the
    reaction. The solve returns the wrench, among those the sand can exert, that leaves the body the least kinetic
    energy after the step. It is found by Frank-Wolfe iterations: each one asks ``limit`` for the wrench against the
    motion that is still left, and moves toward it by the step that minimizes the remaining kinetic energy. Every step
    is an exact line search along a segment that starts at the current wrench, so the sand never adds energy. The mass
    and inertia of the body enter here and nowhere else.

    Args:
        limit: Function from a direction of motion ``[batch, 6]`` (a twist of size at most one, where the size is
            ``|linear| + 0.1 |angular|``) to the wrench ``[batch, 6]`` the sand can oppose to it, in world axes about
            the center of mass.
        trial_twist: Twist ``[batch, 6]`` the body would have after the step if the sand did nothing: the twist
            before the step plus ``dt`` times gravity and the applied load over the mass.
        inverse_mass: ``[batch]`` inverse mass [1/kg].
        inverse_inertia_tensor: ``[batch, 3, 3]`` inverse inertia tensor in world axes [1/(kg m^2)].
        dt: Step length [s].
        iterations: Number of Frank-Wolfe iterations.

    Returns:
        The sand wrench ``[batch, 6]`` and the twist the body is left with after the step, ``[batch, 6]``.
    """

    def accelerate(wrench: Tensor) -> Tensor:
        return torch.cat(
            [wrench[:, :3] * inverse_mass[:, None], (inverse_inertia_tensor @ wrench[:, 3:, None])[:, :, 0]], dim=1
        )

    def momentum(twist: Tensor) -> Tensor:
        return torch.cat(
            [
                twist[:, :3] / inverse_mass[:, None].clamp(min=1e-12),
                torch.linalg.solve(inverse_inertia_tensor, twist[:, 3:, None])[:, :, 0],
            ],
            dim=1,
        )

    wrench = torch.zeros_like(trial_twist)
    left = trial_twist
    for _ in range(iterations):
        direction = left / (twist_size(left) + 1e-9)[:, None]
        target = limit(direction)
        step = dt * accelerate(target - wrench)
        step_momentum = momentum(step)
        gamma = (-(left * step_momentum).sum(dim=1) / ((step * step_momentum).sum(dim=1) + 1e-12)).clamp(0, 1)
        wrench = wrench + gamma[:, None] * (target - wrench)
        left = trial_twist + dt * accelerate(wrench)
    return wrench, left
