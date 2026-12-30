# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``NeuralDynamicsOptimizer``: the interface between :class:`~newton_neural.nedo.SolverNeDO` and an optimizer.

The solver knows nothing of how an optimizer computes its update. Once per iteration it hands the optimizer its
view of the step, :class:`NeDOStateData`, and takes back the update of the bodies or of the particles. A user
derives from the base class to pass an own optimizer to the solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import torch
import warp as wp

from ..core.registry import Registered

if TYPE_CHECKING:
    from ..solvers.solver_nedo import SolverNeDO


@dataclass
class NeDOStateData:
    """The solver's view of one step, SI. Every tensor is a torch view of solver or ``State`` memory (float32).

    The iterates ``particle_q`` and ``body_q`` change in place every iteration; the forces hold minus the gradient of
    the objective at the iterate, refreshed at the start of every iteration. A member is ``None`` when the model has
    no active optimizer of that kind.
    """

    dt: float = 0.0
    """Step size [s]."""
    particle_q_prev: torch.Tensor | None = None
    """Positions at the step start [m], shape [P, 3]."""
    particle_inertia: torch.Tensor | None = None
    """Inertial target of the objective [m], shape [P, 3]."""
    particle_q: torch.Tensor | None = None
    """The iterate [m], shape [P, 3]."""
    particle_forces: torch.Tensor | None = None
    """Minus the gradient at the iterate [N], shape [P, 3]; zero on kinematic particles."""
    body_q_prev: torch.Tensor | None = None
    """Poses at the step start, shape [B, 7]."""
    body_inertia_q: torch.Tensor | None = None
    """Inertial target pose of the objective, shape [B, 7]."""
    body_q: torch.Tensor | None = None
    """The iterate, shape [B, 7]: position of the body origin [m], quaternion (x, y, z, w)."""
    body_forces: torch.Tensor | None = None
    """Minus the gradient with respect to the centre of mass [N], world frame, shape [B, 3]; zero on kinematic
    bodies."""
    body_torques: torch.Tensor | None = None
    """Minus the gradient with respect to the rotation [N m], world frame, about the centre of mass, shape [B, 3]."""
    contacts: Any = None
    """The ``newton.Contacts`` of the step, or ``None``. The two optimizers of the library do not read them."""


class NeuralDynamicsOptimizer(torch.nn.Module, Registered):
    """Base class of every optimizer of :class:`~newton_neural.nedo.SolverNeDO`.

    An optimizer is built without a solver. The solver calls :meth:`bind` once, then per step :meth:`initialize`
    and per iteration :meth:`iterate` and :meth:`commit`. Only :meth:`iterate` is abstract. An optimizer reads
    nothing back to the host and allocates nothing after its first iteration, so that the step of the solver can be
    captured into a CUDA graph.
    """

    registry: ClassVar[dict[str, type]] = {}

    def __init__(self) -> None:
        super().__init__()
        self.solver: SolverNeDO | None = None

    def bind(self, solver: SolverNeDO) -> None:
        """Attach to ``solver`` and build the caches that depend on its model. Called by the solver at
        construction and again when the model changed; it never creates parameters."""
        if self.solver is not None and self.solver is not solver:
            raise ValueError("This optimizer is already bound to another solver. Create one optimizer per solver.")
        self.solver = solver

    def initialize(self, data: NeDOStateData) -> None:
        """Read the current views of both active roles before the first force pass of a nonempty step."""

    def iterate(self, data: NeDOStateData, clear_history: bool) -> torch.Tensor:
        """Return the update of one iteration, SI, world frame.

        Args:
            data: The solver's view of the step.
            clear_history: True for the first iteration of a time step.

        Returns:
            Shape [P, 3] [m] for a particle optimizer. Shape [B, 6] for a rigid optimizer: translation of the
            centre of mass [m], rotation vector [rad].
        """
        raise NotImplementedError

    def commit(self, applied: torch.Tensor) -> None:
        """Record the applied change after both roles have moved, including any truncation.

        The solver filters kinematic and nonfinite proposals before applying them. The views in
        :class:`NeDOStateData` now contain the resulting positions.
        """

    def reset(self, world_mask: wp.array[wp.bool] | None) -> None:
        """Clear the own history for the selected worlds.

        Args:
            world_mask: Shape [world_count + 1] with Newton's global world last, or ``None`` for every world.
        """
