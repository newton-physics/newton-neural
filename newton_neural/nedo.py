# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""NeDO, the Neural Dynamics Optimizer: an implicit Newton solver whose iteration is a trained optimizer.

Reach for this module to step rigid bodies, cloth and soft bodies with ``SolverNeDO``, a solver with the step and
the keywords of ``newton.solvers.SolverVBD``. It evaluates the forces of the implicit time step once per iteration
and lets two trained optimizers turn them into updates: ``NeDORigid`` for the bodies and ``NeDODeformable`` for the
particles. Both load the weights that come with the package unless they are given a checkpoint.
``NeuralDynamicsOptimizer`` is the base class to derive an own optimizer from, and ``NeDONetwork`` is the network
of the two trained ones.

``NeDORigid`` is an experiment: it may change drastically at any time, and its performance is not guaranteed.

.. experimental::
"""

from ._src.nedo.deformable import NeDODeformable
from ._src.nedo.network import NeDONetwork
from ._src.nedo.optimizer import NeuralDynamicsOptimizer
from ._src.nedo.rigid import NeDORigid
from ._src.solvers.solver_nedo import SolverNeDO

__all__ = ["NeDODeformable", "NeDONetwork", "NeDORigid", "NeuralDynamicsOptimizer", "SolverNeDO"]
