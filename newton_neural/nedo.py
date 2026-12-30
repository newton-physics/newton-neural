# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""NeDO, the Neural Dynamics Optimizer: an implicit Newton solver whose iteration is a trained optimizer.

Use ``SolverNeDO`` to step rigid bodies, cloth and soft bodies. It supports the step interface and a subset
of the options of ``newton.solvers.SolverVBD``. Each iteration evaluates forces once. ``NeDORigidMaximal`` updates
bodies and ``NeDODeformable`` updates particles. Both optimizers use ``NeDONetwork`` and load the packaged weights
unless you pass a checkpoint. For a custom checkpoint, pass ``history_at_step_start`` explicitly to match training.
Both optimizers default to ``"carry"`` even if the checkpoint metadata specifies ``"keep_scale"``.

Rigid contacts and joints use the fixed penalty law from Newton 1.8 on both Newton 1.8 and 1.9.
The VBD hard-row and compliant ALM settings do not change this law. NeDO projects mimic joints
after each update. Sliding friction includes the relative surface velocity from the contact record.

Derive from ``NeuralDynamicsOptimizer`` to supply your own optimizer. Its callbacks receive ``NeDOStateData``.

``NeDORigidMaximal`` is experimental. Its behavior and performance may change.

.. experimental::
"""

from ._src.nedo.deformable import NeDODeformable
from ._src.nedo.network import NeDONetwork
from ._src.nedo.optimizer import NeDOStateData, NeuralDynamicsOptimizer
from ._src.nedo.rigid import NeDORigidMaximal
from ._src.solvers.solver_nedo import SolverNeDO

__all__ = [
    "NeDODeformable",
    "NeDONetwork",
    "NeDORigidMaximal",
    "NeDOStateData",
    "NeuralDynamicsOptimizer",
    "SolverNeDO",
]
