# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""NeDO, the Neural Dynamics Optimizer: an implicit Newton solver whose iteration is a trained optimizer.

Use ``SolverNeDO`` to step rigid bodies, cloth and soft bodies. It supports the step interface and a subset
of the options of ``newton.solvers.SolverVBD``. Each iteration evaluates forces once. ``NeDORigidMaximal`` updates
bodies and ``NeDODeformable`` updates particles with the fully local G12 network. Both optimizers load
the packaged weights by default. A custom particle checkpoint must use the G12 architecture.
For a custom checkpoint, pass ``history_at_step_start`` explicitly to match training.
Both optimizers default to ``"carry"`` even if the checkpoint metadata specifies ``"keep_scale"``.

The default rigid checkpoint uses a local network of width 256 trained for 1,000,000 updates. Each body
normalizes force and torque over itself and its dynamic joint neighbours. The RMS denominators include
soft thresholds of 1e-3 N and 1e-4 N m. The network reads their logarithms and the previous log step scales.
One round of sender messages includes self loops. The two heads predict a radial Asinh direction and
absolute translation and rotation scales per body. No pooling spans the world or the articulation.
To use the previous width-192 weights, pass ``rigid_optimizer=NeDORigidMaximal(scale_by="world")``.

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
