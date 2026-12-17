# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""NeDO, the Neural Dynamics Optimizer: the parts that :class:`~newton_neural.nedo.SolverNeDO` is built from.

NeDO solves the implicit time step of Newton's VBD solver with a trained optimizer in place of the block solves.
This package holds the network, the two optimizers (bodies and particles), the Warp kernels of the force pass, and
the one module that reaches into Newton's private VBD code (:mod:`.vbd_access`). The solver itself lives in the
solvers layer. The package imports the core layer only.
"""
