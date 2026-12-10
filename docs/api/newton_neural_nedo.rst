.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

newton_neural.nedo
==================

NeDO, the Neural Dynamics Optimizer: an implicit Newton solver whose iteration is a trained optimizer.

Reach for this module to step rigid bodies, cloth and soft bodies with ``SolverNeDO``, a solver with the step and
the keywords of ``newton.solvers.SolverVBD``. It evaluates the forces of the implicit time step once per iteration
and lets two trained optimizers turn them into updates: ``NeDORigid`` for the bodies and ``NeDODeformable`` for the
particles. Both load the weights that come with the package unless they are given a checkpoint.
``NeuralDynamicsOptimizer`` is the base class to derive an own optimizer from, and ``NeDONetwork`` is the network
of the two trained ones.

``NeDORigid`` is an experiment: it may change drastically at any time, and its performance is not guaranteed.

.. experimental::

.. py:module:: newton_neural.nedo
.. currentmodule:: newton_neural.nedo

.. rubric:: Classes

.. autosummary::
   :toctree: _generated
   :nosignatures:

   NeDODeformable
   NeDONetwork
   NeDORigid
   NeuralDynamicsOptimizer
   SolverNeDO
