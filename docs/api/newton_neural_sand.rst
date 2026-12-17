.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

newton_neural.sand
==================

Learned contact between rigid bodies and sand.

Reach for this module to replace particle simulation of sand under a rigid body with a learned force. ``NeSC``
predicts the force terrain exerts on a body from the body's surface (``BodyElements``), the top height of the sand
around it (``SandSurface``) and a small memory of the body's motion (``ContactMemory``). ``SandRecorder`` records
training data with Newton's implicit MPM solver, and ``LossWrench`` and ``wrench_error`` train and score the model.
Subclass ``PrimitiveBase`` to record other motions.

.. experimental::

.. py:module:: newton_neural.sand
.. currentmodule:: newton_neural.sand

.. rubric:: Classes

.. autosummary::
   :toctree: _generated
   :nosignatures:

   BodyElements
   ContactMemory
   LossWrench
   NeSC
   PrimitiveBase
   PrimitiveDrag
   PrimitiveDrop
   PrimitiveLoaded
   PrimitivePress
   PrimitiveStep
   PrimitiveTwist
   SandBody
   SandContact
   SandMotion
   SandRecorder
   SandSurface
   SandTray
   WrenchStatistics

.. rubric:: Functions

.. autosummary::
   :toctree: _generated

   advance_memory
   contact_geometry
   dataset_bodies
   dataset_elements
   dataset_surface
   reaction_solve
   reset_memory
   scan_memory
   wrench_error

.. rubric:: Constants

.. list-table::
   :header-rows: 1

   * - Name
     - Value
   * - ``PRIMITIVES``
     - ``(PrimitivePress(), PrimitiveDrag(), PrimitiveTwist(), PrimitiveStep(), PrimitiveDrop(), PrimitiveLoaded())``
