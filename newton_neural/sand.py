# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Learned contact between rigid bodies and sand.

Reach for this module to replace particle simulation of sand under a rigid body with a learned force. ``NeSC``
predicts the force terrain exerts on a body from the body's surface (``BodyElements``), the top height of the sand
around it (``SandSurface``) and a small memory of the body's motion (``ContactMemory``). ``SandRecorder`` records
training data with Newton's implicit MPM solver, and ``LossWrench`` and ``wrench_error`` train and score the model.
Subclass ``PrimitiveBase`` to record other motions.

.. experimental::
"""

from ._src.sand.elements import BodyElements
from ._src.sand.evaluation import WrenchStatistics, wrench_error
from ._src.sand.features import SandContact, contact_geometry
from ._src.sand.loss import LossWrench
from ._src.sand.memory import ContactMemory, advance_memory, reset_memory, scan_memory
from ._src.sand.nesc import NeSC
from ._src.sand.primitives import (
    PRIMITIVES,
    PrimitiveBase,
    PrimitiveDrag,
    PrimitiveDrop,
    PrimitiveLoaded,
    PrimitivePress,
    PrimitiveStep,
    PrimitiveTwist,
    SandMotion,
)
from ._src.sand.recorder import SandRecorder, dataset_bodies, dataset_elements, dataset_surface
from ._src.sand.solve import reaction_solve
from ._src.sand.surface import SandSurface
from ._src.sand.tray import SandBody, SandTray

__all__ = [
    "PRIMITIVES",
    "BodyElements",
    "ContactMemory",
    "LossWrench",
    "NeSC",
    "PrimitiveBase",
    "PrimitiveDrag",
    "PrimitiveDrop",
    "PrimitiveLoaded",
    "PrimitivePress",
    "PrimitiveStep",
    "PrimitiveTwist",
    "SandBody",
    "SandContact",
    "SandMotion",
    "SandRecorder",
    "SandSurface",
    "SandTray",
    "WrenchStatistics",
    "advance_memory",
    "contact_geometry",
    "dataset_bodies",
    "dataset_elements",
    "dataset_surface",
    "reaction_solve",
    "reset_memory",
    "scan_memory",
    "wrench_error",
]
