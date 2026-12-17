# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Learned contact between rigid bodies and sand.

Defines :class:`NeSC`, a model of the force sand exerts on a rigid body, and the tools that record training data with
Newton's implicit MPM solver (:class:`SandRecorder`), train it and score it. Depends on ``core``, ``data`` and
``training``.
"""
