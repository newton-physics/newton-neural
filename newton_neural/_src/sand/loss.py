# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Training loss on the sand wrench (:class:`LossWrench`).

The wrench of a body mixes forces in newtons with torques in newton meters. This loss brings both to comparable size
and lets the rows of free bodies, which are fewer and harder, count more. It is a plain callable on tensors, so a
training loop of any kind can use it.
"""

from __future__ import annotations

import torch
from torch import Tensor


class LossWrench:
    """Mean squared error of the sand wrench, with force and torque in comparable units.

    The error of a row is the mean over the six components of the squared error after dividing the force by
    ``force_scale`` and the torque by ``torque_scale``. Rows are averaged with weights, so that the free bodies, which
    are fewer and harder, can count more.

    Args:
        force_scale: Force [N] that counts as one.
        torque_scale: Torque [N m] that counts as one.
        free_weight: Weight of the rows of free bodies relative to the rows of prescribed ones.
    """

    def __init__(self, *, force_scale: float = 100.0, torque_scale: float = 10.0, free_weight: float = 1.0) -> None:
        self.scale = [force_scale] * 3 + [torque_scale] * 3
        self.free_weight = free_weight

    def __call__(self, predicted: Tensor, reference: Tensor, free: Tensor | None = None) -> Tensor:
        """Loss of predicted wrenches ``[rows, 6]`` against reference wrenches, as a scalar.

        Args:
            predicted: Predicted wrenches ``[rows, 6]``.
            reference: Reference wrenches ``[rows, 6]``.
            free: Boolean ``[rows]``, true for rows of free bodies. Default: all rows are prescribed.
        """
        error = ((predicted - reference) / predicted.new_tensor(self.scale)).pow(2).mean(dim=1)
        if free is None:
            return error.mean()
        weight = torch.where(free, self.free_weight, 1.0)
        return (error * weight).sum() / weight.sum()
