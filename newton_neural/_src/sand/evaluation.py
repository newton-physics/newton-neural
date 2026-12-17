# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Error of predicted sand wrenches against a reference (:func:`wrench_error`, :class:`WrenchStatistics`).

Scoring a sand contact model is a question of how far its wrenches are from recorded ones, pooled over rows. This
module holds that number, so the example, the tests and any other evaluation report it the same way.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class WrenchStatistics:
    """Error of predicted wrenches, as a percentage of the size of the reference wrenches."""

    force_error: float
    """Pooled error of the force, ``100 * sqrt(sum |predicted - reference|^2 / sum |reference|^2)`` [percent]."""

    torque_error: float
    """The same for the torque about the center of mass [percent]."""

    force_rms: float
    """Root mean square size of the reference force [N]."""

    rows: int
    """Number of rows the statistics are taken over."""


def wrench_error(predicted: Tensor, reference: Tensor, *, select: Tensor | None = None) -> WrenchStatistics:
    """Error of predicted wrenches against reference wrenches.

    The error is pooled: every row counts in proportion to the size of its reference wrench, so a handful of rows with
    almost no force cannot dominate it. This also means the number says little for a set in which the reference force
    is nearly zero.

    Args:
        predicted: Predicted wrenches ``[rows, 6]``: force, then torque about the center of mass.
        reference: Reference wrenches ``[rows, 6]``.
        select: Optional boolean ``[rows]`` that selects the rows to score, for example the free bodies only.
    """
    if select is not None:
        predicted, reference = predicted[select], reference[select]
    error = (predicted - reference).double().pow(2)
    size = reference.double().pow(2)
    count = reference.shape[0]
    force_size, torque_size = size[:, :3].sum(), size[:, 3:].sum()
    nan = float("nan")
    return WrenchStatistics(
        force_error=float(100 * (error[:, :3].sum() / force_size).sqrt()) if force_size > 0 else nan,
        torque_error=float(100 * (error[:, 3:].sum() / torque_size).sqrt()) if torque_size > 0 else nan,
        force_rms=float((force_size / max(count, 1)).sqrt()),
        rows=count,
    )
