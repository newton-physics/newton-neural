# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``bed_top``: the top of the sand that is connected to the bed."""

from __future__ import annotations

import unittest

import torch

from newton_neural._src.sand.bed import bed_top
from newton_neural.tests.unittest_utils import add_function_test

SPACING = 0.02
CELL = 0.04
LOWER = (-0.2, -0.12)
SHAPE = (10, 6)
LAYERS = 4
FLOOR = -(LAYERS - 1) * SPACING
TOP = 0.5 * SPACING  # the top of a flat bed: its top layer sits at z = 0


class TestBedTop(unittest.TestCase):
    pass


def _bed(device: torch.device, keep=None) -> torch.Tensor:
    """Centers ``[n, 3]`` of a lattice bed of ``LAYERS`` layers that fills the grid, its top layer at ``z = 0``."""
    x = -0.19 + SPACING * torch.arange(20)
    y = -0.11 + SPACING * torch.arange(12)
    z = FLOOR + SPACING * torch.arange(LAYERS)
    grid = torch.stack(torch.meshgrid(x, y, z, indexing="ij"), dim=-1).reshape(-1, 3)
    if keep is not None:
        grid = grid[keep(grid)]
    return grid.to(device)


def _top(position: torch.Tensor, tray: torch.Tensor | None = None, count: int = 1) -> torch.Tensor:
    if tray is None:
        tray = torch.zeros(len(position), dtype=torch.long, device=position.device)
    return bed_top(position, tray, count, LOWER, CELL, SHAPE, FLOOR, SPACING)


def _add(bed: torch.Tensor, *points: tuple[float, float, float]) -> torch.Tensor:
    return torch.cat([bed, torch.tensor(points, device=bed.device).reshape(-1, 3)])


def test_flat_bed(test: unittest.TestCase, device: torch.device) -> None:
    """Check that a flat bed reads the top of its top layer in every cell, also after it compacted."""
    bed = _bed(device)
    height = _top(bed)
    test.assertEqual(tuple(height.shape), (1, *SHAPE))
    test.assertTrue(torch.allclose(height, torch.full_like(height, TOP), atol=1e-6))
    bed[:, 2] -= 0.3 * SPACING  # the sand compacted a little below the floor level, and the bed still starts there
    test.assertTrue(torch.allclose(_top(bed), torch.full_like(height, TOP - 0.3 * SPACING), atol=1e-6))


def test_a_grain_in_flight_is_not_the_bed(test: unittest.TestCase, device: torch.device) -> None:
    """Check that a lone grain high above the bed, and a clump of grains, leave the surface where it was."""
    bed = _bed(device)
    grain = _add(bed, (0.02, 0.02, 0.30))
    test.assertTrue(torch.allclose(_top(grain), _top(bed)))
    clump = _add(bed, *[(0.02 + 0.015 * (i % 5), 0.02 + 0.015 * (i // 5), 0.30 + 0.015 * (i % 2)) for i in range(20)])
    test.assertTrue(torch.allclose(_top(clump), _top(bed)))


def test_a_grain_on_the_bed_joins_it(test: unittest.TestCase, device: torch.device) -> None:
    """Check that a grain within one and a half spacings of the bed is part of it and one just beyond is not."""
    bed = _bed(device)
    near = _top(_add(bed, (0.01, 0.01, 0.029)))
    test.assertAlmostEqual(float(near[0, 5, 3]), 0.029 + TOP, places=5)
    far = _top(_add(bed, (0.01, 0.01, 0.031)))
    test.assertAlmostEqual(float(far[0, 5, 3]), TOP, places=5)
    test.assertTrue(torch.allclose(near[0, :5], far[0, :5]))  # nothing else moved


def test_a_tall_heap_is_followed_to_its_top(test: unittest.TestCase, device: torch.device) -> None:
    """Check that a column of grains stacked on the bed is the bed all the way up, and stops at a gap."""
    bed = _bed(device)
    column = _add(bed, *[(0.01, 0.01, SPACING * k) for k in range(1, 11)])
    test.assertAlmostEqual(float(_top(column)[0, 5, 3]), SPACING * 10 + TOP, places=5)
    broken = _add(bed, *[(0.01, 0.01, SPACING * k + (0.05 if k > 5 else 0.0)) for k in range(1, 11)])
    test.assertAlmostEqual(float(_top(broken)[0, 5, 3]), SPACING * 5 + TOP, places=5)


def test_trays_do_not_connect(test: unittest.TestCase, device: torch.device) -> None:
    """Check that sand in one tray never holds up sand in another, though trays share one frame."""
    bed = _bed(device)
    first = _add(bed, *[(0.01, 0.01, SPACING * k) for k in range(1, 16)])  # a heap in tray 0 reaching 0.30 m
    second = _add(bed, (0.01, 0.01, 0.30))  # a grain in flight at the same place in tray 1
    position = torch.cat([first, second])
    tray = torch.cat([torch.zeros(len(first), dtype=torch.long), torch.ones(len(second), dtype=torch.long)]).to(device)
    height = _top(position, tray, count=2)
    test.assertAlmostEqual(float(height[0, 5, 3]), SPACING * 15 + TOP, places=5)
    test.assertAlmostEqual(float(height[1, 5, 3]), TOP, places=5)
    test.assertTrue(torch.allclose(height[1], torch.full_like(height[1], TOP), atol=1e-6))


def test_cells_without_sand_hold_the_floor(test: unittest.TestCase, device: torch.device) -> None:
    """Check that a cell no bed particle reaches holds the floor level."""
    height = _top(_bed(device, keep=lambda p: p[:, 0] < 0.1))
    test.assertTrue(torch.allclose(height[0, :8], torch.full_like(height[0, :8], TOP), atol=1e-6))
    test.assertTrue(torch.all(height[0, 8:] == FLOOR))


for _function in (
    test_flat_bed,
    test_a_grain_in_flight_is_not_the_bed,
    test_a_grain_on_the_bed_joins_it,
    test_a_tall_heap_is_followed_to_its_top,
    test_trays_do_not_connect,
    test_cells_without_sand_hold_the_floor,
):
    add_function_test(TestBedTop, _function.__name__, _function)


if __name__ == "__main__":
    unittest.main()
