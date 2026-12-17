# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the sand geometry: ``BodyElements``, ``SandBody``, ``SandSurface`` and ``contact_geometry``."""

from __future__ import annotations

import math
import unittest

import torch

from newton_neural._src.core.rotation import to_matrix
from newton_neural.sand import BodyElements, SandBody, SandSurface, contact_geometry
from newton_neural.tests.unittest_utils import add_function_test

IDENTITY = [0.0, 0.0, 0.0, 1.0]


def _flat(batch: int, device: torch.device | str = "cpu", level: float = 0.0) -> SandSurface:
    return SandSurface(torch.full((batch, 25, 15), level, device=device), (-0.5, -0.3), 0.04)


def _pose(x: float, y: float, z: float, device: torch.device | str = "cpu") -> torch.Tensor:
    return torch.tensor([[x, y, z, *IDENTITY]], device=device)


class TestBodyElements(unittest.TestCase):
    def test_box_area_and_normals(self) -> None:
        """Check that the elements of a box add up to its surface area and face outward."""
        size = (0.3, 0.2, 0.1)
        elements = BodyElements.box(size, spacing=0.03)
        area = 2 * (size[0] * size[1] + size[0] * size[2] + size[1] * size[2])
        self.assertAlmostEqual(float(elements.areas.sum()), area, places=5)
        self.assertTrue(torch.allclose(elements.normals.norm(dim=-1), torch.ones(1, elements.element_count)))
        half = torch.tensor(size) / 2
        for axis in range(3):  # a face center sits at half the edge length along its normal
            face = elements.normals[0, :, axis] == 1.0
            self.assertTrue(torch.allclose(elements.points[0, face, axis], half[axis].expand(int(face.sum()))))

    def test_box_thin_faces_get_an_element(self) -> None:
        """Check that a face thinner than the spacing is still sampled."""
        elements = BodyElements.box((0.3, 0.2, 0.005), spacing=0.05)
        self.assertAlmostEqual(float(elements.areas.sum()), 2 * (0.3 * 0.2 + 0.3 * 0.005 + 0.2 * 0.005), places=5)

    def test_cylinder_area_and_normals(self) -> None:
        """Check that the elements of a cylinder add up to its area, with horizontal side normals and vertical caps."""
        radius, height = 0.06, 0.1
        elements = BodyElements.cylinder(radius, height, spacing=0.01)
        area = 2 * math.pi * radius * height + 2 * math.pi * radius * radius
        self.assertAlmostEqual(float(elements.areas.sum()), area, delta=1e-4)
        self.assertTrue(torch.allclose(elements.normals.norm(dim=-1), torch.ones(1, elements.element_count), atol=1e-6))
        cap = elements.normals[0, :, 2].abs() > 0.5
        self.assertTrue(torch.allclose(elements.points[0, cap, 2].abs(), torch.full((int(cap.sum()),), 0.5 * height)))
        self.assertTrue(torch.all(elements.normals[0, ~cap, 2] == 0))

    def test_stack_pads_with_zero_area(self) -> None:
        """Check that stacked bodies share one element count, and the padding of the smaller body has no area."""
        small, large = BodyElements.box((0.1, 0.1, 0.1), spacing=0.05), BodyElements.box((0.3, 0.3, 0.1), spacing=0.05)
        both = BodyElements.stack([small, large])
        self.assertEqual(tuple(both.areas.shape), (2, large.element_count))
        self.assertEqual(int(both.mask[0].sum()), small.element_count)
        self.assertEqual(int(both.mask[1].sum()), large.element_count)
        self.assertAlmostEqual(float(both.areas[0].sum()), float(small.areas.sum()), places=6)

    def test_validation(self) -> None:
        """Check that mismatched shapes are refused with a message that says what is expected."""
        with self.assertRaisesRegex(ValueError, "shaped"):
            BodyElements(torch.zeros(4, 3), torch.zeros(4, 3), torch.zeros(4))


class TestSandBody(unittest.TestCase):
    def test_validation_hash_and_inertia(self) -> None:
        """Check that a body refuses what cannot be one, hashes by its value and has the moments of a solid."""
        self.assertEqual(hash(SandBody("box", [0.1, 0.1, 0.1])), hash(SandBody("box", (0.1, 0.1, 0.1))))
        for arguments, message in (
            (("sphere", (0.1,)), "box"),
            (("cylinder", (0.1, 0.1, 0.1)), "sizes"),
            (("box", (0.1, -0.1, 0.1)), "positive"),
            (("box", (0.1, 0.1, 0.1), 0.0), "mass"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                SandBody(*arguments)
        prescribed = SandBody("box", (0.1, 0.1, 0.1))
        with self.assertRaisesRegex(ValueError, "moments"):
            prescribed.moments()
        self.assertTrue(torch.all(prescribed.inverse_inertia() == 0))
        box = SandBody("box", (0.2, 0.1, 0.1), mass=3.0)
        moments = box.moments()
        self.assertAlmostEqual(moments[0], 3.0 / 12 * (0.1**2 + 0.1**2))
        self.assertAlmostEqual(moments[2], 3.0 / 12 * (0.2**2 + 0.1**2))
        inverse = box.inverse_inertia()
        self.assertAlmostEqual(float(inverse[0]), 1 / 3.0, places=6)
        self.assertAlmostEqual(float(inverse[1]), 1 / moments[0], places=3)
        side, _, axis = SandBody("cylinder", (0.05, 0.1), mass=2.0).moments()
        self.assertAlmostEqual(side, 2.0 * (3 * 0.05**2 + 0.1**2) / 12)
        self.assertAlmostEqual(axis, 0.5 * 2.0 * 0.05**2)


class TestSandSurface(unittest.TestCase):
    def test_sample_reads_cell_centers_exactly(self) -> None:
        """Check that a cell center reads the value of the cell and the midpoint of two cells their mean."""
        height = torch.arange(25 * 15, dtype=torch.float32).reshape(1, 25, 15)
        surface = SandSurface(height, (-0.5, -0.3), 0.04)
        center = torch.tensor([[[-0.5 + 3.5 * 0.04, -0.3 + 4.5 * 0.04]]])
        self.assertAlmostEqual(float(surface.sample(center)), float(height[0, 3, 4]), places=3)
        midpoint = torch.tensor([[[-0.5 + 4.0 * 0.04, -0.3 + 4.5 * 0.04]]])
        self.assertAlmostEqual(
            float(surface.sample(midpoint)), float(0.5 * (height[0, 3, 4] + height[0, 4, 4])), places=3
        )

    def test_sample_is_linear_and_clamped(self) -> None:
        """Check that a tilted plane is read exactly inside the grid and the edge value is held outside it."""
        x = (torch.arange(25, dtype=torch.float32) + 0.5) * 0.04 - 0.5
        surface = SandSurface((0.5 * x)[None, :, None].expand(1, 25, 15).contiguous(), (-0.5, -0.3), 0.04)
        inside = torch.tensor([[[-0.123, 0.0], [0.2, 0.1]]])
        self.assertTrue(torch.allclose(surface.sample(inside), 0.5 * inside[..., 0], atol=1e-5))
        outside = surface.sample(torch.tensor([[[5.0, 0.0], [-5.0, 0.0]]]))
        self.assertTrue(torch.allclose(outside, 0.5 * x[[-1, 0]][None], atol=1e-3))

    def test_one_field_per_row(self) -> None:
        """Check that each batch row reads its own field."""
        surface = SandSurface(torch.stack([torch.zeros(25, 15), torch.ones(25, 15)]), (-0.5, -0.3), 0.04)
        values = surface.sample(torch.zeros(2, 3, 2))
        self.assertTrue(torch.all(values[0] == 0) and torch.all(values[1] == 1))


def test_flat_depth(test: unittest.TestCase, device: torch.device) -> None:
    """Check that on a flat bed an element is as deep as the bed is above it, and only low elements carry force."""
    elements = BodyElements.box((0.1, 0.1, 0.1), spacing=0.025).to(device)
    contact = contact_geometry(
        elements, torch.zeros(1, dtype=torch.long, device=device), _pose(0.0, 0.0, 0.02, device), _flat(1, device)
    )
    bottom = elements.points[0, :, 2] < -0.04
    test.assertTrue(
        torch.allclose(contact.depth[0, bottom], torch.full((int(bottom.sum()),), 0.03, device=device), atol=1e-6)
    )
    top = elements.points[0, :, 2] > 0.04
    test.assertTrue(
        torch.allclose(contact.depth[0, top], torch.full((int(top.sum()),), -0.07, device=device), atol=1e-6)
    )
    engaged = torch.zeros(elements.element_count, dtype=torch.bool, device=device)
    engaged[contact.column] = True
    test.assertTrue(torch.all(engaged[bottom]))
    test.assertFalse(torch.any(engaged[top]))
    test.assertTrue(torch.all(contact.row == 0))
    test.assertTrue(torch.all(contact.gate[0, bottom] == 1))
    test.assertTrue(torch.all(contact.gate[0, top] == 0))
    test.assertTrue(torch.allclose(contact.engagement[0, bottom], contact.depth[0, bottom]))  # no hole, no mound


def test_invariance(test: unittest.TestCase, device: torch.device) -> None:
    """Check that on a flat bed moving the body sideways or turning it about the vertical changes no depth or area."""
    elements = BodyElements.box((0.12, 0.06, 0.08), spacing=0.02).to(device)
    body = torch.zeros(1, dtype=torch.long, device=device)
    reference = contact_geometry(elements, body, _pose(0.0, 0.0, 0.03, device), _flat(1, device))
    moved = contact_geometry(elements, body, _pose(0.21, -0.07, 0.03, device), _flat(1, device))
    test.assertTrue(torch.allclose(reference.depth, moved.depth, atol=1e-6))
    test.assertTrue(torch.allclose(reference.engaged_area, moved.engaged_area, atol=1e-7))
    yaw = 0.7
    turned = torch.tensor([[0.0, 0.0, 0.03, 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]], device=device)
    around = contact_geometry(elements, body, turned, _flat(1, device))
    test.assertAlmostEqual(float(reference.engaged_area.sum()), float(around.engaged_area.sum()), places=5)
    test.assertTrue(torch.allclose(reference.depth.sort().values, around.depth.sort().values, atol=1e-5))


def test_level_follows_the_bed(test: unittest.TestCase, device: torch.device) -> None:
    """Check that raising the whole bed deepens every element by as much, and one disturbed cell changes nothing."""
    elements = BodyElements.box((0.1, 0.1, 0.1), spacing=0.025).to(device)
    body = torch.zeros(1, dtype=torch.long, device=device)
    pose = _pose(0.0, 0.0, 0.02, device)
    flat = contact_geometry(elements, body, pose, _flat(1, device))
    raised = contact_geometry(elements, body, pose, _flat(1, device, level=0.01))
    test.assertTrue(torch.allclose(raised.depth, flat.depth + 0.01, atol=1e-6))
    bumpy = _flat(1, device)
    bumpy.height[0, 14, 7] = 0.2  # one high cell under a few ring points: it moves their mean, not their median
    bump = contact_geometry(elements, body, pose, bumpy)
    test.assertTrue(torch.allclose(bump.depth, flat.depth, atol=1e-6))


def test_lowest_element(test: unittest.TestCase, device: torch.device) -> None:
    """Check that the lowest element of a box sits half its height below the center, and turning changes that."""
    elements = BodyElements.box((0.12, 0.08, 0.05), spacing=0.02).to(device)
    upright = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device)
    test.assertAlmostEqual(float(elements.lowest(to_matrix(upright))), -0.025, places=6)
    half = math.sqrt(0.5)
    on_its_side = torch.tensor([half, 0.0, 0.0, half], device=device)  # a quarter turn about x: the y edge points down
    test.assertAlmostEqual(float(elements.lowest(to_matrix(on_its_side))), -0.04, places=6)


def test_padding_carries_nothing(test: unittest.TestCase, device: torch.device) -> None:
    """Check that padded elements of a stacked set are never engaged and add no area."""
    elements = BodyElements.stack(
        [BodyElements.box((0.05, 0.05, 0.05), spacing=0.025), BodyElements.box((0.2, 0.2, 0.1), spacing=0.025)]
    ).to(device)
    contact = contact_geometry(
        elements, torch.zeros(1, dtype=torch.long, device=device), _pose(0.0, 0.0, 0.0, device), _flat(1, device)
    )
    real = int(elements.mask[0].sum())
    test.assertTrue(torch.all(contact.column < real))
    test.assertTrue(torch.all(contact.gate[0, real:] == 0))
    test.assertTrue(torch.all(contact.engaged_area[0, real:] == 0))


def test_guard_keeps_a_body_in_the_air_free(test: unittest.TestCase, device: torch.device) -> None:
    """Check that one thrown particle under a body 30 cm above the bed engages none of its elements.

    Without the guard, the sand on top of its up-facing elements would read metres deep.
    """
    elements = BodyElements.box((0.12, 0.08, 0.05), spacing=0.02).to(device)
    body = torch.zeros(1, dtype=torch.long, device=device)
    surface = _flat(1, device)
    surface.height[0, 12, 7] = 6.0
    contact = contact_geometry(elements, body, _pose(0.0, 0.0, 0.30, device), surface)
    up = contact.normal[..., 2].clamp(0, 1)
    test.assertGreater(float(((1 - up) * contact.depth + up * contact.above).max()), 1.0)  # without the guard
    test.assertEqual(contact.row.numel(), 0)
    test.assertTrue(torch.all(contact.gate == 0))
    test.assertTrue(torch.all(contact.engagement < -0.1))


def test_sand_on_top_buries_an_up_facing_element(test: unittest.TestCase, device: torch.device) -> None:
    """Check that an up-facing element is engaged by the sand that lies on it, not by the free surface level."""
    elements = BodyElements.box((0.2, 0.2, 0.1), spacing=0.025).to(device)
    body = torch.zeros(1, dtype=torch.long, device=device)
    pose = _pose(0.0, 0.0, 0.0, device)  # the top face is 5 cm above the flat bed
    top = elements.normals[0, :, 2] == 1.0
    middle = top & (elements.points[0, :, :2] > -0.06).all(-1) & (elements.points[0, :, :2] < 0.02).all(-1)
    test.assertGreater(int(middle.sum()), 4)
    flat = contact_geometry(elements, body, pose, _flat(1, device))
    test.assertTrue(torch.all(flat.engagement[0, top] < -0.04))
    mound = _flat(1, device)
    mound.height[0, 11:14, 6:9] = 0.07  # sand heaped over the middle of the top face, 2 cm deep
    covered = contact_geometry(elements, body, pose, mound)
    test.assertTrue(torch.all(covered.engagement[0, middle] > 0.015))
    side = (elements.normals[0, :, 2] == 0.0) & (elements.points[0, :, 2] < 0)
    test.assertTrue(torch.allclose(covered.engagement[0, side], flat.engagement[0, side], atol=1e-3))  # ring only
    spike = _flat(1, device)
    spike.height[0, 12, 7] = 0.5  # one thrown particle's column does not bury the element beyond the load limit
    limited = contact_geometry(elements, body, pose, spike)
    test.assertGreater(float(limited.above[0, middle].max()), 0.1)  # well past depth + load limit, 3 cm
    test.assertTrue(torch.all(limited.engagement[0, top] <= limited.depth[0, top] + 0.08 + 1e-6))


def test_no_sand_at_the_place_carries_nothing(test: unittest.TestCase, device: torch.device) -> None:
    """Check that a down-facing element over a hole in the sand carries nothing, and an up-facing one always can."""
    elements = BodyElements.box((0.1, 0.1, 0.1), spacing=0.025).to(device)
    body = torch.zeros(1, dtype=torch.long, device=device)
    pose = _pose(0.0, 0.0, 0.02, device)
    held = contact_geometry(elements, body, pose, _flat(1, device))
    bottom = elements.normals[0, :, 2] == -1.0
    test.assertTrue(torch.all(held.bearing[0, bottom] == 1))
    hole = _flat(1, device)
    hole.height[0, 10:15, 5:10] = -0.2  # an old footprint: the body is held inside it
    inside = contact_geometry(elements, body, pose, hole)
    test.assertTrue(torch.all(inside.bearing[0, bottom] == 0))
    test.assertTrue(torch.all(inside.gate[0, bottom] == 0))
    test.assertTrue(torch.all(inside.engaged_area[0, bottom] == 0))
    test.assertTrue(torch.all(inside.bearing[0, elements.normals[0, :, 2] == 1.0] == 1))


def test_confinement_and_facing(test: unittest.TestCase, device: torch.device) -> None:
    """Check that the confinement and facing areas of an element tell the middle of a sole from its corner.

    On a wide plate lying in the sand, an element in the middle of the sole is more confined than one at its corner.
    The engaged area facing the sole's way is the sole's area, and the area facing against it is the top face's, which
    counts only when the sand is over it.
    """
    body = torch.zeros(1, dtype=torch.long, device=device)
    buried = BodyElements.box((0.3, 0.3, 0.02), spacing=0.02).to(device)
    contact = contact_geometry(buried, body, _pose(0.0, 0.0, 0.0, device), _flat(1, device, level=0.05))
    sole = (buried.normals[0, :, 2] == -1.0).nonzero()[:, 0]
    radial = buried.points[0, sole, :2].norm(dim=-1)
    middle, corner = sole[radial.argmin()], sole[radial.argmax()]
    test.assertGreater(float(contact.confinement[0, middle, 1]), 1.5 * float(contact.confinement[0, corner, 1]))
    test.assertGreater(float(contact.confinement[0, middle, 0]), 1.5 * float(contact.confinement[0, corner, 0]))
    test.assertAlmostEqual(float(contact.facing_area[0, middle, 0]), 0.09, delta=0.005)
    test.assertAlmostEqual(float(contact.facing_area[0, middle, 1]), 0.09, delta=0.005)
    test.assertTrue(torch.all(contact.confinement[0, buried.areas[0] == 0] == 0))
    sunk = BodyElements.box((0.3, 0.3, 0.1), spacing=0.02).to(device)  # half sunk: the top face stands in the air
    contact = contact_geometry(sunk, body, _pose(0.0, 0.0, 0.0, device), _flat(1, device))
    sole = (sunk.normals[0, :, 2] == -1.0).nonzero()[:, 0]
    test.assertAlmostEqual(float(contact.facing_area[0, sole[0], 0]), 0.09, delta=0.005)
    test.assertAlmostEqual(float(contact.facing_area[0, sole[0], 1]), 0.0, delta=0.005)


def test_height_above_the_floor(test: unittest.TestCase, device: torch.device) -> None:
    """Check that an element's height above the floor is read from the surface, and infinite without a floor."""
    elements = BodyElements.box((0.1, 0.1, 0.1), spacing=0.05).to(device)
    body = torch.zeros(1, dtype=torch.long, device=device)
    pose = _pose(0.0, 0.0, 0.0, device)
    known = _flat(1, device)
    known.floor = -0.3
    contact = contact_geometry(elements, body, pose, known)
    test.assertTrue(torch.allclose(contact.height[0], elements.points[0, :, 2] + 0.3, atol=1e-6))
    test.assertTrue(torch.all(torch.isinf(contact_geometry(elements, body, pose, _flat(1, device)).height)))
    test.assertEqual(known.select(torch.tensor([0], device=device)).floor, -0.3)


for _function in (
    test_flat_depth,
    test_invariance,
    test_level_follows_the_bed,
    test_lowest_element,
    test_padding_carries_nothing,
    test_guard_keeps_a_body_in_the_air_free,
    test_sand_on_top_buries_an_up_facing_element,
    test_no_sand_at_the_place_carries_nothing,
    test_confinement_and_facing,
    test_height_above_the_floor,
):
    add_function_test(TestBodyElements, _function.__name__, _function)


if __name__ == "__main__":
    unittest.main()
