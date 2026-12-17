# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the sand contact model: ``reaction_solve``, ``NeSC``, ``LossWrench`` and ``wrench_error``."""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable

import torch
from torch import Tensor

from newton_neural._src.core import checkpoint
from newton_neural._src.core.rotation import multiply, rotate
from newton_neural.sand import (
    BodyElements,
    ContactMemory,
    LossWrench,
    NeSC,
    SandSurface,
    advance_memory,
    reaction_solve,
    wrench_error,
)
from newton_neural.tests.unittest_utils import FolderTestCase, add_function_test

DT = 0.005
IDENTITY = [0.0, 0.0, 0.0, 1.0]


def _box_inverse_inertia(mass: float, size: tuple[float, float, float] = (0.12, 0.08, 0.05)) -> Tensor:
    """Inverse mass and inverse principal moments of a solid box: the ``inverse_inertia`` row of a free body."""
    sx, sy, sz = size
    moments = [mass / 12 * v for v in (sy * sy + sz * sz, sx * sx + sz * sz, sx * sx + sy * sy)]
    return torch.tensor([1.0 / mass, *(1.0 / m for m in moments)])


def _drag(coefficient: float) -> Callable[[Tensor], Tensor]:
    """A limit that opposes any linear motion with ``coefficient`` times its direction and any rotation not at all."""

    def limit(direction: Tensor) -> Tensor:
        return torch.cat([-coefficient * direction[:, :3], torch.zeros_like(direction[:, 3:])], dim=1)

    return limit


def _bodies(device: torch.device, rows: int = 1) -> tuple[Tensor, Tensor]:
    """Inverse mass ``[rows]`` and inverse inertia tensor ``[rows, 3, 3]`` of identical bodies."""
    return torch.full((rows,), 0.5, device=device), torch.eye(3, device=device).repeat(rows, 1, 1) * 40.0


def _energy(twist: Tensor, inverse_mass: Tensor, inverse_inertia: Tensor) -> Tensor:
    linear = 0.5 * twist[:, :3].pow(2).sum(dim=1) / inverse_mass
    angular = (
        0.5 * (twist[:, 3:, None].transpose(1, 2) @ torch.linalg.solve(inverse_inertia, twist[:, 3:, None]))[:, 0, 0]
    )
    return linear + angular


def _sand(batch: int, device: torch.device) -> SandSurface:
    return SandSurface(torch.zeros(batch, 25, 15, device=device), (-0.5, -0.3), 0.04)


def _memory_of(twist: Tensor) -> ContactMemory:
    """The memory of bodies that rest, then move with ``twist`` for one step."""
    return advance_memory(ContactMemory.at_rest((len(twist),), dtype=twist.dtype, device=twist.device), twist, DT)


def _inputs(device: torch.device, rows: int = 2, depth: float = 0.03) -> dict[str, Tensor | BodyElements | SandSurface]:
    """Inputs of ``NeSC.wrench`` for rows that alternate between a box and a cylinder, ``depth`` deep in flat sand."""
    elements = BodyElements.stack(
        [BodyElements.box((0.12, 0.08, 0.05), spacing=0.02), BodyElements.cylinder(0.04, 0.06, spacing=0.02)]
    ).to(device)
    pose = torch.tensor([[0.1 * i, 0.0, 0.025 - depth, *IDENTITY] for i in range(rows)], device=device)
    twist = torch.tensor([[0.1, 0.0, -0.2, 0.0, 0.5, 0.0]] * rows, device=device)
    return {
        "elements": elements,
        "body": torch.arange(rows, device=device) % 2,
        "pose": pose,
        "twist": twist,
        "memory": _memory_of(twist),
        "surface": _sand(rows, device),
    }


def _nesc(device: torch.device, **options: float) -> NeSC:
    """A small NeSC whose last layer is no longer zero, so that its stress depends on the element."""
    nesc = NeSC(hidden_dim=16, layer_count=2, **options).to(device)
    with torch.no_grad():
        nesc.network[-1].weight.normal_(std=0.1)
    return nesc


class TestReactionSolve(unittest.TestCase):
    def test_strong_limit_stops_the_body_with_the_reaction(self) -> None:
        """Check that a limit far above what is needed stops the body with exactly the momentum change as force."""
        inverse_mass, inverse_inertia = _bodies(torch.device("cpu"))
        trial = torch.tensor([[0.0, 0.1, -0.3, 0.0, 0.0, 0.0]])
        wrench, left = reaction_solve(_drag(1e4), trial, inverse_mass, inverse_inertia, DT, 2)
        self.assertTrue(torch.allclose(left, torch.zeros_like(left), atol=1e-5))
        self.assertTrue(torch.allclose(wrench[:, :3], -trial[:, :3] / (DT * inverse_mass[:, None]), rtol=1e-4))

    def test_weak_limit_is_the_wrench(self) -> None:
        """Check that a limit below what is needed is exerted in full, and a zero limit exerts nothing."""
        inverse_mass, inverse_inertia = _bodies(torch.device("cpu"))
        trial = torch.tensor([[0.0, 0.0, -1.0, 0.0, 0.0, 0.0]])
        wrench, left = reaction_solve(_drag(2.0), trial, inverse_mass, inverse_inertia, DT, 2)
        self.assertAlmostEqual(float(wrench[0, 2]), 2.0, places=4)
        self.assertAlmostEqual(float(left[0, 2]), -1.0 + DT * 0.5 * 2.0, places=5)
        wrench, left = reaction_solve(_drag(0.0), trial, inverse_mass, inverse_inertia, DT, 2)
        self.assertTrue(torch.all(wrench == 0))
        self.assertTrue(torch.equal(left, trial))

    def test_energy_never_increases(self) -> None:
        """Check that whatever the limit, a solve leaves the body no more kinetic energy than the trial motion had."""
        generator = torch.Generator().manual_seed(0)
        inverse_mass, inverse_inertia = _bodies(torch.device("cpu"), rows=16)
        trial = torch.randn(16, 6, generator=generator)
        for coefficient in (0.5, 5.0, 50.0, 5e3):
            _, left = reaction_solve(_drag(coefficient), trial, inverse_mass, inverse_inertia, DT, 4)
            self.assertTrue(
                torch.all(
                    _energy(left, inverse_mass, inverse_inertia) <= _energy(trial, inverse_mass, inverse_inertia) + 1e-6
                )
            )


def test_nothing_in_the_air(test: unittest.TestCase, device: torch.device) -> None:
    """Check that a body far above the sand feels no force or torque, free or prescribed."""
    torch.manual_seed(0)
    nesc = NeSC(hidden_dim=16, layer_count=2).to(device)
    inverse_inertia = torch.stack([_box_inverse_inertia(2.0), torch.zeros(4)]).to(device)
    wrench = nesc.wrench(**_inputs(device, depth=-0.3), inverse_inertia=inverse_inertia)
    test.assertTrue(torch.all(wrench == 0))


def test_pushing_into_sand_pushes_back(test: unittest.TestCase, device: torch.device) -> None:
    """Check that a prescribed body pressed down into the bed is pushed up and against its sliding."""
    torch.manual_seed(0)
    nesc = NeSC(hidden_dim=16, layer_count=2).to(device)
    inputs = _inputs(device, rows=1)
    inputs["twist"] = torch.tensor([[0.2, 0.0, -0.1, 0.0, 0.0, 0.0]], device=device)
    inputs["memory"] = _memory_of(inputs["twist"])
    wrench = nesc.wrench(**inputs).detach()
    test.assertTrue(torch.isfinite(wrench).all())
    test.assertGreater(float(wrench[0, 2]), 0.0)  # up
    test.assertLess(float(wrench[0, 0]), 0.0)  # against the sliding


def test_inertial_pressure_adds_to_the_force(test: unittest.TestCase, device: torch.device) -> None:
    """Check that hitting the sand fast adds a push back that standing in it does not have."""
    torch.manual_seed(0)
    nesc = NeSC(hidden_dim=16, layer_count=2).to(device)
    with torch.no_grad():
        nesc.network[-1].bias.copy_(torch.tensor([1.0, 0.0, 3.0]))
    inputs = _inputs(device, rows=1)
    inputs["twist"] = torch.tensor([[0.0, 0.0, -1.0, 0.0, 0.0, 0.0]], device=device)
    inputs["memory"] = _memory_of(inputs["twist"])
    fast = nesc.wrench(**inputs).detach()
    with torch.no_grad():
        nesc.network[-1].bias.copy_(torch.tensor([1.0, 0.0, -20.0]))  # the same network with the term switched off
    off = nesc.wrench(**inputs).detach()
    test.assertGreater(float(fast[0, 2]), float(off[0, 2]) + 1.0)


def test_gradients(test: unittest.TestCase, device: torch.device) -> None:
    """Check that the wrench of free and prescribed bodies is finite and reaches every parameter of the network."""
    torch.manual_seed(0)
    nesc = _nesc(device)
    inverse_inertia = torch.stack([_box_inverse_inertia(2.0), torch.zeros(4)]).to(device)
    wrench = nesc.wrench(**_inputs(device), inverse_inertia=inverse_inertia)
    test.assertTrue(torch.isfinite(wrench).all())
    wrench.pow(2).sum().backward()
    for name, parameter in nesc.named_parameters():
        test.assertIsNotNone(parameter.grad, name)
        test.assertTrue(torch.isfinite(parameter.grad).all(), name)
    test.assertGreater(float(nesc.network[0].weight.grad.abs().sum()), 0.0)
    test.assertGreater(float(nesc.contact_level.grad.abs()), 0.0)  # the level where the contact starts is learned


def test_mixed_rows_match_separate_calls(test: unittest.TestCase, device: torch.device) -> None:
    """Check that free and prescribed rows in one call get the same wrenches as in calls of their own."""
    torch.manual_seed(1)
    nesc = _nesc(device)
    inputs = _inputs(device, rows=3)
    free_body = _box_inverse_inertia(2.0)
    inverse_inertia = torch.stack([free_body, torch.zeros(4), free_body]).to(device)
    together = nesc.wrench(**inputs, inverse_inertia=inverse_inertia)
    for rows in ([0, 2], [1]):
        index = torch.tensor(rows, device=device)
        part = dict(
            inputs,
            body=inputs["body"][index],
            pose=inputs["pose"][index],
            twist=inputs["twist"][index],
            memory=inputs["memory"].select(index),
            surface=inputs["surface"].select(index),
        )
        alone = nesc.wrench(**part, inverse_inertia=inverse_inertia[index])
        test.assertTrue(torch.allclose(together[index], alone, rtol=1e-4, atol=1e-4))


def test_free_rows_ignore_the_memory(test: unittest.TestCase, device: torch.device) -> None:
    """Check that a free body is given the memory of a body that has moved for good, whatever its row carries."""
    torch.manual_seed(0)
    nesc = _nesc(device)
    inputs = _inputs(device, rows=2)
    inverse_inertia = torch.stack([_box_inverse_inertia(2.0), torch.zeros(4)]).to(device)
    rested = dict(inputs, memory=ContactMemory.at_rest((2,), device=device))
    first = nesc.wrench(**inputs, inverse_inertia=inverse_inertia).detach()
    second = nesc.wrench(**rested, inverse_inertia=inverse_inertia).detach()
    # The free row is the same. (Not bit for bit: on a GPU the sum over elements is not deterministic.)
    test.assertTrue(torch.allclose(first[0], second[0], rtol=1e-4, atol=1e-5))
    test.assertFalse(torch.allclose(first[1], second[1]))  # the prescribed row reads it


def test_prescribed_rows_read_the_memory(test: unittest.TestCase, device: torch.device) -> None:
    """Check that a prescribed body that has just stopped is still pushed back along the direction it was moving in."""
    torch.manual_seed(0)
    nesc = NeSC(hidden_dim=16, layer_count=2).to(device)
    inputs = _inputs(device, rows=1)
    moving = torch.tensor([[0.2, 0.0, -0.1, 0.0, 0.0, 0.0]], device=device)
    memory = ContactMemory.at_rest((1,), device=device)
    for _ in range(100):  # moves for half a second
        memory = nesc.advance(memory, moving)
    stopped = torch.zeros(1, 6, device=device)
    for _ in range(4):  # and stops: the memory keeps the direction
        memory = nesc.advance(memory, stopped)
    test.assertGreater(float(memory.strength), 0.99)
    pushing = nesc.wrench(**dict(inputs, twist=stopped, memory=memory)).detach()
    forgotten = nesc.wrench(**dict(inputs, twist=stopped, memory=ContactMemory.at_rest((1,), device=device))).detach()
    test.assertGreater(float(pushing[0, 2]), 0.0)  # up: the sand still opposes the remembered press
    test.assertGreater(float(pushing[0, 2]), float(forgotten[0, 2]))  # and more than for a body that never moved


def test_free_body_is_held(test: unittest.TestCase, device: torch.device, load: float) -> None:
    """Check that a strong limit holds a free body at rest against its weight and the load pressing it down."""
    torch.manual_seed(0)
    nesc = NeSC(hidden_dim=16, layer_count=2, iteration_count=8).to(device)
    with torch.no_grad():
        nesc.network[-1].bias.copy_(torch.tensor([6.0, 6.0, -10.0]))  # a stress far above what holds the body
    mass = 2.0
    inputs = _inputs(device, rows=1)
    inputs["body"] = torch.zeros(1, dtype=torch.long, device=device)
    inputs["twist"] = torch.zeros(1, 6, device=device)
    inputs["memory"] = ContactMemory.at_rest((1,), device=device)
    external = torch.tensor([[0.0, 0.0, -load, 0.0, 0.0, 0.0]], device=device)
    wrench = nesc.wrench(
        **inputs, inverse_inertia=_box_inverse_inertia(mass)[None].to(device), external_wrench=external
    ).detach()
    expected = mass * nesc.gravity + load
    test.assertAlmostEqual(float(wrench[0, 2]), expected, delta=0.05 * expected)
    test.assertLess(float(wrench[0, :2].abs().max()), 0.02 * expected)


def test_free_rows_turn_with_the_body(test: unittest.TestCase, device: torch.device) -> None:
    """Check that turning a free body, its motion and its load about the vertical turns its wrench the same way.

    The bed is flat, so only the inertia of the tilted, spinning box in world axes tells the turned row from the first.
    """
    torch.manual_seed(0)
    nesc = _nesc(device)
    inputs = _inputs(device, rows=2)
    inputs["body"] = torch.zeros(2, dtype=torch.long, device=device)
    axis = torch.tensor([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    tilt = torch.cat([math.sin(0.35) * axis, torch.tensor([math.cos(0.35)])])
    turn = torch.tensor([0.0, 0.0, math.sin(0.35), math.cos(0.35)])  # a turn of 0.7 rad
    pose = torch.stack([tilt, multiply(turn, tilt)]).to(device)
    inputs["pose"] = torch.cat([inputs["pose"][:, :3], pose], dim=1)

    def turned(vector: Tensor) -> Tensor:
        """A row ``[6]`` and the same row turned, as ``[2, 6]``."""
        return torch.stack([vector, torch.cat([rotate(turn, vector[:3]), rotate(turn, vector[3:])])])

    inputs["twist"] = turned(torch.tensor([0.1, -0.2, -0.3, 3.0, -2.0, 4.0])).to(device)
    inputs["memory"] = _memory_of(inputs["twist"])
    load = turned(torch.tensor([1.0, 2.0, -3.0, 0.3, -0.2, 0.1])).to(device)
    inverse_inertia = _box_inverse_inertia(2.0).expand(2, 4).to(device)
    wrench = nesc.wrench(**inputs, inverse_inertia=inverse_inertia, external_wrench=load).detach()
    test.assertGreater(float(wrench.abs().max()), 1.0)
    test.assertTrue(torch.allclose(wrench[1], turned(wrench[0].cpu())[1].to(device), rtol=1e-3, atol=1e-3))


class TestNeSC(FolderTestCase):
    def test_save_and_load(self) -> None:
        """Check that a saved model comes back with the same configuration and the same wrenches."""
        torch.manual_seed(0)
        nesc = _nesc(torch.device("cpu"), iteration_count=3, frame_dt=0.01)
        path = self.folder / "nesc.pt"
        nesc.save(path)
        loaded = NeSC.load(path)
        self.assertEqual(loaded.config(), nesc.config())
        inputs = _inputs(torch.device("cpu"))
        with torch.no_grad():
            self.assertTrue(torch.equal(nesc.wrench(**inputs), loaded.wrench(**inputs)))

    def test_load_refuses_another_model(self) -> None:
        """Check that a checkpoint of another model is refused with its name."""
        path = self.folder / "other.pt"
        checkpoint.write(path, {"model": "Other"}, {})
        with self.assertRaisesRegex(ValueError, "Other"):
            NeSC.load(path)


class TestLossAndEvaluation(unittest.TestCase):
    def test_loss_hand_values(self) -> None:
        """Check that a row's error is the mean over components after the scales, and free rows count more."""
        loss = LossWrench(force_scale=100.0, torque_scale=10.0, free_weight=3.0)
        reference = torch.zeros(2, 6)
        predicted = torch.tensor([[100.0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 20.0, 0]])
        self.assertAlmostEqual(float(loss(predicted, reference)), (1 / 6 + 4 / 6) / 2, places=6)
        free = torch.tensor([False, True])
        self.assertAlmostEqual(float(loss(predicted, reference, free)), (1 / 6 + 3 * 4 / 6) / 4, places=6)

    def test_error_hand_values(self) -> None:
        """Check that the pooled error is the size of the miss over the size of the reference, as a percentage."""
        reference = torch.tensor([[3.0, 4.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        self.assertAlmostEqual(wrench_error(reference, reference).force_error, 0.0)
        miss = wrench_error(torch.zeros_like(reference), reference)
        self.assertAlmostEqual(miss.force_error, 100.0)
        self.assertAlmostEqual(miss.force_rms, math.sqrt(25 / 2))
        self.assertEqual(miss.rows, 2)
        half = reference.clone()
        half[0, :3] *= 1.5
        self.assertAlmostEqual(wrench_error(half, reference).force_error, 50.0, places=4)
        wrong = torch.tensor([[0.0] * 6, [6.0, 8.0, 0.0, 0.0, 0.0, 0.0]])
        picked = wrench_error(wrong, reference, select=torch.tensor([True, False]))
        self.assertEqual(picked.rows, 1)
        self.assertAlmostEqual(picked.force_error, 100.0)
        self.assertTrue(math.isnan(picked.torque_error))  # a reference without torque has no torque error


for _function in (
    test_nothing_in_the_air,
    test_pushing_into_sand_pushes_back,
    test_inertial_pressure_adds_to_the_force,
    test_gradients,
    test_mixed_rows_match_separate_calls,
    test_free_rows_ignore_the_memory,
    test_prescribed_rows_read_the_memory,
    test_free_rows_turn_with_the_body,
):
    add_function_test(TestNeSC, _function.__name__, _function)
add_function_test(TestNeSC, "test_free_body_is_held", test_free_body_is_held, load=0.0)
add_function_test(TestNeSC, "test_free_body_is_held_under_a_load", test_free_body_is_held, load=30.0)


if __name__ == "__main__":
    unittest.main()
