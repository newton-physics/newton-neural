# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the memory of a body's motion: ``ContactMemory``, ``advance_memory`` and ``scan_memory``."""

from __future__ import annotations

import math
import unittest

import torch

from newton_neural._src.sand.memory import TIME_CONSTANTS
from newton_neural.sand import ContactMemory, advance_memory, reset_memory, scan_memory
from newton_neural.tests.unittest_utils import add_function_test

DT = 0.005
MOVING = torch.tensor([[0.3, 0.0, -0.4, 0.0, 0.0, 0.0]], dtype=torch.float64)  # size 0.5 m/s


class TestContactMemory(unittest.TestCase):
    pass


def _rest(device: torch.device) -> ContactMemory:
    return ContactMemory.at_rest((1,), dtype=torch.float64, device=device)


def test_a_body_at_rest_remembers_nothing(test: unittest.TestCase, device: torch.device) -> None:
    """Check that without motion the memory stays at zero, with zero strength."""
    memory = _rest(device)
    for _ in range(10):
        memory = advance_memory(memory, torch.zeros(1, 6, dtype=torch.float64, device=device), DT)
    test.assertTrue(torch.equal(memory.direction, torch.zeros(1, 6, dtype=torch.float64, device=device)))
    test.assertTrue(torch.equal(memory.moving, torch.zeros(1, 4, dtype=torch.float64, device=device)))
    test.assertEqual(float(memory.strength), 0.0)


def test_after_a_stop_the_direction_stays_and_the_averages_decay(test: unittest.TestCase, device: torch.device) -> None:
    """Check that a body that stops keeps its direction exactly while the averages fall by their time constants."""
    memory = _rest(device)
    for _ in range(200):
        memory = advance_memory(memory, MOVING.to(device), DT)
    at_stop = memory
    test.assertGreater(float(at_stop.strength), 0.99)  # it has a direction to keep
    still = torch.zeros(1, 6, dtype=torch.float64, device=device)
    steps = 40
    for _ in range(steps):
        memory = advance_memory(memory, still, DT)
    test.assertTrue(torch.equal(memory.direction, at_stop.direction))
    decay = torch.tensor([math.exp(-steps * DT / tau) for tau in TIME_CONSTANTS], dtype=torch.float64, device=device)
    test.assertTrue(torch.allclose(memory.moving, at_stop.moving * decay, rtol=1e-12))


def test_scan_equals_repeated_steps_and_resets_at_starts(test: unittest.TestCase, device: torch.device) -> None:
    """Check that scanning recorded episodes equals stepping through them, restarting at every episode start."""
    generator = torch.Generator().manual_seed(0)
    twist = (torch.rand(3, 60, 6, generator=generator, dtype=torch.float64) - 0.5).to(device)
    twist[:, 20:30] = 0.0  # a stop in the middle
    start = torch.zeros(3, 60, dtype=torch.bool, device=device)
    start[:, 0] = True
    start[1, 25] = True  # a second episode begins in world 1
    scanned = scan_memory(twist, start, dt=DT)
    test.assertEqual(tuple(scanned.direction.shape), (3, 60, 6))
    test.assertEqual(tuple(scanned.moving.shape), (3, 60, 4))
    memory = ContactMemory.at_rest((3,), dtype=torch.float64, device=device)
    for k in range(60):
        memory = reset_memory(memory, start[:, k])
        memory = advance_memory(memory, twist[:, k], DT)
        test.assertTrue(torch.equal(scanned.direction[:, k], memory.direction))
        test.assertTrue(torch.equal(scanned.moving[:, k], memory.moving))
    fresh = advance_memory(ContactMemory.at_rest((1,), dtype=torch.float64, device=device), twist[1:2, 25], DT)
    test.assertTrue(torch.equal(scanned.direction[1, 25], fresh.direction[0]))  # as if nothing had come before
    alone = scan_memory(twist, None, dt=DT)  # only the first frame is a start
    test.assertTrue(torch.equal(alone.direction[0], scanned.direction[0]))
    test.assertFalse(torch.equal(alone.direction[1, 25:], scanned.direction[1, 25:]))


def test_the_memory_is_the_same_at_any_step_length(test: unittest.TestCase, device: torch.device) -> None:
    """Check that a steadily moving body has the same memory after the same time at step lengths dt and dt / 2."""
    twist = MOVING.to(device)
    coarse, fine = _rest(device), _rest(device)
    for _ in range(40):
        coarse = advance_memory(coarse, twist, DT)
    for _ in range(80):
        fine = advance_memory(fine, twist, DT / 2)
    test.assertTrue(torch.allclose(coarse.direction, fine.direction, rtol=1e-10))
    test.assertTrue(torch.allclose(coarse.moving, fine.moving, rtol=1e-10))


def test_held_memory_and_selection(test: unittest.TestCase, device: torch.device) -> None:
    """Check that a held memory has full strength and every average at one, and that rows can be selected."""
    held = ContactMemory.held((4,), device=device)
    test.assertTrue(torch.equal(held.strength, torch.ones(4, device=device)))
    test.assertTrue(torch.equal(held.moving, torch.ones(4, 4, device=device)))
    twist = torch.randn(4, 6, device=device)
    memory = advance_memory(ContactMemory.at_rest((4,), device=device), twist, DT)
    picked = memory.select(torch.tensor([3, 1], device=device))
    test.assertTrue(torch.equal(picked.direction, memory.direction[[3, 1]]))
    test.assertTrue(torch.equal(picked.moving, memory.moving[[3, 1]]))
    test.assertTrue(torch.equal(picked.strength, memory.strength[[3, 1]]))


for _function in (
    test_a_body_at_rest_remembers_nothing,
    test_after_a_stop_the_direction_stays_and_the_averages_decay,
    test_scan_equals_repeated_steps_and_resets_at_starts,
    test_the_memory_is_the_same_at_any_step_length,
    test_held_memory_and_selection,
):
    add_function_test(TestContactMemory, _function.__name__, _function)


if __name__ == "__main__":
    unittest.main()
