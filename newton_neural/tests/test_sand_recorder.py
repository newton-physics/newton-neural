# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``SandTray`` and ``SandRecorder``: the recording format, the free-body identity, and the primitives."""

from __future__ import annotations

import contextlib
import tempfile
import unittest
from functools import cache
from pathlib import Path

import numpy as np
import torch

from newton_neural.data import TrajectoryDataset, TrajectoryWindows
from newton_neural.sand import (
    PRIMITIVES,
    ContactMemory,
    NeSC,
    PrimitiveBase,
    PrimitiveLoaded,
    SandBody,
    SandMotion,
    SandRecorder,
    SandTray,
    dataset_bodies,
    dataset_elements,
    dataset_surface,
    scan_memory,
)

BODIES = (SandBody("box", (0.12, 0.08, 0.05)), SandBody("box", (0.12, 0.08, 0.05), mass=2.0))
"""A prescribed and a free body, one per tray."""

EPISODE_COUNT = 2
EPISODE_FRAMES = 30
SETTLE_FRAMES = 20
DT = 0.005


_FOLDERS = contextlib.ExitStack()


def tearDownModule() -> None:
    _FOLDERS.close()


@cache
def _recorded() -> str:
    """Record the small dataset once for all tests; it needs the MPM solver, which is the slow part."""
    folder = Path(_FOLDERS.enter_context(tempfile.TemporaryDirectory(prefix="sand_recorder_test_"))) / "data"
    SandRecorder(
        BODIES,
        episode_frames=EPISODE_FRAMES,
        episode_count=EPISODE_COUNT,
        settle_frame_count=SETTLE_FRAMES,
        dt=DT,
        device="cpu",
        seed=3,
    ).record(folder)
    return str(folder)


def _frames(length: int) -> tuple[TrajectoryDataset, dict[str, torch.Tensor]]:
    """All windows of ``length`` steps of the small recording."""
    dataset = TrajectoryDataset(_recorded())
    windows = TrajectoryWindows(dataset, length)
    return dataset, windows.batch(torch.arange(len(windows))).frames


class _Ramp(PrimitiveBase):
    """A prescribed body that moves on known lines: 1 mm sideways and 2 mm down every step."""

    def sample(self, rng: np.random.Generator, body: SandBody, steps: int, dt: float) -> SandMotion:
        k = torch.arange(steps, dtype=torch.float32)
        pose = torch.zeros(steps, 7)
        pose[:, 0], pose[:, 2], pose[:, 6] = 0.001 * k, 0.03 - 0.002 * k, 1.0
        twist = torch.zeros(steps, 6)
        twist[:, 0], twist[:, 2] = 0.001 / dt, -0.002 / dt
        return SandMotion(pose, twist, torch.zeros(steps, 6))


class TestPrimitives(unittest.TestCase):
    def test_primitives_draw_motions_that_fit_their_bodies(self) -> None:
        """Check that every primitive draws finite motions that keep a body clear of the walls of a default tray.

        The poses have unit quaternions, and the linear twist of a prescribed body is the central difference of its
        poses. A primitive for free bodies refuses a prescribed one.
        """
        rng = np.random.default_rng(0)
        half_width = 0.28  # the interior of a default tray is 0.284 m from its center to the wall
        bodies = [*BODIES, SandBody("box", (0.208, 0.076, 0.05)), SandBody("cylinder", (0.05, 0.1))]
        for primitive in PRIMITIVES:
            name = type(primitive).__name__
            for body in bodies:
                if primitive.free != (body.mass is not None):
                    continue
                reach = float(body.elements().points.norm(dim=-1).max())
                for _ in range(10):
                    motion = primitive.sample(rng, body, 800, DT)
                    self.assertEqual(tuple(motion.pose.shape), (800, 7), name)
                    self.assertEqual(tuple(motion.twist.shape), (800, 6), name)
                    self.assertEqual(tuple(motion.load.shape), (800, 6), name)
                    self.assertTrue(torch.isfinite(motion.pose).all() and torch.isfinite(motion.twist).all(), name)
                    self.assertTrue(torch.allclose(motion.pose[:, 3:].norm(dim=-1), torch.ones(800), atol=1e-5), name)
                    self.assertLess(float(motion.pose[:, :2].abs().max()) + reach, half_width, f"{name} {body.size}")
                    if not primitive.free:
                        velocity = (motion.pose[2:, :3] - motion.pose[:-2, :3]) / (2 * DT)
                        self.assertLess(float((velocity - motion.twist[1:-1, :3]).abs().max()), 0.02, name)
        with self.assertRaisesRegex(ValueError, "free body"):
            PrimitiveLoaded().sample(rng, BODIES[0], 10, DT)


class TestSandTray(unittest.TestCase):
    def test_a_free_body_at_rest_is_carried_by_the_sand(self) -> None:
        """Check that the sand wrench the tray measures on a resting free body is its weight, and the body stays put."""
        mass = 2.0
        tray = SandTray([SandBody("box", (0.12, 0.08, 0.05), mass=mass)], settle_frame_count=10, device="cpu")
        tray.reset(pose=torch.tensor([[0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 1.0]]), twist=torch.zeros(1, 6))
        wrenches = torch.stack([tray.step()[0] for _ in range(30)])[-10:]
        self.assertAlmostEqual(float(wrenches[:, 2].mean()), mass * 9.81, delta=0.02 * mass * 9.81)
        self.assertLess(float(wrenches[:, :2].abs().max()), 0.02 * mass * 9.81)
        self.assertLess(abs(float(tray.pose[0, 2]) - 0.01), 0.005)


class TestSandRecorder(unittest.TestCase):
    def test_prescribed_rows_hold_their_own_step_until_the_floor(self) -> None:
        """Check that a prescribed body is recorded as the sand meets it, until it comes close to the floor.

        The pose and twist of a row are those the sand met while the row's wrench was measured. The ramp presses the
        body deeper at every step, into a bed so shallow that it reaches the floor, and the steps after that are not
        recorded as valid.
        """
        steps = 16
        with tempfile.TemporaryDirectory() as folder:
            recorder = SandRecorder(
                [BODIES[0]],
                primitives=[_Ramp()],
                depth=0.064,
                episode_frames=steps,
                episode_count=1,
                settle_frame_count=10,
                dt=DT,
                device="cpu",
            )
            recorder.record(Path(folder) / "data")
            windows = TrajectoryWindows(TrajectoryDataset(Path(folder) / "data"), 1)
            frames = windows.batch(torch.arange(len(windows))).frames
        rows = frames["body_pose"].shape[0]
        self.assertGreater(rows, steps // 2)
        self.assertLess(rows, steps - 1)
        k = torch.arange(rows, dtype=torch.float32)
        self.assertTrue(torch.allclose(frames["body_pose"][:, 0, 2], 0.03 - 0.002 * k, atol=1e-5))
        self.assertTrue(torch.allclose(frames["body_pose"][:, 0, 0], 0.001 * k, atol=1e-5))
        self.assertTrue(torch.allclose(frames["body_twist"][:, 0, 2], torch.full((rows,), -0.002 / DT), atol=1e-3))
        self.assertTrue(torch.all(frames["body_pose"][..., 2] - 0.5 * BODIES[0].size[2] > recorder.tray.floor))

    def test_refuses_bodies_without_a_primitive(self) -> None:
        """Check that bodies need a primitive of their kind: free for free bodies, prescribed for prescribed ones."""
        for body, free in ((BODIES[0], True), (BODIES[1], False)):
            with self.assertRaisesRegex(ValueError, "prescribed" if body.mass is None else "free"):
                SandRecorder([body], primitives=[p for p in PRIMITIVES if p.free == free])

    def test_dataset_format(self) -> None:
        """Check that the recording has the sand signals, a row per tray and frame, and what rebuilds its bodies.

        Every wrench and pose is finite, and a prescribed body carries no applied load and no inverse inertia.
        """
        dataset, frames = _frames(1)
        generation = dataset.generation
        self.assertEqual(generation["task"], "sand_contact")
        self.assertEqual((generation["episode_count"], generation["episode_frames"]), (EPISODE_COUNT, EPISODE_FRAMES))
        self.assertEqual(dataset.frame_count, EPISODE_COUNT * EPISODE_FRAMES)
        self.assertEqual(dataset.world_count, len(BODIES))
        names = {"body_pose", "body_twist", "surface_height", "external_wrench", "inverse_inertia", "body_id", "wrench"}
        self.assertEqual(set(dataset.signals), names)
        self.assertEqual(dataset_bodies(dataset), list(BODIES))
        surface = dataset_surface(dataset, frames["surface_height"][:, 1])
        self.assertEqual(tuple(surface.height.shape[1:]), tuple(dataset.signals["surface_height"].shape))
        self.assertTrue(torch.isfinite(surface.height).all())
        self.assertLess(float(surface.height.abs().max()), 0.2)
        self.assertLess(surface.floor, -0.2)
        self.assertTrue(torch.isfinite(frames["wrench"]).all() and torch.isfinite(frames["body_pose"]).all())
        prescribed = frames["inverse_inertia"][:, 1, 0] == 0
        self.assertTrue(bool(prescribed.any()))
        self.assertTrue(torch.all(frames["external_wrench"][prescribed] == 0))

    def test_free_bodies_obey_the_recorded_wrench(self) -> None:
        """Check that a free body changes its linear velocity by gravity, the applied load and the sand wrench."""
        _, frames = _frames(2)
        twist, wrench, load = frames["body_twist"], frames["wrench"], frames["external_wrench"]
        inverse_mass = frames["inverse_inertia"][:, 1, 0]
        free = inverse_mass > 0
        self.assertTrue(bool(free.any()) and bool((~free).any()))
        change = (twist[free, 2, :3] - twist[free, 1, :3]) / DT
        expected = (
            torch.tensor([0.0, 0.0, -9.81]) + (wrench[free, 1, :3] + load[free, 1, :3]) * inverse_mass[free, None]
        )
        self.assertLess(float((change - expected).abs().max()), 1e-3)

    def test_nesc_runs_on_recorded_rows(self) -> None:
        """Check that NeSC reads recorded rows as they are and gives a finite wrench of the shape of the label."""
        dataset = TrajectoryDataset(_recorded())

        def derive(frames: dict[str, torch.Tensor], episode_start: torch.Tensor) -> dict[str, torch.Tensor]:
            memory = scan_memory(frames["body_twist"], episode_start, dt=DT)
            return {"memory_direction": memory.direction, "memory_moving": memory.moving}

        windows = TrajectoryWindows(dataset, 0, derive=derive)
        frames = {name: value[:, 0] for name, value in windows.batch(torch.arange(len(windows))).frames.items()}
        nesc = NeSC(hidden_dim=16, layer_count=2, frame_dt=DT)
        with torch.no_grad():
            wrench = nesc.wrench(
                dataset_elements(dataset),
                frames["body_id"].long(),
                frames["body_pose"],
                frames["body_twist"],
                ContactMemory(frames["memory_direction"], frames["memory_moving"]),
                dataset_surface(dataset, frames["surface_height"]),
                inverse_inertia=frames["inverse_inertia"],
                external_wrench=frames["external_wrench"],
            )
        self.assertEqual(wrench.shape, frames["wrench"].shape)
        self.assertTrue(torch.isfinite(wrench).all())


if __name__ == "__main__":
    unittest.main()
