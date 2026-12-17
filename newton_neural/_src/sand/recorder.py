# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Recording sand contact data with Newton's MPM solver (:class:`SandRecorder`).

Joins the trays, the primitives and the library's trajectory writer: it runs the episodes and stores the pose, twist,
sand height, applied load and sand wrench of every step as an ordinary :class:`~newton_neural.data.TrajectoryDataset`,
which the rest of the library reads without change.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..core.rotation import to_matrix
from ..core.signal import Frames, SignalRole, SignalSpec
from ..data.dataset import TrajectoryDataset, TrajectoryWriter
from .elements import ELEMENT_SPACING, BodyElements
from .primitives import PRIMITIVES, PrimitiveBase, SandMotion
from .surface import SandSurface
from .tray import SandBody, SandTray

FLOOR_MARGIN = 0.06
"""A body whose lowest point comes within this distance [m] of the tray floor is no longer recorded as valid."""


def sand_signals(shape: tuple[int, int]) -> dict[str, SignalSpec]:
    """Signal schema of a sand contact dataset for surfaces of ``shape`` cells."""
    state, control, label = SignalRole.STATE, SignalRole.CONTROL, SignalRole.LABEL
    specs = [
        SignalSpec("body_pose", (7,), state, unit="m, quaternion (x y z w)"),
        SignalSpec("body_twist", (6,), state, unit="m/s, rad/s"),
        SignalSpec("surface_height", shape, state, unit="m"),
        SignalSpec("external_wrench", (6,), control, unit="N, N m"),
        SignalSpec("inverse_inertia", (4,), control, unit="1/kg, 1/(kg m^2)"),
        SignalSpec("body_id", (), control, dtype="int32"),
        SignalSpec("wrench", (6,), label, unit="N, N m"),
    ]
    return {spec.name: spec for spec in specs}


def dataset_bodies(dataset: TrajectoryDataset) -> list[SandBody]:
    """The distinct bodies of a recorded dataset, indexed by its ``body_id`` signal."""
    return [SandBody(b["shape"], tuple(b["size"]), b["mass"]) for b in dataset.generation["bodies"]]


def dataset_elements(dataset: TrajectoryDataset) -> BodyElements:
    """The surface elements of the bodies of a recorded dataset, indexed by its ``body_id`` signal."""
    return BodyElements.stack(
        [body.elements(dataset.generation["element_spacing"]) for body in dataset_bodies(dataset)]
    )


def dataset_surface(dataset: TrajectoryDataset, height: torch.Tensor) -> SandSurface:
    """The :class:`SandSurface` of recorded ``surface_height`` frames ``[batch, nx, ny]``."""
    tray = dataset.generation["tray"]
    return SandSurface(height, tuple(tray["lower"]), tray["cell"], tray["floor"])


class SandRecorder:
    """Records a dataset of contact between rigid bodies and sand.

    Every tray holds one body and runs a series of episodes. In each episode the body moves as a random primitive says
    (see :class:`~newton_neural.sand.PrimitiveBase`) while the MPM solver simulates the sand, and the recorder stores,
    at every step: the body's pose and twist, the top height of the sand, the applied load, the body's inverse inertia
    (zero for a prescribed body) and the wrench of the sand on the body, which is the label. All trays run the same
    number of steps of the same schedule; between episodes the sand is refilled and settles unrecorded.

    The pose, twist and surface of a row are those at the start of the step the wrench was measured over.

    Args:
        bodies: One body per tray. Mix prescribed and free bodies freely: each draws only primitives that suit it.
        primitives: Kinds of motion to draw from. Default: ``PRIMITIVES``.
        size: Length and width of a tray [m].
        depth: Depth of the sand bed [m].
        episode_frames: Recorded steps per episode.
        episode_count: Episodes per tray.
        settle_frame_count: Unrecorded steps that let the sand settle before every episode.
        dt: Step length [s].
        device: Warp device. Default: the current device.
        seed: Seed of the recording.
    """

    def __init__(
        self,
        bodies: Sequence[SandBody],
        *,
        primitives: Sequence[PrimitiveBase] = PRIMITIVES,
        size: tuple[float, float] = (1.0, 0.6),
        depth: float = 0.3,
        episode_frames: int = 800,
        episode_count: int = 2,
        settle_frame_count: int = 100,
        dt: float = 0.005,
        device: str | None = None,
        seed: int = 0,
    ) -> None:
        self.bodies = list(bodies)
        self.primitives = list(primitives)
        self.episode_frames = episode_frames
        self.episode_count = episode_count
        self.settle_frame_count = settle_frame_count
        self.seed = seed
        for free in (False, True):
            if any((b.mass is not None) == free for b in self.bodies) and not any(
                p.free == free for p in self.primitives
            ):
                raise ValueError(
                    f"The bodies include {'free' if free else 'prescribed'} ones but no primitive is for them."
                )
        self.tray = SandTray(
            self.bodies, size=size, depth=depth, dt=dt, settle_frame_count=settle_frame_count, device=device, seed=seed
        )
        self.distinct = list(dict.fromkeys(self.bodies))

    def record(self, path: str | Path) -> TrajectoryDataset:
        """Run the episodes and write the dataset to the new folder ``path``."""
        tray = self.tray
        rng = np.random.default_rng(self.seed)
        generation: dict[str, Any] = {
            "task": "sand_contact",
            "bodies": [{"shape": b.shape, "size": list(b.size), "mass": b.mass} for b in self.distinct],
            "element_spacing": ELEMENT_SPACING,
            "tray": {"size": list(tray.size), "floor": tray.floor, "cell": tray.cell, "lower": list(tray.lower)},
            "episode_count": self.episode_count,
            "episode_frames": self.episode_frames,
            "settle_frame_count": self.settle_frame_count,
            "primitives": [type(p).__name__ for p in self.primitives],
            "seed": self.seed,
        }
        body_id = torch.tensor([self.distinct.index(b) for b in self.bodies], dtype=torch.int32)
        with TrajectoryWriter(path, sand_signals(tray.shape), tray.dt, generation=generation) as writer:
            for episode in range(self.episode_count):
                frames, valid = self._episode(rng, episode, body_id)
                start = torch.zeros(tray.count, self.episode_frames, dtype=torch.bool)
                start[:, 0] = True
                writer.write(frames, start, valid, continues=episode > 0)
        return TrajectoryDataset(path)

    def _draw(self, rng: np.random.Generator, body: SandBody) -> SandMotion:
        suitable = [p for p in self.primitives if p.free == (body.mass is not None)]
        return suitable[int(rng.integers(len(suitable)))].sample(rng, body, self.episode_frames, self.tray.dt)

    def _episode(self, rng: np.random.Generator, episode: int, body_id: torch.Tensor) -> tuple[Frames, torch.Tensor]:
        tray, steps = self.tray, self.episode_frames
        device = tray.pose.device
        motions = [self._draw(rng, body) for body in self.bodies]
        pose = torch.stack([m.pose for m in motions], dim=1).to(device)
        twist = torch.stack([m.twist for m in motions], dim=1).to(device)
        load = torch.stack([m.load for m in motions], dim=1).to(device)
        free = tray.free
        tray.reset(self.seed + 1000 * episode, pose=pose[0], twist=twist[0])
        record: dict[str, list[torch.Tensor]] = {
            name: [] for name in ("body_pose", "body_twist", "surface_height", "wrench")
        }
        for k in range(steps):
            tray.command(pose[k], twist[k])  # a prescribed body is stored as the sand meets it in this step
            record["body_pose"].append(tray.pose)
            record["body_twist"].append(tray.twist)
            record["surface_height"].append(tray.surface().height)
            record["wrench"].append(tray.step(load=load[k]))
        frames: Frames = {name: torch.stack(values, dim=1).cpu() for name, values in record.items()}
        frames["external_wrench"] = (load * free[None, :, None]).transpose(0, 1).cpu()
        frames["inverse_inertia"] = tray.inverse_inertia.cpu()[:, None, :].expand(-1, steps, -1).contiguous()
        frames["body_id"] = body_id[:, None].expand(-1, steps).contiguous()
        return frames, _valid(frames["body_pose"], body_id, self.distinct, tray.floor)


def _valid(pose: torch.Tensor, body_id: torch.Tensor, bodies: Sequence[SandBody], floor: float) -> torch.Tensor:
    """Steps ``[trays, steps]`` at which a body still tells about sand.

    Once the lowest point of a body has come within ``FLOOR_MARGIN`` of the tray floor, the floor and not the sand
    holds it: that step and every later one are invalid.
    """
    sunk = torch.zeros(pose.shape[:2], dtype=torch.bool)
    for index, body in enumerate(bodies):
        rows = body_id == index
        reach = body.elements(ELEMENT_SPACING).lowest(to_matrix(pose[rows][..., 3:]))
        sunk[rows] = pose[rows][..., 2] + reach < floor + FLOOR_MARGIN
    return ~(sunk.cumsum(dim=1) > 0)
