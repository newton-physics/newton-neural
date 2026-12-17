# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Sand Contact: record -> train -> evaluate a learned sand contact force on held-out sand trays.

Records rigid bodies pressed, dragged, twisted, stepped and dropped on sand with Newton's implicit MPM solver, trains
NeSC to predict the force the sand exerts on each body from the body's surface, the top height of the sand and a memory
of the body's motion, and scores it on held-out trays against a one-parameter depth-ramp baseline. Replays one
held-out episode with the recorded and the predicted force. Reuses a cached dataset and checkpoint on subsequent runs.

Success criteria:
- On held-out trays the pooled force error of NeSC is below the tolerance (a percentage of the recorded force).
- The error is lower than that of the depth-ramp baseline, which has the same inputs.

Runs:
- `python -m newton_neural.examples sand_contact` (360 trays, 5,000 training steps, see the sand guide)
- `python -m newton_neural.examples sand_contact --world-count 144` (fewer trays for a GPU with less memory)
- `python -m newton_neural.examples sand_contact --viewer null --test --world-count 12 --episode-count 1
  --episode-frames 200 --train-steps 500 --tolerance 100` (a small run that verifies the pipeline)
"""

import argparse
import functools
import itertools
import time
from pathlib import Path

import newton
import newton.examples
import newton.viewer
import numpy as np
import torch
import warp as wp

import newton_neural.examples
from newton_neural.data import TrajectoryDataset, TrajectoryWindows
from newton_neural.sand import (
    BodyElements,
    ContactMemory,
    LossWrench,
    NeSC,
    SandBody,
    SandRecorder,
    contact_geometry,
    dataset_bodies,
    dataset_elements,
    dataset_surface,
    scan_memory,
    wrench_error,
)
from newton_neural.training import create_optimizer

TRAY_SIZE = (1.0, 0.6)  # Length and width of a tray [m]
BED_DEPTH = 0.3  # Depth of the sand [m]
EPISODE_COUNT = 2  # Episodes per tray
EPISODE_FRAMES = 800  # Recorded frames per episode (4 s at 200 Hz)
BODIES = (  # One body per tray, repeated: prescribed ones are driven, free ones (with a mass [kg]) fall and settle
    SandBody("box", (0.17, 0.06, 0.01)),
    SandBody("box", (0.16, 0.10, 0.05), mass=2.0),
    SandBody("box", (0.208, 0.076, 0.059)),
    SandBody("box", (0.16, 0.10, 0.05), mass=5.0),
    SandBody("cylinder", (0.05, 0.04)),
    SandBody("cylinder", (0.05, 0.04), mass=3.0),
)

BATCH_SIZE = 2048  # Windows per optimizer step
LEARNING_RATE = 2e-3  # Peak learning rate (cosine-annealed to 0)
HELD_OUT = 0.15  # Fraction of the trays held out for scoring

TOLERANCE = 50.0  # Largest pooled force error on held-out trays [percent of the recorded force]
REPLAY_FRAMES = 400  # Frames of the replayed episode


def record(args: argparse.Namespace, path: Path) -> TrajectoryDataset:
    """Record sand trays: every body in :data:`BODIES` is repeated across the trays."""
    bodies = [BODIES[t % len(BODIES)] for t in range(args.world_count)]
    recorder = SandRecorder(
        bodies,
        size=TRAY_SIZE,
        depth=BED_DEPTH,
        episode_frames=args.episode_frames,
        episode_count=args.episode_count,
        device=args.device,
    )
    start = time.perf_counter()
    dataset = recorder.record(path)
    print(
        f"Recorded {dataset.frame_count} frames of {dataset.world_count} trays in {time.perf_counter() - start:.1f} s."
    )
    return dataset


def derive_memory(
    frames: dict[str, torch.Tensor], episode_start: torch.Tensor, *, dt: float
) -> dict[str, torch.Tensor]:
    """The memory of every frame of every recorded episode, for :class:`TrajectoryWindows`: it depends on the whole
    motion before the frame, which a window does not hold, so it is computed once over the episodes."""
    memory = scan_memory(frames["body_twist"], episode_start, dt=dt)
    return {"memory_direction": memory.direction, "memory_moving": memory.moving}


def predict(
    nesc: NeSC, dataset: TrajectoryDataset, elements: BodyElements, frames: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Wrench of the model for windows of one frame, the step: the recorded poses, twists and surfaces, and the memory
    of the body's motion that was computed over its whole episode."""
    return nesc.wrench(
        elements,
        frames["body_id"][:, 0].long(),
        frames["body_pose"][:, 0],
        frames["body_twist"][:, 0],
        ContactMemory(frames["memory_direction"][:, 0], frames["memory_moving"][:, 0]),
        dataset_surface(dataset, frames["surface_height"][:, 0]),
        inverse_inertia=frames["inverse_inertia"][:, 0],
        external_wrench=frames["external_wrench"][:, 0],
    )


def ramp(dataset: TrajectoryDataset, elements: BodyElements, frames: dict[str, torch.Tensor]) -> torch.Tensor:
    """Wrench per unit of stiffness of the depth-ramp baseline: the pressure on every element grows linearly with its
    depth below the free sand surface, along the inward normal, whatever the body does."""
    body = frames["body_id"][:, 0].long()
    surface = dataset_surface(dataset, frames["surface_height"][:, 0])
    contact = contact_geometry(elements, body, frames["body_pose"][:, 0], surface)
    force = -(contact.depth.clamp(min=0) * elements.areas[body])[..., None] * contact.normal
    torque = torch.linalg.cross(contact.offset, force)
    return torch.cat([force.sum(dim=1), torque.sum(dim=1)], dim=1)


def train(
    nesc: NeSC, windows: TrajectoryWindows, dataset: TrajectoryDataset, elements: BodyElements, step_count: int
) -> None:
    """Train ``nesc`` on windows of one frame with a cosine-annealed PyTorch loop."""
    loss = LossWrench()
    optimizer = create_optimizer(nesc, "adamw", lr=LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, step_count)
    batch_size = min(BATCH_SIZE, len(windows))
    start = time.perf_counter()
    for step, batch in enumerate(itertools.islice(windows.loader(batch_size, epochs=None), step_count), start=1):
        optimizer.zero_grad()
        error = loss(predict(nesc, dataset, elements, batch.frames), batch.frames["wrench"][:, 0])
        error.backward()
        optimizer.step()
        schedule.step()
        if step % 200 == 0 or step == step_count:
            print(f"Step {step} of {step_count}, loss {error.item():.4f}, {time.perf_counter() - start:.0f} s.")


@torch.no_grad()
def fit_ramp(windows: TrajectoryWindows, dataset: TrajectoryDataset, elements: BodyElements) -> float:
    """Stiffness of the depth-ramp baseline by least squares on a sample of the training rows."""
    count = min(len(windows), 4096)
    pick = torch.randperm(len(windows), generator=torch.Generator().manual_seed(0))[:count]  # same rows on every run
    frames = windows.batch(pick.to(windows.device)).frames
    shape, reference = ramp(dataset, elements, frames)[:, :3], frames["wrench"][:, 0, :3]
    return float((shape * reference).sum() / (shape * shape).sum().clamp(min=1e-12))


@torch.no_grad()
def evaluate(
    nesc: NeSC, held_out: TrajectoryWindows, dataset: TrajectoryDataset, elements: BodyElements, stiffness: float
) -> tuple[float, float]:
    """Print the force error on held-out trays and return the pooled error [percent] of the model and the baseline."""
    predicted = held_out.measure(lambda batch: predict(nesc, dataset, elements, batch.frames), BATCH_SIZE)
    baseline = held_out.measure(lambda batch: stiffness * ramp(dataset, elements, batch.frames), BATCH_SIZE)
    reference = held_out.measure(lambda batch: batch.frames["wrench"][:, 0], BATCH_SIZE)
    free = held_out.measure(lambda batch: batch.frames["inverse_inertia"][:, 0, 0] > 0, BATCH_SIZE)
    print("Force error on held-out trays, in percent of the recorded force:")
    for name, rows in (("all bodies", None), ("prescribed bodies", ~free), ("free bodies", free)):
        ours, theirs = (wrench_error(wrench, reference, select=rows) for wrench in (predicted, baseline))
        if ours.rows:
            print(f"  {name:18s} NeSC {ours.force_error:5.1f} %   depth-ramp baseline {theirs.force_error:5.1f} %")
    return wrench_error(predicted, reference).force_error, wrench_error(baseline, reference).force_error


def replay_frames(dataset: TrajectoryDataset, world: int, device: torch.device) -> dict[str, torch.Tensor]:
    """The first frames of the first episode of a tray as windows of one frame, with the memory of the body's motion."""
    count = min(REPLAY_FRAMES, dataset.generation["episode_frames"])
    episode = {
        name: torch.from_numpy(np.array(array[world : world + 1, :count])).to(device)
        for name, array in dataset.arrays(0).items()
    }
    episode |= derive_memory(episode, episode["episode_start"], dt=dataset.frame_dt)
    return {name: value[0, :, None] for name, value in episode.items()}


def kinematic_model(body: SandBody) -> newton.Model:
    """A Newton model of one kinematic body of the shape of ``body``, to move along the recorded poses."""
    builder = newton.ModelBuilder()
    mover = builder.add_body(is_kinematic=True, label="body")
    if body.shape == "box":
        builder.add_shape_box(mover, hx=body.size[0] / 2, hy=body.size[1] / 2, hz=body.size[2] / 2)
    else:
        builder.add_shape_cylinder(mover, radius=body.size[0], half_height=body.size[1] / 2)
    return builder.finalize()


class Example:
    def __init__(self, viewer: newton.viewer.ViewerBase, args: argparse.Namespace) -> None:
        self.viewer = viewer
        self.sim_time = 0.0
        self.frame = 0
        self.tolerance = args.tolerance
        device = wp.device_to_torch(wp.get_device(args.device))

        # Record, train and evaluate unless a cached checkpoint already exists. A recording of another size is
        # cached apart.
        folder = newton_neural.examples.cache_folder(
            args,
            f"sand_contact_{args.world_count}_trays_{args.episode_count}_episodes_{args.episode_frames}_frames",
        )
        checkpoint = folder / f"nesc_{args.train_steps}_steps.pt"
        dataset = newton_neural.examples.cached_dataset(folder / "dataset")
        if dataset is None:
            dataset = record(args, folder / "dataset")
        elements = dataset_elements(dataset).to(device)
        derive = functools.partial(derive_memory, dt=dataset.frame_dt)
        windows, held_out = TrajectoryWindows(dataset, 0, device=device, derive=derive).split(HELD_OUT)
        if checkpoint.exists():
            self.nesc = NeSC.load(checkpoint, device=device)
        else:
            torch.manual_seed(0)
            self.nesc = NeSC(frame_dt=dataset.frame_dt).to(device)
            train(self.nesc, windows, dataset, elements, args.train_steps)
            self.nesc.save(checkpoint)
        stiffness = fit_ramp(windows, dataset, elements)
        self.error, self.baseline_error = evaluate(self.nesc, held_out, dataset, elements, stiffness)

        # Replay the first held-out tray: its recorded frames and the force the model predicts for them.
        frames = replay_frames(dataset, int(held_out.world_ids[0]), device)
        with torch.no_grad():
            predicted = predict(self.nesc, dataset, elements, frames)
        self.pose, self.height = frames["body_pose"][:, 0], frames["surface_height"][:, 0]
        self.force = {"recorded": frames["wrench"][:, 0, :3].cpu().numpy(), "NeSC": predicted[:, :3].cpu().numpy()}
        self.lower = tuple(dataset.generation["tray"]["lower"])
        self.cell = dataset.generation["tray"]["cell"]

        self.model = kinematic_model(dataset_bodies(dataset)[int(frames["body_id"][0, 0])])
        self.state = self.model.state()
        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(0.9, -0.9, 0.7), pitch=-25.0, yaw=135.0)

    def step(self) -> None:
        self.frame = (self.frame + 1) % len(self.pose)
        self.sim_time += 0.005

    def render(self) -> None:
        pose = self.pose[self.frame].cpu().numpy()
        self.state.body_q.assign(pose[None])
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state)
        nx, ny = self.height.shape[1:]
        x = self.lower[0] + (np.arange(nx) + 0.5) * self.cell
        y = self.lower[1] + (np.arange(ny) + 0.5) * self.cell
        points = np.stack([*np.meshgrid(x, y, indexing="ij"), self.height[self.frame].cpu().numpy()], axis=-1).reshape(
            -1, 3
        )
        self.viewer.log_points("/sand", wp.array(points, dtype=wp.vec3), 0.012, (0.8, 0.7, 0.4))
        for (name, force), color in zip(self.force.items(), ((0.1, 0.7, 0.2), (0.9, 0.2, 0.1)), strict=False):
            start = pose[None, :3].astype(np.float32)
            end = start + force[self.frame][None].astype(np.float32) / 500.0
            self.viewer.log_lines(f"/force/{name}", wp.array(start, dtype=wp.vec3), wp.array(end, dtype=wp.vec3), color)
        self.viewer.end_frame()

    def test_final(self) -> None:
        print(f"On held-out trays the force error is {self.error:.1f} % of the recorded force.")
        if not self.error < self.tolerance:
            raise ValueError(f"the force error is {self.error:.1f} %, more than the tolerance of {self.tolerance} %")
        if not self.error < self.baseline_error:
            raise ValueError(
                f"the force error is {self.error:.1f} %, not below the baseline's {self.baseline_error:.1f} %"
            )


if __name__ == "__main__":
    parser = newton_neural.examples.create_parser(world_count=360, train_steps=5000)
    parser.add_argument("--episode-count", type=int, default=EPISODE_COUNT, help="Episodes recorded per tray.")
    parser.add_argument("--episode-frames", type=int, default=EPISODE_FRAMES, help="Recorded frames per episode.")
    parser.add_argument(
        "--tolerance", type=float, default=TOLERANCE, help="Largest held-out force error [percent] of --test."
    )
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
