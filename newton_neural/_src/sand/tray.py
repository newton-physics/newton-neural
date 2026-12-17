# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Trays of sand simulated with Newton's implicit MPM solver (:class:`SandTray`).

The learned sand model imitates particle simulation, so its training data come from one. This module sets up many
small trays of sand in a single MPM solver, moves a body in each, and returns the wrench the sand exerts and the
height field of its top. It is the only module of the package that runs the MPM solver, and the only one that needs a
GPU to be fast.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import newton
import numpy as np
import torch
import warp as wp
from torch import Tensor

from ..core.rotation import to_matrix
from ..core.stream import torch_on_warp_stream
from .bed import bed_top
from .elements import ELEMENT_SPACING, BodyElements
from .nesc import DENSITY
from .surface import SandSurface

GRAVITY = 9.81
"""Gravitational acceleration [m/s^2] along ``-z``."""

WALL_TOP = 0.2
"""Height [m] of the tray walls and of the highest sand above the flat bed."""

WALL_THICKNESS = 0.04
"""Thickness of the tray floor and walls [m]."""

SEPARATION = 0.3
"""Free space [m] between neighboring trays on the shared grid."""


@dataclass(frozen=True)
class SandBody:
    """A rigid body that moves in a tray: a box or a vertical cylinder, prescribed or free."""

    shape: str
    """``"box"`` or ``"cylinder"``."""

    size: tuple[float, ...]
    """Edge lengths ``(x, y, z)`` [m] of a box, or ``(radius, height)`` [m] of a cylinder with a vertical axis."""

    mass: float | None = None
    """Mass [kg] of a free body, which falls and is held by the sand. ``None`` for a prescribed body, whose motion is
    given at every step and which the sand cannot move."""

    def __post_init__(self) -> None:
        sizes = {"box": 3, "cylinder": 2}
        if self.shape not in sizes:
            raise ValueError(f"A sand body is a 'box' or a 'cylinder', got {self.shape!r}.")
        if len(self.size) != sizes[self.shape]:
            raise ValueError(f"A {self.shape} needs {sizes[self.shape]} sizes, got {self.size}.")
        object.__setattr__(self, "size", tuple(float(s) for s in self.size))  # hashable, whatever sequence was given
        if min(self.size) <= 0.0:
            raise ValueError(f"The sizes of a sand body must be positive, got {self.size}.")
        if self.mass is not None and self.mass <= 0.0:
            raise ValueError(f"The mass of a free sand body must be positive, got {self.mass}.")

    def elements(self, spacing: float = ELEMENT_SPACING) -> BodyElements:
        """The surface of the body sampled into elements of about ``spacing`` [m]."""
        if self.shape == "box":
            return BodyElements.box(self.size, spacing=spacing)
        return BodyElements.cylinder(self.size[0], self.size[1], spacing=spacing)

    def inverse_inertia(self) -> Tensor:
        """``[4]``: inverse mass and inverse principal moments in the body frame; zeros for a prescribed body."""
        if self.mass is None:
            return torch.zeros(4)
        moments = self.moments()
        return torch.tensor([1.0 / self.mass, *(1.0 / m for m in moments)])

    def moments(self) -> tuple[float, float, float]:
        """Principal moments of inertia [kg m^2] of a free body."""
        if self.mass is None:
            raise ValueError("A prescribed body has no mass and no moments of inertia.")
        if self.shape == "box":
            sx, sy, sz = self.size
            return tuple(self.mass / 12 * v for v in (sy * sy + sz * sz, sx * sx + sz * sz, sx * sx + sy * sy))
        radius, height = self.size
        side = self.mass * (3 * radius * radius + height * height) / 12
        return side, side, 0.5 * self.mass * radius * radius


class SandTray:
    """Many trays of sand, each with one rigid body, stepped together by one Newton implicit MPM solver.

    The trays sit side by side on one sparse grid, so a single solver step advances all of them. Every tray holds a
    bed of sand particles on a jittered lattice, a floor, four walls and one body. Poses are given in the frame of
    the tray: ``x`` and ``y`` from the tray center, ``z`` from the top of a flat bed.

    A prescribed body is placed by the caller at every step; the sand's force on it is measured. A free body is moved
    by this class from the sand's force, gravity and a load the caller applies. In both cases the force is the
    momentum the MPM solver exchanged with the body during the step, divided by the step length, as a wrench about
    the body's center of mass. A free body is advanced with the wrench of the same step, so the sand and the body see
    each other with a lag of one step.

    Args:
        bodies: One body per tray.
        size: Length and width of a tray [m].
        depth: Depth of the sand bed [m].
        spacing: Distance between sand particles [m]. Particles have radius ``spacing / 2``.
        cell: Edge of a grid cell [m], also the cell of the surface field.
        dt: Step length [s].
        friction: Friction coefficient ``tan(phi)`` of the sand. The default is a friction angle of 31 degrees, the
            critical-state angle of dry quartz sand.
        contact_friction: Coulomb friction coefficient between the sand and the bodies, the walls and the floor. The
            default is a rough interface, an angle of about 27 degrees.
        cells_per_tray: Upper bound on the active grid cells a tray needs. The solver cost scales with the bound, so
            keep it near what the tray fills.
        settle_frame_count: Steps the sand settles after every reset, with the bodies held clear of it.
        device: Warp device. Default: the current device.
        seed: Seed of the particle jitter.
    """

    def __init__(
        self,
        bodies: Sequence[SandBody],
        *,
        size: tuple[float, float] = (1.0, 0.6),
        depth: float = 0.3,
        spacing: float = 0.032,
        cell: float = 0.04,
        dt: float = 0.005,
        friction: float = 0.6,
        contact_friction: float = 0.5,
        cells_per_tray: int | None = None,
        settle_frame_count: int = 100,
        device: str | None = None,
        seed: int = 0,
    ) -> None:
        from newton.solvers import SolverImplicitMPM  # noqa: PLC0415  (slow to import, few users need it)

        self.bodies = tuple(bodies)
        self.settle_frame_count = settle_frame_count
        self.spacing = spacing
        self.cell = cell
        self.dt = dt
        self.seed = seed
        count = len(self.bodies)
        nx, ny = max(round(size[0] / cell), 1), max(round(size[1] / cell), 1)
        self.shape = (nx, ny)
        self.size = (nx * cell, ny * cell)
        self.lower = (-nx * cell / 2, -ny * cell / 2)
        size = self.size
        layers = max(round(depth / spacing), 1) + 1
        self._floor = -(layers - 1) * spacing  # the floor is the level of the lowest particle centers
        self.depth = -self._floor
        self._level = 0.0  # world height of a flat bed: measured after the sand has settled (see `reset`)

        columns = [self._axis(size[0]), self._axis(size[1])]
        self._lattice = np.stack(np.meshgrid(*columns, -np.arange(layers) * spacing, indexing="ij"), axis=-1).reshape(
            -1, 3
        )
        self._volume = (size[0] / len(columns[0])) * (size[1] / len(columns[1])) * spacing
        self._per_tray = len(self._lattice)
        self._half = (float(columns[0][-1]), float(columns[1][-1]))  # walls stand at the outermost particle centers

        columns_x = math.ceil(math.sqrt(count))
        pitch = (
            2 * self._half[0] + 2 * WALL_THICKNESS + SEPARATION,
            2 * self._half[1] + 2 * WALL_THICKNESS + SEPARATION,
        )
        origin = np.array(
            [[(t % columns_x) * pitch[0], (t // columns_x) * pitch[1]] for t in range(count)], dtype=np.float32
        )

        builder = newton.ModelBuilder()
        shape_config = builder.default_shape_cfg
        shape_config.mu = contact_friction
        SolverImplicitMPM.register_custom_attributes(builder)
        half = (WALL_TOP - self._floor) / 2
        center = (WALL_TOP + self._floor) / 2
        thick = WALL_THICKNESS
        for t in range(count):
            ox, oy = float(origin[t, 0]), float(origin[t, 1])
            hx, hy = self._half
            parts = {
                "floor": ((0, 0, self._floor - thick / 2), (hx + thick, hy + thick, thick / 2)),
                "x0": ((-(hx + thick / 2), 0, center), (thick / 2, hy + thick, half)),
                "x1": ((hx + thick / 2, 0, center), (thick / 2, hy + thick, half)),
                "y0": ((0, -(hy + thick / 2), center), (hx, thick / 2, half)),
                "y1": ((0, hy + thick / 2, center), (hx, thick / 2, half)),
            }
            for name, (position, extent) in parts.items():
                builder.add_shape_box(
                    -1,
                    xform=wp.transform(wp.vec3(position[0] + ox, position[1] + oy, position[2]), wp.quat_identity()),
                    hx=extent[0], hy=extent[1], hz=extent[2], cfg=shape_config, label=f"{name}{t}",
                )  # fmt: skip
            spec = self.bodies[t]
            mass = spec.mass if spec.mass is not None else 10.0
            moments = spec.moments() if spec.mass is not None else (0.03, 0.03, 0.03)
            body = builder.add_body(
                xform=wp.transform(wp.vec3(ox, oy, 0.3), wp.quat_identity()),
                mass=mass,
                inertia=wp.mat33(moments[0], 0, 0, 0, moments[1], 0, 0, 0, moments[2]),
                is_kinematic=spec.mass is None,
                label=f"body{t}",
            )
            body_config = shape_config.copy()
            body_config.density = 0.0
            if spec.shape == "box":
                builder.add_shape_box(
                    body, hx=spec.size[0] / 2, hy=spec.size[1] / 2, hz=spec.size[2] / 2, cfg=body_config
                )
            else:
                builder.add_shape_cylinder(body, radius=spec.size[0], half_height=spec.size[1] / 2, cfg=body_config)
        particle_mass = DENSITY * self._volume
        for t in range(count):
            at = self._lattice + np.array([origin[t, 0], origin[t, 1], 0.0])
            builder.add_particles(
                pos=[wp.vec3(*map(float, p)) for p in at],
                vel=[wp.vec3(0.0, 0.0, 0.0)] * self._per_tray,
                mass=[particle_mass] * self._per_tray,
                radius=[spacing / 2] * self._per_tray,
                custom_attributes={"mpm:friction": [friction] * self._per_tray},
            )
        self.model = builder.finalize(device=device)
        self.device = self.model.device

        config = SolverImplicitMPM.Config()
        config.voxel_size, config.grid_type, config.max_iterations, config.tolerance = cell, "sparse", 25, 1e-4
        config.transfer_scheme, config.integration_scheme, config.collider_velocity_mode = "apic", "pic", "forward"
        config.collider_basis, config.strain_basis, config.velocity_basis = "pic27", "P0", "Q1"
        config.critical_fraction, config.air_drag = 0.0, 1.0
        per_tray = cells_per_tray or (int(1.6 * size[0] * size[1] * (depth + 0.15) / cell**3) + 500)
        config.max_active_cell_count = per_tray * count
        self.solver = SolverImplicitMPM(self.model, config)
        self.state = self.model.state()

        torch_device = wp.device_to_torch(self.device)
        self._pose = wp.to_torch(self.state.body_q)
        self._twist = wp.to_torch(self.state.body_qd)
        self._particles = wp.to_torch(self.state.particle_q)
        self._particle_velocity = wp.to_torch(self.state.particle_qd)
        self._origin = torch.zeros(count, 7, device=torch_device)
        self._origin[:, :2] = torch.from_numpy(origin).to(torch_device)
        self._origin[:, 2] = self._level
        self._tray = torch.arange(count * self._per_tray, device=torch_device) // self._per_tray
        self._local = torch.from_numpy(self._lattice).float().to(torch_device).repeat(count, 1)
        self._shift = torch.cat(
            [self._origin[self._tray, :2], torch.zeros(len(self._tray), 1, device=torch_device)], dim=1
        )
        self._inverse = torch.stack([b.inverse_inertia() for b in self.bodies]).to(torch_device)
        self._mass = torch.tensor([b.mass or 1.0 for b in self.bodies], device=torch_device)
        self._moments = torch.tensor(
            [b.moments() if b.mass else (1.0, 1.0, 1.0) for b in self.bodies], device=torch_device
        )
        self._free = self._inverse[:, 0] > 0
        self._any_free = bool(self._free.any())
        self.reset(seed)
        self._level = float(self._top().mean())  # the level of the flat bed, once settled: z = 0
        self._origin[:, 2] = self._level

    def _axis(self, length: float) -> np.ndarray:
        """Column positions about ``spacing`` apart, spread evenly over the length so that every grid cell has sand."""
        n = max(round(length / self.spacing), 1)
        return -length / 2 + (np.arange(n) + 0.5) * length / n

    @property
    def count(self) -> int:
        """Number of trays."""
        return len(self.bodies)

    @property
    def free(self) -> Tensor:
        """``[count]`` bool, true for the trays whose body is free."""
        return self._free

    @property
    def inverse_inertia(self) -> Tensor:
        """``[count, 4]`` inverse mass and inverse principal moments of every body, zeros for prescribed ones."""
        return self._inverse

    @property
    def floor(self) -> float:
        """Height of the floor under the sand [m], in the tray frame."""
        return self._floor - self._level

    @property
    def pose(self) -> Tensor:
        """Body poses ``[count, 7]`` in the tray frame: position and quaternion ``(x, y, z, w)``."""
        return self._pose - self._origin

    @property
    def twist(self) -> Tensor:
        """Body twists ``[count, 6]``: linear and angular velocity about the center of mass, world axes."""
        return self._twist.clone()

    def _top(self) -> Tensor:
        """Height ``[count, nx, ny]`` of the top of the bed-connected sand in every cell, in world axes."""
        position = torch.cat([self._particles[:, :2] - self._origin[self._tray, :2], self._particles[:, 2:]], dim=1)
        return bed_top(position, self._tray, self.count, self.lower, self.cell, self.shape, self._floor, self.spacing)

    def surface(self) -> SandSurface:
        """The top height of the sand in every tray, relative to a flat bed, on the grid of cells.

        The height of a cell is the top of the highest sand particle of the bed that reaches it. Sand that was thrown
        up and is not connected to the bed, a grain or a clump in flight, is not part of the surface. A flat bed reads
        zero, give or take the jitter of the particles. The outermost ring of cells, next to the walls, is not
        representative of the bed and takes the height of its inner neighbors.
        """
        height = self._top() - self._level
        height[:, 0], height[:, -1], height[:, :, 0], height[:, :, -1] = (
            height[:, 1],
            height[:, -2],
            height[:, :, 1],
            height[:, :, -2],
        )
        return SandSurface(height, self.lower, self.cell, self.floor)

    def reset(self, seed: int | None = None, *, pose: Tensor | None = None, twist: Tensor | None = None) -> None:
        """Refill every tray with fresh sand, let it settle, and place the bodies.

        Args:
            seed: Seed of the jitter of the particle positions.
            pose: Body poses ``[count, 7]`` in the tray frame. Default: 50 cm above the bed, upright.
            twist: Body twists ``[count, 6]``. Default: at rest.
        """
        rng = np.random.default_rng(self.seed if seed is None else seed)
        jitter = rng.uniform(-0.2 * self.spacing, 0.2 * self.spacing, (len(self._tray), 3)).astype(np.float32)
        with torch_on_warp_stream(self._pose.device):
            low = torch.tensor([-self._half[0], -self._half[1], self._floor], device=self._local.device)
            high = torch.tensor([self._half[0], self._half[1], WALL_TOP], device=self._local.device)
            jitter = torch.from_numpy(jitter).to(self._local.device)
            local = torch.maximum(torch.minimum(self._local + jitter, high), low)
            self._particles.copy_(local + self._shift)
            self._particle_velocity.zero_()
            parked = torch.zeros(self.count, 7, device=self._pose.device)
            parked[:, 2], parked[:, 6] = 0.5, 1.0
            zero = torch.zeros(self.count, 6, device=self._pose.device)
            self.place(parked, zero)
            self.solver.reset(self.state)
            for _ in range(self.settle_frame_count):  # the bodies stay clear of the sand while it settles
                self.place(parked, zero)
                self.step()
            self.place(parked if pose is None else pose, twist)

    def place(self, pose: Tensor, twist: Tensor | None = None) -> None:
        """Set the poses ``[count, 7]`` (tray frame) and twists ``[count, 6]`` of the bodies."""
        with torch_on_warp_stream(self._pose.device):
            self._pose.copy_(pose.to(self._pose.device) + self._origin)
            self._twist.copy_(torch.zeros_like(self._twist) if twist is None else twist.to(self._twist.device))

    def command(self, pose: Tensor, twist: Tensor) -> None:
        """Set the pose ``[count, 7]`` (tray frame) and twist ``[count, 6]`` of the prescribed bodies for the next step.

        Call it before :meth:`step`; reading the body's state in between gives the state as the sand will meet it, which
        is how the recorder stores a row. Free bodies are not touched.
        """
        keep = (~self._free)[:, None]
        with torch_on_warp_stream(self._pose.device):
            self._pose.copy_(torch.where(keep, pose.to(self._pose.device) + self._origin, self._pose))
            self._twist.copy_(torch.where(keep, twist.to(self._twist.device), self._twist))

    def step(self, load: Tensor | None = None) -> Tensor:
        """Advance every tray by one step and return the sand wrench on every body.

        The prescribed bodies keep the pose and twist they were given by :meth:`place` or :meth:`command`. A free body
        first takes its step under gravity and the load, so the sand meets the body with the twist it would have
        without the sand (the *trial* twist). The wrench the sand returns is then the impulse that changes that
        twist, and the body leaves the step with it.

        Args:
            load: Load ``[count, 6]`` on free bodies during this step, world axes, about the center of mass. Gravity
                is added.

        Returns:
            Wrench ``[count, 6]`` of the sand on each body during the step, world axes, about the center of mass.
        """
        free = self._free[:, None]
        result = torch.empty(self.count, 6, device=self._pose.device)  # allocated for the caller's stream
        with torch_on_warp_stream(self._pose.device):
            if self._any_free:
                inertia = self._inertia()
                twist_before = self._twist.clone()
                self._twist.copy_(
                    torch.where(
                        free, twist_before + self.dt * self._acceleration(inertia, twist_before, load), twist_before
                    )
                )
            self.solver.step(self.state, self.state, None, None, self.dt)
            wrench = self._harvest()
            if self._any_free:
                trial = self._twist.clone()
                after = trial + self.dt * self._acceleration(inertia, trial, wrench, gravity=False, gyro=False)
                self._move(torch.where(free, after, trial))
            result.copy_(wrench)
        return result

    def _harvest(self) -> Tensor:
        impulse, position, collider = (wp.to_torch(a) for a in self.solver.collect_collider_impulses(self.state))
        impulse, position, collider = impulse.reshape(-1, 3), position.reshape(-1, 3), collider.reshape(-1)
        body_of = wp.to_torch(self.solver.collider_body_index)
        body = torch.where(collider >= 0, body_of[collider.clamp(min=0).long()], torch.full_like(collider, -1)).long()
        keep = body >= 0
        body, impulse, position = body[keep], impulse[keep], position[keep]
        center = self._pose[:, :3]
        force = torch.zeros(self.count, 3, dtype=impulse.dtype, device=impulse.device).index_add(0, body, impulse)
        torque = torch.zeros_like(force).index_add(0, body, torch.linalg.cross(position - center[body], impulse))
        return torch.cat([force, torque], dim=1) / self.dt

    def _inertia(self) -> Tensor:
        """Inertia tensors ``[count, 3, 3]`` of the bodies in world axes."""
        rotation = to_matrix(self._pose[:, 3:])
        return rotation @ (self._moments[:, :, None] * rotation.transpose(1, 2))

    def _acceleration(
        self,
        inertia: Tensor,
        twist: Tensor,
        wrench: Tensor | None,
        gravity: bool = True,
        gyro: bool = True,
    ) -> Tensor:
        """Rate of change of the twist of free bodies under ``wrench`` (world axes, about the center of mass)."""
        torque = torch.zeros_like(twist[:, 3:]) if wrench is None else wrench[:, 3:].to(twist.device)
        force = torch.zeros_like(twist[:, :3]) if wrench is None else wrench[:, :3].to(twist.device)
        spin = twist[:, 3:]
        if gyro:
            torque = torque - torch.linalg.cross(spin, (inertia @ spin[:, :, None])[:, :, 0])
        linear = force / self._mass[:, None]
        if gravity:
            linear = linear + torch.tensor([0.0, 0.0, -GRAVITY], dtype=twist.dtype, device=twist.device)
        return torch.cat([linear, torch.linalg.solve(inertia, torque[:, :, None])[:, :, 0]], dim=1)

    def _move(self, twist: Tensor) -> None:
        """Advance the poses of the free bodies with ``twist`` and store it as their new velocity."""
        x, y, z, w = self._pose[:, 3:].unbind(-1)
        wx, wy, wz = twist[:, 3:].unbind(-1)
        quaternion = self._pose[:, 3:] + 0.5 * self.dt * torch.stack(
            [wx * w + wy * z - wz * y, wy * w + wz * x - wx * z, wz * w + wx * y - wy * x, -(wx * x + wy * y + wz * z)],
            dim=1,
        )
        quaternion = quaternion / quaternion.norm(dim=1, keepdim=True)
        free = self._free[:, None]
        self._pose[:, :3] = torch.where(free, self._pose[:, :3] + self.dt * twist[:, :3], self._pose[:, :3])
        self._pose[:, 3:] = torch.where(free, quaternion, self._pose[:, 3:])
        self._twist.copy_(torch.where(free, twist, self._twist))
