# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""NeSC: a learned terrain contact force between a rigid body and a sand surface (:class:`NeSC`).

This is the model of the sand package: it turns a body's surface elements, pose and twist and the sand's height field
into the wrench the sand exerts. It builds on the geometry, the reaction solve and the checkpoint code of the library.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import torch
from torch import Tensor, nn

from ..core import checkpoint
from ..core.rotation import to_matrix
from .elements import BodyElements
from .features import SandContact, contact_geometry
from .memory import ContactMemory, advance_memory
from .solve import reaction_solve
from .surface import SandSurface

PRESSURE = 1.0e4
"""Pressure scale [Pa] of the network outputs."""

INPUTS = 20
"""Number of inputs the network reads per element: 16 that do not depend on the candidate motion and 4 that do."""

OUTPUTS = 3
"""Number of outputs of the network: the pressure against the element's normal, the traction against its sliding, and
the factor of the inertial pressure."""

DENSITY = 1600.0
"""Reference density of the sand [kg/m^3]. The inertial pressure of an element is this density times the square of the
speed at which the element moves into the sand, times a learned factor."""

CONTACT_WIDTH = 0.003
"""Depth scale [m] over which the contact ramp turns on (the softplus knee)."""

CONTACT_SCALE = 0.05
"""Depth [m] at which the contact ramp equals one. Beyond the knee the ramp keeps growing linearly with depth, so the
force of an element grows with how deep it sits; the network's stress is the force per unit ramp."""

CONTACT_LEVEL = 0.015
"""Start value [m] of the learned contact level: the engagement (depth in the sand) at which the ramp turns on."""

FLOOR_LENGTH = 0.06
"""Length [m] over which the floor under the sand is felt: an element at this height above the floor sees 0.37."""


@dataclass
class _ElementInputs:
    """What the network and the force of the engaged elements need that does not depend on the candidate motion.

    The reaction solve tries several candidate motions of a free body in one step; this is computed once for all of
    them. Every field has one entry per engaged element, in the order of ``contact.row`` and ``contact.column``.
    """

    network: Tensor
    """Network inputs ``[engaged elements, 16]`` that do not depend on the candidate motion."""

    weight: Tensor
    """Area times the contact ramp [m^2], the factor of the network's stress in the element's force."""

    inertial: Tensor
    """Force [N] of the inertial pressure of the element at a factor of one, density times the square of the element's
    speed into the sand times its area."""


class NeSC(nn.Module):
    """Neural sand contact: the force terrain exerts on a rigid body, from the body's surface and the sand surface.

    The body is a set of small flat surface elements (see :class:`~newton_neural.sand.BodyElements`). One network,
    shared by every element, looks at a single element and what is around it only through a few numbers: how deep the
    element is, below the free sand surface beside the body and under the sand that lies on it, which way it faces,
    how fast it moves and how it moves relative to that facing, how much of the body is engaged around it, how much
    the body has been moving lately, facing its way and facing against it, and how close the floor under the sand is.
    It returns the pressure against the element's normal and the traction against its sliding, and the factor of an
    inertial pressure that grows with the square of the speed at which the element moves into the sand. The static
    stresses grow from zero at a learned contact level under the surface: a frictional bed has no strength at its top.
    The wrench on the body is the sum over its elements, so one law serves every shape.

    That law gives the *limit*: the most the sand can oppose to a given motion. A body whose motion is prescribed (a
    robot foot driven by a controller, a plate on a rail) receives the limit as it is. A free body, whose motion the
    sand itself changes, receives the reaction that stops it where the limit is strong enough and the limit where it
    is not, found by :func:`~newton_neural.sand.reaction_solve`. The mass and inertia of the body enter there and
    nowhere else.

    The model has no absolute height: the depth is measured from the sand surface beside the body. It has a memory of
    the body's motion (:class:`~newton_neural.sand.ContactMemory`, ten numbers per body without parameters), which a
    solver carries from step to step with :meth:`advance`. A body with prescribed motion is given its own memory: the
    direction it was last moving in sets the direction of the limit and how long ago it moved is an input, so a foot
    that has just stopped still meets the sand as one that is still loaded. A free body is given the memory of a body
    that has been moving for good, whatever it did before: its motion is what the reaction solve finds, and the model
    is trained that way.

    Args:
        hidden_dim: Width of the hidden layers.
        layer_count: Number of hidden layers.
        iteration_count: Number of iterations of the free-body reaction solve.
        frame_dt: Step length [s] of the data the model is used with.
        gravity: Gravitational acceleration [m/s^2] along ``-z``.
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 256,
        layer_count: int = 4,
        iteration_count: int = 2,
        frame_dt: float = 0.005,
        gravity: float = 9.81,
    ) -> None:
        super().__init__()
        if min(hidden_dim, layer_count, iteration_count) < 1 or frame_dt <= 0.0:
            raise ValueError(
                "hidden_dim, layer_count and iteration_count are 1 or more and frame_dt is positive, got "
                f"{hidden_dim=}, {layer_count=}, {iteration_count=}, {frame_dt=}"
            )
        self.hidden_dim = hidden_dim
        self.layer_count = layer_count
        self.iteration_count = iteration_count
        self.frame_dt = frame_dt
        self.gravity = gravity
        widths = [INPUTS] + [hidden_dim] * layer_count
        blocks: list[nn.Module] = []
        for width_in, width_out in itertools.pairwise(widths):
            blocks += [nn.Linear(width_in, width_out), nn.SiLU()]
        self.network = nn.Sequential(*blocks, nn.Linear(hidden_dim, OUTPUTS))
        nn.init.zeros_(self.network[-1].weight)
        with torch.no_grad():
            self.network[-1].bias.copy_(torch.tensor([1.0, 0.0, 0.0]))
        self.contact_level = nn.Parameter(torch.tensor(CONTACT_LEVEL))

    def advance(self, memory: ContactMemory, twist: Tensor) -> ContactMemory:
        """The memory of the bodies after a step of length ``frame_dt`` in which they had ``twist`` ``[batch, 6]``.

        Call it with the body's own twist at the start of the step, then give the result to :meth:`wrench`.
        """
        return advance_memory(memory, twist, self.frame_dt)

    def _prepare(self, contact: SandContact, speed_twist: Tensor, memory: ContactMemory) -> _ElementInputs:
        """Inputs and force factors of the engaged elements that do not depend on the candidate motion.

        Args:
            contact: Geometry of the bodies, from :func:`~newton_neural.sand.contact_geometry`.
            speed_twist: Twist ``[batch, 6]`` the element speeds are taken from: the body's own twist at the start of
                the step.
            memory: Memory of the bodies' motion at the start of the step, after it has seen the step's twist.
        """
        row, column = contact.row, contact.column
        normal = contact.normal[row, column]
        offset = contact.offset[row, column]
        velocity = speed_twist[row, :3] + torch.linalg.cross(speed_twist[row, 3:], offset)
        speed = velocity.norm(dim=-1)
        strength, moving = memory.strength[row], memory.moving[row]
        engaged = torch.log1p(contact.engaged_area.sum(dim=1)[row] / 0.01)
        confinement = contact.confinement[row, column]
        facing = torch.log1p(contact.facing_area[row, column] / 0.01)
        floor = torch.exp(-contact.height[row, column].clamp(min=0) / FLOOR_LENGTH)
        columns = [
            (10 * contact.depth[row, column]).clamp(-1, 4),
            (10 * contact.above[row, column]).clamp(-1, 4),
            normal[:, 2],
            torch.tanh(speed / 0.05),
            torch.tanh(speed / 0.5),
            engaged,
            strength,
            moving[:, 0],
            moving[:, 1],
            moving[:, 2],
            moving[:, 3],
            confinement[:, 0],
            confinement[:, 1],
            facing[:, 0],
            facing[:, 1],
            floor,
        ]
        network = torch.stack(columns, dim=-1)
        ramp = torch.nn.functional.softplus((contact.engagement[row, column] - self.contact_level) / CONTACT_WIDTH)
        area = contact.area[row, column]
        weight = area * ramp * (CONTACT_WIDTH / CONTACT_SCALE) * contact.bearing[row, column]
        approach = (velocity * normal).sum(-1).clamp(min=0)
        inertial = DENSITY * approach * approach * contact.gate[row, column] * area
        return _ElementInputs(network, weight, inertial)

    def _limit(self, contact: SandContact, prepared: _ElementInputs, direction: Tensor) -> Tensor:
        """Wrench the sand opposes to a motion, at most.

        Args:
            contact: Geometry of the bodies, from :func:`~newton_neural.sand.contact_geometry`.
            prepared: Inputs that do not depend on the motion, from :meth:`_prepare`.
            direction: Candidate motion ``[batch, 6]``, a twist (linear velocity, angular velocity) in world axes of
                size at most one, where the size of a twist is ``|linear| + 0.1 |angular|``.

        Returns:
            Wrench ``[batch, 6]`` (force, torque about the center of mass) in world axes.
        """
        row, column = contact.row, contact.column
        normal_all = contact.normal
        velocity = direction[:, None, :3] + torch.linalg.cross(direction[:, None, 3:], contact.offset)
        unit = velocity * torch.rsqrt((velocity * velocity).sum(-1, keepdim=True) + 0.01)
        into_all = (unit * normal_all).sum(-1)
        leading = (contact.engaged_area * into_all.clamp(min=0)).sum(dim=1)

        normal = normal_all[row, column]
        unit_engaged = unit[row, column]
        into = into_all[row, column]
        tangent = unit_engaged - into[:, None] * normal
        slide = torch.sqrt((tangent * tangent).sum(-1) + 1e-8)
        moving = torch.stack([into, unit_engaged[:, 2], slide, torch.log1p(leading[row] / 0.01)], dim=-1)
        output = self.network(torch.cat([prepared.network, moving], dim=1))
        stress = torch.nn.functional.softplus(output[:, :2]) * PRESSURE
        inertial = torch.nn.functional.softplus(output[:, 2]) * prepared.inertial
        force = (
            prepared.weight[:, None] * (-stress[:, 0:1] * normal - stress[:, 1:2] * tangent / slide[:, None])
            - inertial[:, None] * normal
        )
        torque = torch.linalg.cross(contact.offset[row, column], force)
        wrench = torch.zeros(direction.shape[0], 6, dtype=direction.dtype, device=direction.device)
        return wrench.index_add(0, row, torch.cat([force, torque], dim=1))

    def wrench(
        self,
        elements: BodyElements,
        body: Tensor,
        pose: Tensor,
        twist: Tensor,
        memory: ContactMemory,
        surface: SandSurface,
        *,
        inverse_inertia: Tensor | None = None,
        external_wrench: Tensor | None = None,
    ) -> Tensor:
        """Sand wrench on a batch of bodies during one step.

        Rows with a positive inverse mass are free bodies and get the reaction; all other rows are prescribed and get
        the limit. Both kinds can be mixed in one call. The call reads the number of rows of each kind back to the
        host, so a CUDA graph cannot capture it.

        Args:
            elements: Element sets of all bodies.
            body: Which element set each row uses, ``[batch]`` integers.
            pose: Body poses ``[batch, 7]``: center of mass position and quaternion ``(x, y, z, w)`` at the start of
                the step, in the frame of the surface.
            twist: Twist ``[batch, 6]`` (linear, angular velocity about the center of mass, world axes) at the start
                of the step.
            memory: Memory of the bodies' motion at the start of the step, after it has seen this step's twist
                (:meth:`advance`). Only the rows of prescribed bodies read it: a free body is given the memory of a
                body that has been moving for good (:meth:`ContactMemory.held`).
            surface: Sand surfaces at the start of the step.
            inverse_inertia: ``[batch, 4]``: inverse mass [1/kg] and the inverse principal moments of inertia
                [1/(kg m^2)] in the body frame. Zeros, or ``None``, mark a prescribed body.
            external_wrench: Load ``[batch, 6]`` applied to free bodies during the step, world axes, about the
                center of mass; gravity is added by the model.

        Returns:
            The wrench ``[batch, 6]`` the sand exerts, world axes, about the center of mass.
        """
        out = torch.zeros_like(twist)
        if inverse_inertia is None:
            inverse_inertia = torch.zeros(twist.shape[0], 4, dtype=twist.dtype, device=twist.device)
        free = inverse_inertia[:, 0] > 0
        for rows, is_free in ((~free).nonzero()[:, 0], False), (free.nonzero()[:, 0], True):
            if rows.numel() == 0:
                continue
            contact = contact_geometry(elements, body[rows], pose[rows], surface.select(rows))
            # The element speeds are those of the body's own twist at the start of the step; the memory is the
            # body's own for a prescribed body and that of a body moving for good for a free one.
            kept = (
                ContactMemory.held((rows.numel(),), dtype=twist.dtype, device=twist.device)
                if is_free
                else memory.select(rows)
            )
            prepared = self._prepare(contact, twist[rows], kept)
            if not is_free:
                out = out.index_copy(0, rows, self._limit(contact, prepared, kept.direction))
                continue
            rotation = to_matrix(pose[rows, 3:])
            inverse_mass = inverse_inertia[rows, 0]
            inverse_world = rotation @ (inverse_inertia[rows, 1:, None] * rotation.transpose(1, 2))
            # The twist after the step if the sand did nothing: gravity, the load and the gyroscopic torque act.
            spin = twist[rows, 3:]
            torque = -torch.linalg.cross(spin, torch.linalg.solve(inverse_world, spin[:, :, None])[:, :, 0])
            linear = twist.new_tensor([0.0, 0.0, -self.gravity]).expand(rows.numel(), 3)
            if external_wrench is not None:
                linear = linear + external_wrench[rows, :3] * inverse_mass[:, None]
                torque = torque + external_wrench[rows, 3:]
            trial = twist[rows] + self.frame_dt * torch.cat(
                [linear, (inverse_world @ torque[:, :, None])[:, :, 0]], dim=1
            )
            solved, _ = reaction_solve(
                functools.partial(self._limit, contact, prepared),
                trial,
                inverse_mass,
                inverse_world,
                self.frame_dt,
                self.iteration_count,
            )
            out = out.index_copy(0, rows, solved)
        return out

    def config(self) -> dict[str, float | int]:
        """Constructor arguments that rebuild the model."""
        return {
            "hidden_dim": self.hidden_dim,
            "layer_count": self.layer_count,
            "iteration_count": self.iteration_count,
            "frame_dt": self.frame_dt,
            "gravity": self.gravity,
        }

    def save(self, path: str | Path) -> None:
        """Write the model to a checkpoint file."""
        checkpoint.write(path, {"model": "NeSC", "config": self.config()}, self.state_dict())

    @classmethod
    def load(cls, path: str | Path, *, device: torch.device | str | None = None) -> Self:
        """Read a model written by :meth:`save`."""
        manifest, state = checkpoint.read(path)
        if manifest.get("model") != "NeSC":
            raise ValueError(f"{path} holds a {manifest.get('model')!r} model, not a NeSC model")
        nesc = cls(**manifest["config"])
        nesc.load_state_dict(state)
        return nesc if device is None else nesc.to(device)
