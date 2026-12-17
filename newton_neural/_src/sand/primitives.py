# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Random ways to move a body through sand, used to record training data (:class:`PrimitiveBase`).

The model is as good as the motions it was recorded on. A primitive draws one random motion of a body, prescribed or
free, and the recorder mixes them; subclass :class:`PrimitiveBase` to record another kind of motion.
"""

from __future__ import annotations

import itertools
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..core.rotation import to_matrix
from .tray import GRAVITY, SandBody

TRAVEL = 0.1
"""Farthest [m] a primitive drifts a body sideways in an episode: a body with a 10 cm reach stays clear of the walls."""


@dataclass
class SandMotion:
    """What happens to one body during one episode.

    For a prescribed body, ``pose`` and ``twist`` are the motion at every step. For a free body, only the first row
    of each is used, as the state it is released in, and ``load`` is the wrench applied to it at every step.
    """

    pose: Tensor
    """Poses ``[steps, 7]`` in the tray frame."""

    twist: Tensor
    """Twists ``[steps, 6]``: linear and angular velocity, world axes."""

    load: Tensor
    """Applied wrench ``[steps, 6]`` on a free body, world axes, about its center of mass; zeros if prescribed."""


class PrimitiveBase(ABC):
    """A random kind of motion of a body in the sand.

    A primitive draws one motion per call to :meth:`sample`. Subclass it to add a kind of motion to the recorded
    data: implement :meth:`sample` and set :attr:`free` to say which bodies it is for.
    """

    free: bool = False
    """Whether the primitive is for free bodies (released, loaded) rather than prescribed ones."""

    @abstractmethod
    def sample(self, rng: np.random.Generator, body: SandBody, steps: int, dt: float) -> SandMotion:
        """Draw a motion of ``steps`` steps of length ``dt`` [s] for ``body``."""

    def __repr__(self) -> str:
        # The API page prints ``PRIMITIVES``: a default repr would put a memory address in it that changes per build.
        return f"{type(self).__name__}()"


def _smooth(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _keyframes(time: np.ndarray, times: list[float], values: list[float]) -> np.ndarray:
    """Value that eases from one keyframe to the next, standing still at each."""
    out = np.full_like(time, values[0])
    for (t0, t1), (v0, v1) in zip(itertools.pairwise(times), itertools.pairwise(values), strict=True):
        out += (v1 - v0) * _smooth((time - t0) / max(t1 - t0, 1e-6))
    return out


def _quaternion(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = (
        np.cos(roll / 2),
        np.sin(roll / 2),
        np.cos(pitch / 2),
        np.sin(pitch / 2),
        np.cos(yaw / 2),
        np.sin(yaw / 2),
    )
    return np.stack(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ],
        axis=-1,
    )


def _drift(rng: np.random.Generator, speed: float, total: float) -> np.ndarray:
    """Drift velocity ``[2]`` [m/s], up to ``speed`` per axis and at most ``TRAVEL`` of travel in ``total`` seconds."""
    limit = min(speed, TRAVEL / total)
    return rng.uniform(-limit, limit, 2)


def _prescribed(body: SandBody, dt: float, xy: np.ndarray, depth: np.ndarray, angles: np.ndarray) -> SandMotion:
    """Pose and twist of a prescribed body from where its lowest point is.

    The arrays hold one step before the first and one after the last, for the twist.

    Args:
        body: The body.
        dt: Step length [s].
        xy: Horizontal positions ``[steps + 2, 2]``.
        depth: Depth ``[steps + 2]`` of the body's lowest point below the flat bed level.
        angles: Roll, pitch and yaw ``[steps + 2, 3]`` [rad].
    """
    quaternion = torch.from_numpy(_quaternion(*angles.T)).float()
    rotation = to_matrix(quaternion)
    z = torch.from_numpy(-depth).float() - body.elements().lowest(rotation)
    position = torch.cat([torch.from_numpy(xy).float(), z[:, None]], dim=1).double()
    rotation = rotation.double()
    linear = (position[2:] - position[:-2]) / (2 * dt)
    spin = (rotation[2:] - rotation[:-2]) / (2 * dt) @ rotation[1:-1].transpose(1, 2)
    angular = torch.stack([spin[:, 2, 1], spin[:, 0, 2], spin[:, 1, 0]], dim=1)
    pose = torch.cat([position[1:-1], quaternion[1:-1].double()], dim=1)
    return SandMotion(pose.float(), torch.cat([linear, angular], dim=1).float(), torch.zeros(len(pose), 6))


def _time(steps: int, dt: float) -> np.ndarray:
    return (np.arange(steps + 2) - 1) * dt


def _tilt(rng: np.random.Generator, time: np.ndarray, amount: float) -> np.ndarray:
    """Slowly varying roll and pitch of up to ``amount`` [rad]."""
    angles = np.zeros((len(time), 3))
    for axis in range(2):
        knots = np.sort(rng.uniform(0, time[-1], 3))
        angles[:, axis] = _keyframes(time, [0.0, *knots], list(rng.uniform(-amount, amount, 4)))
    return angles


class PrimitivePress(PrimitiveBase):
    """Presses the body into the sand and lifts it, once to three times, each to a depth and speed of its own."""

    def sample(self, rng: np.random.Generator, body: SandBody, steps: int, dt: float) -> SandMotion:
        time = _time(steps, dt)
        total = time[-1]
        cycles = int(rng.integers(1, 4))
        times, depths = [0.0], [-rng.uniform(0.03, 0.06)]
        for k in range(cycles):
            speed = math.exp(rng.uniform(math.log(0.03), math.log(0.6)))
            target = rng.uniform(0.005, 0.07) * (k + 1) / cycles + 0.005
            times += [
                times[-1] + (target - depths[-1]) / speed,
                times[-1] + (target - depths[-1]) / speed + rng.uniform(0.05, 0.4),
            ]
            depths += [target, target]
            if k < cycles - 1:
                times.append(times[-1] + rng.uniform(0.1, 0.3))
                depths.append(-rng.uniform(0.0, 0.03))
        scale = min(1.0, 0.95 * total / times[-1])
        depth = _keyframes(time, [t * scale for t in times], depths)
        drift = _drift(rng, 0.06, total)
        xy = np.stack([rng.uniform(-0.05, 0.05) + drift[0] * time, rng.uniform(-0.05, 0.05) + drift[1] * time], axis=1)
        angles = _tilt(rng, time, 0.12)
        angles[:, 2] = rng.uniform(-math.pi, math.pi)
        return _prescribed(body, dt, xy, depth, angles)


class PrimitiveDrag(PrimitiveBase):
    """Drags the body through the surface layer in a random direction, with a speed and a depth set at random."""

    def sample(self, rng: np.random.Generator, body: SandBody, steps: int, dt: float) -> SandMotion:
        time = _time(steps, dt)
        total = time[-1]
        speed = math.exp(rng.uniform(math.log(0.05), math.log(0.8)))
        speed = min(speed, 0.3 / total)
        heading = rng.uniform(-math.pi, math.pi)
        ramp = _smooth(time / rng.uniform(0.15, 0.4)) * _smooth((total - time) / 0.15)
        along = np.cumsum(speed * ramp) * dt
        xy = np.stack(
            [
                -0.5 * along[-1] * np.cos(heading) + along * np.cos(heading),
                -0.5 * along[-1] * np.sin(heading) + along * np.sin(heading),
            ],
            axis=1,
        )
        entry = rng.uniform(0.003, 0.04)
        depth = _keyframes(time, [0.0, 0.2, total - 0.2, total], [-0.03, entry, entry, -0.03])
        angles = _tilt(rng, time, 0.1)
        angles[:, 2] = rng.uniform(-math.pi, math.pi)
        return _prescribed(body, dt, xy, depth, angles)


class PrimitiveTwist(PrimitiveBase):
    """Turns the body about its vertical axis in the sand while it drifts a little."""

    def sample(self, rng: np.random.Generator, body: SandBody, steps: int, dt: float) -> SandMotion:
        time = _time(steps, dt)
        total = time[-1]
        depth = _keyframes(
            time, [0.0, 0.25, total - 0.25, total], [-0.02, rng.uniform(0.01, 0.045), rng.uniform(0.01, 0.045), -0.02]
        )
        sweep = rng.uniform(0.3, 1.3)
        rate = rng.uniform(0.4, 2.0)
        angles = _tilt(rng, time, 0.08)
        angles[:, 2] = rng.uniform(-math.pi, math.pi) + sweep * np.sin(rate * time)
        drift = _drift(rng, 0.04, total)
        xy = np.stack([drift[0] * time, drift[1] * time], axis=1)
        return _prescribed(body, dt, xy, depth, angles)


class PrimitiveStep(PrimitiveBase):
    """Puts the body down like a foot, with a pitch and a roll, lets it slip and roll over, and lifts it off."""

    def sample(self, rng: np.random.Generator, body: SandBody, steps: int, dt: float) -> SandMotion:
        time = _time(steps, dt)
        total = time[-1]
        land = rng.uniform(0.15, 0.4) * total
        stance = land + rng.uniform(0.25, 0.5) * total
        lift = min(stance + rng.uniform(0.1, 0.25) * total, 0.97 * total)
        approach = rng.uniform(0.05, 0.9)
        height = rng.uniform(0.03, 0.08)
        sink = rng.uniform(0.01, 0.05)
        depth = _keyframes(
            time,
            [0.0, land - height / approach, land, stance, lift],
            [-height, -height, sink, sink + rng.uniform(0.0, 0.02), -rng.uniform(0.03, 0.08)],
        )
        angles = np.zeros((len(time), 3))
        angles[:, 0] = _keyframes(
            time, [0.0, land, stance], [rng.uniform(-0.2, 0.2), rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15)]
        )
        angles[:, 1] = _keyframes(
            time,
            [0.0, land, stance, lift],
            [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4)],
        )
        angles[:, 2] = rng.uniform(-math.pi, math.pi)
        slip = rng.uniform(-0.3, 0.3, 2)
        xy = np.stack(
            [
                slip[0] * _smooth((time - land) / (stance - land + 1e-6)) * 0.3,
                slip[1] * _smooth((time - land) / (stance - land + 1e-6)) * 0.3,
            ],
            axis=1,
        )
        return _prescribed(body, dt, xy, depth, angles)


class PrimitiveDrop(PrimitiveBase):
    """Releases a free body above the sand with a random velocity and spin, so that it lands and settles."""

    free = True

    def sample(self, rng: np.random.Generator, body: SandBody, steps: int, dt: float) -> SandMotion:
        angles = np.concatenate([rng.uniform(-0.25, 0.25, 2), [rng.uniform(-math.pi, math.pi)]])
        quaternion = torch.from_numpy(_quaternion(*angles[:, None])).float()
        gap = rng.uniform(0.003, 0.05)
        z = gap - float(body.elements().lowest(to_matrix(quaternion))[0])
        pose = torch.zeros(steps, 7)
        pose[:, :2] = torch.from_numpy(rng.uniform(-0.05, 0.05, 2)).float()
        pose[:, 2], pose[:, 3:] = z, quaternion[0]
        twist = torch.zeros(steps, 6)
        twist[:, 0:2] = torch.from_numpy(rng.uniform(-0.3, 0.3, 2)).float()
        twist[:, 2] = -rng.uniform(0.0, 1.2)
        twist[:, 3:5] = torch.from_numpy(rng.uniform(-1.5, 1.5, 2)).float()
        twist[:, 5] = rng.uniform(-1.0, 1.0)
        return SandMotion(pose, twist, torch.zeros(steps, 6))


class PrimitiveLoaded(PrimitiveBase):
    """Sets a free body on the sand and loads it: a vertical load that rises and falls, with a sideways share."""

    free = True

    def sample(self, rng: np.random.Generator, body: SandBody, steps: int, dt: float) -> SandMotion:
        if body.mass is None:
            raise ValueError("A loaded primitive is for a free body, which has a mass.")
        motion = PrimitiveDrop().sample(rng, body, steps, dt)
        weight = body.mass * GRAVITY
        time = np.arange(steps) * dt
        total = time[-1] + dt
        peak = rng.uniform(0.3, 2.5) * weight
        rise = rng.uniform(0.1, 0.4) * total
        envelope = _smooth(time / rise) * (1 - _smooth((time - 0.6 * total) / (0.3 * total)) * rng.uniform(0.0, 1.0))
        shear = rng.uniform(-0.4, 0.4, 2)
        load = np.zeros((steps, 6))
        load[:, 2] = -peak * envelope
        load[:, 0:2] = shear * (peak * envelope)[:, None]
        motion.load = torch.from_numpy(load).float()
        motion.twist[:, 2] *= 0.3
        return motion


PRIMITIVES: tuple[PrimitiveBase, ...] = (
    PrimitivePress(),
    PrimitiveDrag(),
    PrimitiveTwist(),
    PrimitiveStep(),
    PrimitiveDrop(),
    PrimitiveLoaded(),
)
"""The primitives the recorder draws from by default."""
