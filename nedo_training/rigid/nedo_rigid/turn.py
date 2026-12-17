# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""One rotation as a unit quaternion in Python floats, for the start state sampling on the host.

The sampling composes a few single rotations for each link of a chain. SciPy's ``Rotation`` spends about 20 microseconds
of array handling on each such operation, which made the sampling the largest part of a training update. ``Turn`` has
the part of the ``Rotation`` interface that the sampling uses, with the same formulas and the same random draws.
"""

import math

import numpy as np


class Turn:
    __slots__ = ("w", "x", "y", "z")

    def __init__(self, x: float, y: float, z: float, w: float):
        self.x, self.y, self.z, self.w = x, y, z, w

    @staticmethod
    def identity() -> "Turn":
        return Turn(0.0, 0.0, 0.0, 1.0)

    @staticmethod
    def from_quat(quat) -> "Turn":
        """From a quaternion (xyzw) of any length."""
        x, y, z, w = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
        norm = math.sqrt(x * x + y * y + z * z + w * w)
        return Turn(x / norm, y / norm, z / norm, w / norm)

    @staticmethod
    def from_rotvec(vector) -> "Turn":
        x, y, z = float(vector[0]), float(vector[1]), float(vector[2])
        angle = math.sqrt(x * x + y * y + z * z)
        if angle <= 1.0e-3:  # the series of sin(angle / 2) / angle
            square = angle * angle
            scale = 0.5 - square / 48.0 + square * square / 3840.0
        else:
            scale = math.sin(0.5 * angle) / angle
        return Turn(scale * x, scale * y, scale * z, math.cos(0.5 * angle))

    @staticmethod
    def random(rng) -> "Turn":
        """A uniform random rotation; it takes the same four normal draws from `rng` as SciPy's ``Rotation.random``."""
        return Turn.from_quat(rng.normal(size=4))

    def __mul__(self, other: "Turn") -> "Turn":
        """The rotation `other` followed by this one."""
        ax, ay, az, aw = self.x, self.y, self.z, self.w
        bx, by, bz, bw = other.x, other.y, other.z, other.w
        return Turn(
            aw * bx + bw * ax + ay * bz - az * by,
            aw * by + bw * ay + az * bx - ax * bz,
            aw * bz + bw * az + ax * by - ay * bx,
            aw * bw - ax * bx - ay * by - az * bz,
        )

    def inv(self) -> "Turn":
        return Turn(-self.x, -self.y, -self.z, self.w)

    def apply(self, vector) -> np.ndarray:
        """The rotated vector [3]."""
        x, y, z, w = self.x, self.y, self.z, self.w
        a, b, c = float(vector[0]), float(vector[1]), float(vector[2])
        tx, ty, tz = 2.0 * (y * c - z * b), 2.0 * (z * a - x * c), 2.0 * (x * b - y * a)
        return np.array((a + w * tx + y * tz - z * ty, b + w * ty + z * tx - x * tz, c + w * tz + x * ty - y * tx))

    def as_quat(self) -> np.ndarray:
        return np.array((self.x, self.y, self.z, self.w))

    def as_rotvec(self) -> np.ndarray:
        return rotation_vectors(self.as_quat()[None])[0]


def relative_turns(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Quaternions (xyzw) [N, 4] of the rotations from `first` to `second`, in the frames of `first`."""
    ax, ay, az, aw = -first[:, 0], -first[:, 1], -first[:, 2], first[:, 3]
    bx, by, bz, bw = second[:, 0], second[:, 1], second[:, 2], second[:, 3]
    return np.stack(
        (
            aw * bx + bw * ax + ay * bz - az * by,
            aw * by + bw * ay + az * bx - ax * bz,
            aw * bz + bw * az + ax * by - ay * bx,
            aw * bw - ax * bx - ay * by - az * bz,
        ),
        axis=1,
    )


def rotation_vectors(quats: np.ndarray) -> np.ndarray:
    """Rotation vectors [N, 3] of unit quaternions (xyzw) [N, 4], with angles in [0, pi]."""
    quats = np.where(quats[:, 3:] < 0.0, -quats, quats)
    angle = 2.0 * np.arctan2(np.linalg.norm(quats[:, :3], axis=1), quats[:, 3])
    small = angle <= 1.0e-3
    square = angle * angle
    series = 2.0 + square / 12.0 + 7.0 * square * square / 2880.0  # the series of angle / sin(angle / 2)
    scale = np.where(small, series, angle / np.sin(0.5 * np.where(small, 1.0, angle)))
    return scale[:, None] * quats[:, :3]
