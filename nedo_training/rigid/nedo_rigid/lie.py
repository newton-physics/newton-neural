# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Quaternion helpers (xyzw, as Newton) that are safe for autograd at zero rotation."""

import torch

_EPS = 1.0e-24


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ),
        -1,
    )


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((-q[..., :3], q[..., 3:]), -1)


def quat_relative(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Right rotation from a to b, with exact zero vector part for identical orientations."""
    b = torch.where((a * b).sum(-1, keepdim=True) < 0, -b, b)
    delta = quat_mul(quat_conj(a), b - a)
    return torch.cat((delta[..., :3], (a * b).sum(-1, keepdim=True)), -1)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * torch.linalg.cross(u, v)
    return v + w * t + torch.linalg.cross(u, t)


def quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return quat_rotate(quat_conj(q), v)


def quat_exp(r: torch.Tensor) -> torch.Tensor:
    """Rotation vector to unit quaternion."""
    angle = ((r * r).sum(-1, keepdim=True) + _EPS).sqrt()
    return torch.cat((r * (torch.sin(0.5 * angle) / angle), torch.cos(0.5 * angle)), -1)


def quat_log(q: torch.Tensor) -> torch.Tensor:
    """Unit quaternion to rotation vector, with the angle in [0, pi]."""
    q = torch.where(q[..., 3:] < 0, -q, q)
    v = q[..., :3]
    norm = ((v * v).sum(-1, keepdim=True) + _EPS).sqrt()
    return v * (2.0 * torch.atan2(norm, q[..., 3:]) / norm)


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True)


def retract(x: torch.Tensor, q: torch.Tensor, step: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a body step (translation, rotation vector; both in the body frame) on the right."""
    return x + quat_rotate(q, step[..., :3]), quat_normalize(quat_mul(q, quat_exp(step[..., 3:])))


def solve3(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """`matrix^-1 vector` for 3x3 matrices [..., 3, 3], by the adjugate.

    A closed form of elementwise operations: a CUDA graph can record it and a compiler can fuse it, which a
    LAPACK solve allows neither. It runs in float64 and returns the type of `vector`, so its error is the rounding
    of the result, below the error of an LU solve in float32."""
    m, (bx, by, bz) = matrix.double(), vector.double().unbind(-1)
    a00, a01, a02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    a10, a11, a12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    a20, a21, a22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    c00, c01, c02 = a11 * a22 - a12 * a21, a02 * a21 - a01 * a22, a01 * a12 - a02 * a11
    c10, c11, c12 = a12 * a20 - a10 * a22, a00 * a22 - a02 * a20, a02 * a10 - a00 * a12
    c20, c21, c22 = a10 * a21 - a11 * a20, a01 * a20 - a00 * a21, a00 * a11 - a01 * a10
    determinant = a00 * c00 + a01 * c10 + a02 * c20
    result = torch.stack(
        (c00 * bx + c01 * by + c02 * bz, c10 * bx + c11 * by + c12 * bz, c20 * bx + c21 * by + c22 * bz), -1
    )
    return (result / determinant[..., None]).to(vector.dtype)
