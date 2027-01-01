# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Filter CountingEngine candidates and group accepted contacts by source on the GPU.

Distance routines adapted from zhojyu/nedo collision/hash_kernels.py at 7fdfb8c.
The destination has fixed row offsets, so an atomic rank replaces the second
histogram scan used for compact flat lists. Keep counts and distances even when
the user-supplied contact rows cannot store every accepted pair.
"""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as error:
    if error.name != "triton":
        raise
    triton = None


def _jit(function):
    """Keep the module importable during package discovery without the optional CUDA backend."""
    return triton.jit(function) if triton is not None else None


@_jit
def dot(ax, ay, az, bx, by, bz):
    return tl.fma(ax, bx, tl.fma(ay, by, az * bz))


@_jit
def diff_product(a, b, c, d):
    cd = c * d
    return tl.fma(a, b, -cd) + tl.fma(-c, d, cd)


@_jit
def segment_distance(px, py, pz, qx, qy, qz, cx, cy, cz, dx, dy, dz, eps):
    ux = qx - px
    uy = qy - py
    uz = qz - pz
    vx = dx - cx
    vy = dy - cy
    vz = dz - cz
    rx = px - cx
    ry = py - cy
    rz = pz - cz
    a = dot(ux, uy, uz, ux, uy, uz)
    e = dot(vx, vy, vz, vx, vy, vz)
    f = dot(vx, vy, vz, rx, ry, rz)
    c = dot(ux, uy, uz, rx, ry, rz)
    b = dot(ux, uy, uz, vx, vy, vz)
    denom = diff_product(a, e, b, b)
    s = tl.where(denom > 0, tl.minimum(1.0, tl.maximum(0.0, diff_product(b, f, c, e) / denom)), 0.0)
    t = (b * s + f) / e
    s = tl.where(
        t < 0,
        tl.minimum(1.0, tl.maximum(0.0, -c / a)),
        tl.where(t > 1, tl.minimum(1.0, tl.maximum(0.0, (b - c) / a)), s),
    )
    t = tl.minimum(1.0, tl.maximum(0.0, t))
    s = tl.where(e <= eps, tl.minimum(1.0, tl.maximum(0.0, -c / a)), s)
    s = tl.where(a <= eps, 0.0, s)
    t = tl.where(a <= eps, tl.minimum(1.0, tl.maximum(0.0, f / e)), t)
    t = tl.where(e <= eps, 0.0, t)
    # Edge-local coordinates avoid cancellation far from the origin.
    x = tl.fma(t, vx, tl.fma(-s, ux, -rx))
    y = tl.fma(t, vy, tl.fma(-s, uy, -ry))
    z = tl.fma(t, vz, tl.fma(-s, uz, -rz))
    return tl.sqrt(dot(x, y, z, x, y, z))


@_jit
def point_segment_sq(px, py, pz, ax, ay, az, bx, by, bz):
    dx = bx - ax
    dy = by - ay
    dz = bz - az
    denom = dot(dx, dy, dz, dx, dy, dz)
    t = tl.where(denom > 0, tl.minimum(1.0, tl.maximum(0.0, dot(px - ax, py - ay, pz - az, dx, dy, dz) / denom)), 0.0)
    x = px - tl.fma(t, dx, ax)
    y = py - tl.fma(t, dy, ay)
    z = pz - tl.fma(t, dz, az)
    return dot(x, y, z, x, y, z)


@_jit
def triangle_distance(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz, valid):
    ux = bx - ax
    uy = by - ay
    uz = bz - az
    vx = cx - ax
    vy = cy - ay
    vz = cz - az
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    area = dot(nx, ny, nz, nx, ny, nz)
    rx = px - ax
    ry = py - ay
    rz = pz - az
    v = dot(ry * vz - rz * vy, rz * vx - rx * vz, rx * vy - ry * vx, nx, ny, nz) / area
    w = dot(uy * rz - uz * ry, uz * rx - ux * rz, ux * ry - uy * rx, nx, ny, nz) / area
    inside = (area > 0) & (v >= 0) & (w >= 0) & (1.0 - v - w >= 0)
    x = px - (ax + v * ux + w * vx)
    y = py - (ay + v * uy + w * vy)
    z = pz - (az + v * uz + w * vz)
    best = tl.where(inside, dot(x, y, z, x, y, z), float("inf"))
    if tl.sum((valid & ~inside).to(tl.int32), 0) > 0:
        best = tl.minimum(best, point_segment_sq(px, py, pz, ax, ay, az, bx, by, bz))
        best = tl.minimum(best, point_segment_sq(px, py, pz, ax, ay, az, cx, cy, cz))
        best = tl.minimum(best, point_segment_sq(px, py, pz, bx, by, bz, cx, cy, cz))
    return tl.sqrt(best)


@_jit
def _load_point(X, vertex, mask):
    return (
        tl.load(X + vertex * 3, mask, 0.0),
        tl.load(X + vertex * 3 + 1, mask, 0.0),
        tl.load(X + vertex * 3 + 2, mask, 0.0),
    )


@_jit
def _keep_unfiltered(keys, offsets, source, other, valid):
    start = tl.load(offsets + source)
    end = tl.load(offsets + source + 1)
    # Each Newton filter row stores sorted target IDs directly.
    key = other
    lo = tl.full(other.shape, 0, tl.int32) + start
    hi = tl.full(other.shape, 0, tl.int32) + end
    span = end - start
    while tl.max(span, 0) > 0:
        mid = (lo + hi) // 2
        value = tl.load(keys + mid, valid & (lo < hi), 0)
        lo = tl.where((lo < hi) & (value < key), mid + 1, lo)
        hi = tl.where(value >= key, mid, hi)
        span //= 2
    match = (lo < end) & (tl.load(keys + lo, valid & (lo < end), 0) == key)
    return valid & ~match


@_jit
def _write_pairs(pairs, source, target, slot, valid, capacity: tl.constexpr):
    index = 2 * (source.to(tl.int64) * capacity + slot)
    keep = valid & (slot < capacity)
    tl.store(pairs + index, source, keep)
    tl.store(pairs + index + 1, target, keep)


@_jit
def _group_rows(pairs, counts, nearest, source, target, distance, keep, capacity: tl.constexpr):
    slot = tl.atomic_add(counts + source, 1, keep, sem="relaxed")
    tl.atomic_min(nearest + source, distance, keep, sem="relaxed")
    _write_pairs(pairs, source, target, slot, keep, capacity)


@_jit
def query_contacts(
    X,
    PRIMS,
    META,
    SRC,
    DST,
    SIZE,
    FILTERS,
    FILTER_OFFSETS,
    PAIRS,
    COUNTS,
    NEAREST,
    radius,
    epsilon,
    WORLD,
    REST,
    exclusion,
    ROWS: tl.constexpr,
    N: tl.constexpr,
    BUFFER: tl.constexpr,
    CAP: tl.constexpr,
    VT: tl.constexpr,
    B: tl.constexpr,
):
    size = tl.load(SIZE)
    # Discard partial broad-phase results on overflow. Enumerate tiled pairs
    # without allocating a dense matrix or synchronizing a captured graph.
    overflow = (size > BUFFER) | (size < 0)
    total = tl.where(overflow, ROWS * N, size.to(tl.int64))
    for block in range(tl.program_id(0).to(tl.int64), tl.cdiv(total, B), tl.num_programs(0)):
        i = block * B + tl.arange(0, B)
        valid = i < total
        if overflow:
            source = (i // N).to(tl.int32)
            target = (i % N).to(tl.int32)
            if FILTERS is not None:
                valid = _keep_unfiltered(FILTERS, FILTER_OFFSETS, tl.minimum(source, ROWS - 1), target, valid)
            fwd = valid
            rev = valid & False
        else:
            row = tl.load(SRC + i, valid, 0)
            tagged = tl.load(DST + i, valid, 0)
            if VT:
                source = row
                target = tl.load(META + tagged * 4 + 3, valid, 0)
                fwd = valid
                rev = valid & False
            else:
                # The two high bits describe independent directional exclusions.
                source = tl.load(META + row * 4 + 2, valid, 0)
                target = tl.load(META + (tagged & 0x3FFFFFFF) * 4 + 2, valid, 0)
                fwd = valid & ((tagged & 0x40000000) != 0)
                rev = valid & (tagged < 0)
        if VT:
            a = source
            c = tl.load(PRIMS + target * 3, valid, 0)
            d = tl.load(PRIMS + target * 3 + 1, valid, 0)
            e = tl.load(PRIMS + target * 3 + 2, valid, 0)
            valid &= (a != c) & (a != d) & (a != e)
        else:
            a = tl.load(PRIMS + source * 2, valid, 0)
            b = tl.load(PRIMS + source * 2 + 1, valid, 0)
            c = tl.load(PRIMS + target * 2, valid, 0)
            d = tl.load(PRIMS + target * 2 + 1, valid, 0)
            valid &= (a != c) & (a != d) & (b != c) & (b != d)
        if WORLD is not None:
            left = tl.load(WORLD + a, valid, -1)
            right = tl.load(WORLD + c, valid, -1)
            valid &= (left < 0) | (right < 0) | (left == right)
        if VT:
            distance = triangle_distance(
                *_load_point(X, a, valid),
                *_load_point(X, c, valid),
                *_load_point(X, d, valid),
                *_load_point(X, e, valid),
                valid,
            )
            if REST is not None:
                valid &= (
                    triangle_distance(
                        *_load_point(REST, a, valid),
                        *_load_point(REST, c, valid),
                        *_load_point(REST, d, valid),
                        *_load_point(REST, e, valid),
                        valid,
                    )
                    >= exclusion
                )
        else:
            distance = segment_distance(
                *_load_point(X, a, valid),
                *_load_point(X, b, valid),
                *_load_point(X, c, valid),
                *_load_point(X, d, valid),
                epsilon,
            )
            if REST is not None:
                valid &= (
                    segment_distance(
                        *_load_point(REST, a, valid),
                        *_load_point(REST, b, valid),
                        *_load_point(REST, c, valid),
                        *_load_point(REST, d, valid),
                        epsilon,
                    )
                    >= exclusion
                )
        keep = valid & (distance < radius)
        _group_rows(PAIRS, COUNTS, NEAREST, source, target, distance, keep & fwd, CAP)
        if not VT:
            _group_rows(PAIRS, COUNTS, NEAREST, target, source, distance, keep & rev, CAP)
