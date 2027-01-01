# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Warp kernels of the two learned optimizers: everything of an iteration but the network.

The kernels prepare the inputs, apply the step and store the history directly in the arrays that the network
uses. G12 normalizes gradients over a closed one-ring. Rigid bodies use reductions per object.

A vector of a node (a gradient, an update) is a row of a 2D float array: 3 values for a particle, 6 values for a
body (translation, then rotation). A reduction per group is an atomic operation of one thread per node, so the
nodes of a group need not be contiguous; its float sum depends on the thread order.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from .network import SOFT_CLIP

wp.set_module_options({"enable_backward": False})

_SOFT_CLIP = wp.constant(float(SOFT_CLIP))
_TINY = wp.constant(float(np.finfo(np.float32).tiny))


# ------------------------------------------------------------------------------------------------- functions
@wp.func
def read3(values: wp.array2d[float], row: int, column: int) -> wp.vec3:
    return wp.vec3(values[row, column], values[row, column + 1], values[row, column + 2])


@wp.func
def write3(values: wp.array2d[float], row: int, column: int, value: wp.vec3):
    values[row, column] = value[0]
    values[row, column + 1] = value[1]
    values[row, column + 2] = value[2]


@wp.func
def largest_magnitude(value: wp.vec3) -> float:
    return wp.max(wp.max(wp.abs(value[0]), wp.abs(value[1])), wp.abs(value[2]))


@wp.func
def at_least(value: float, lower: float) -> float:
    """``value``, or ``lower`` when it is below; a value that is not a number stays, as the network inputs then
    show it."""
    if value < lower:
        return lower
    return value


@wp.func
def soft_clip(value: float) -> float:
    """``10 tanh(x / 10)``: the smooth limit on every network input."""
    return _SOFT_CLIP * wp.tanh(value / _SOFT_CLIP)


@wp.func
def rotate(q: wp.quat, v: wp.vec3) -> wp.vec3:
    """``v`` rotated by ``q``, with the formula of the training code; ``q`` need not have length 1."""
    u = wp.vec3(q[0], q[1], q[2])
    t = 2.0 * wp.cross(u, v)
    return v + q[3] * t + wp.cross(u, t)


@wp.func
def rotate_inverse(q: wp.quat, v: wp.vec3) -> wp.vec3:
    """``v`` rotated by the inverse of ``q``."""
    u = wp.vec3(q[0], q[1], q[2])
    t = 2.0 * wp.cross(u, v)
    return v - q[3] * t + wp.cross(u, t)


@wp.func
def relative_rotation(a: wp.quat, b: wp.quat) -> wp.quat:
    """The rotation ``inverse(a) * b``; its vector part is exactly zero for equal orientations."""
    near = b  # the one of b and -b on the side of a
    if a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0.0:
        near = wp.quat(-b[0], -b[1], -b[2], -b[3])
    ax = -a[0]  # the conjugate of a
    ay = -a[1]
    az = -a[2]
    aw = a[3]
    dx = near[0] - a[0]
    dy = near[1] - a[1]
    dz = near[2] - a[2]
    dw = near[3] - a[3]
    return wp.quat(
        aw * dx + ax * dw + ay * dz - az * dy,
        aw * dy - ax * dz + ay * dw + az * dx,
        aw * dz + ax * dy - ay * dx + az * dw,
        a[0] * near[0] + a[1] * near[1] + a[2] * near[2] + a[3] * near[3],
    )


@wp.func
def object_rms(peak: float, scaled_squares: float, free_count: float) -> float:
    """RMS of one part (translation or rotation) of the gradient over the free bodies of an object.

    ``peak`` is the largest magnitude of the part in the object and ``scaled_squares`` the sum of its squares after
    the division by ``peak``: a late gradient of a stiff contact can exceed the square root of the largest float32.
    """
    return at_least(peak * wp.sqrt(scaled_squares / (3.0 * wp.max(free_count, 1.0))), _TINY)


@wp.kernel
def accumulate_scaled_squares(
    gradient: wp.array2d[float],  # [N, 3 parts]
    group: wp.array[int],  # the group of the RMS of each node
    peak: wp.array2d[float],  # [G, parts]: largest magnitude of each part in the group
    # in/out
    scaled_squares: wp.array2d[float],  # [G, parts], zero on entry
):
    """Sum of the squares of each part of the gradient per group, after the division by the peak of the group."""
    i = wp.tid()
    g = group[i]
    for part in range(peak.shape[1]):
        divisor = peak[g, part]
        if not divisor > 0.0:
            divisor = 1.0
        value = read3(gradient, i, 3 * part)
        x = value[0] / divisor
        y = value[1] / divisor
        z = value[2] / divisor
        wp.atomic_add(scaled_squares, g, part, x * x + y * y + z * z)


# ------------------------------------------------------------------------------------------------ NeDO rigid
@wp.kernel
def clamp_log_scale(
    lower: wp.array2d[float],
    upper: wp.array2d[float],
    # in/out
    log_scale: wp.array2d[float],  # [G, S]
):
    """Bring a step scale that the last step left outside its carry bounds back to the nearer bound."""
    g = wp.tid()
    for s in range(log_scale.shape[1]):
        value = log_scale[g, s]
        if value < lower[g, s]:
            value = lower[g, s]
        if value > upper[g, s]:
            value = upper[g, s]
        log_scale[g, s] = value


@wp.kernel
def transport_rigid_history(
    body_q: wp.array[wp.transform],
    # in/out
    rotation: wp.array[wp.quat],  # body rotation in whose frame the stored vectors are
    last_gradient: wp.array2d[float],  # [B, 6]
    last_update: wp.array2d[float],  # [B, 6]
    older: wp.array2d[float],  # [B, 12 (history_window - 1)]
):
    """Express every stored vector in the body frame of ``body_q``; it was in that of ``rotation``. A stored vector
    is fixed in the world, so the frame of a body that turned sees it turned back."""
    b = wp.tid()
    q = wp.transform_get_rotation(body_q[b])
    relative = relative_rotation(q, rotation[b])
    for column in range(0, 6, 3):
        write3(last_gradient, b, column, rotate(relative, read3(last_gradient, b, column)))
        write3(last_update, b, column, rotate(relative, read3(last_update, b, column)))
    for column in range(0, older.shape[1], 3):
        write3(older, b, column, rotate(relative, read3(older, b, column)))
    rotation[b] = q


@wp.kernel
def evaluate_rigid_gradient(
    rotation: wp.array[wp.quat],
    body_forces: wp.array[wp.vec3],
    body_torques: wp.array[wp.vec3],
    free: wp.array[wp.bool],
    body_object: wp.array[int],
    # outputs
    gradient: wp.array2d[float],  # [B, 6]: +gradient with respect to a body-frame step; zero on a kinematic body
    peak: wp.array2d[float],  # [O, 2], zero on entry
):
    """The gradient of each body in its own frame, and its largest force and torque per object."""
    b = wp.tid()
    translation = wp.vec3(0.0)
    turn = wp.vec3(0.0)
    if free[b]:
        translation = -rotate_inverse(rotation[b], body_forces[b])
        turn = -rotate_inverse(rotation[b], body_torques[b])
    write3(gradient, b, 0, translation)
    write3(gradient, b, 3, turn)
    if peak:
        wp.atomic_max(peak, body_object[b], 0, largest_magnitude(translation))
        wp.atomic_max(peak, body_object[b], 1, largest_magnitude(turn))


@wp.func
def write_rigid_vectors(
    b: int,
    gradient: wp.array2d[float],
    last_gradient: wp.array2d[float],
    last_update: wp.array2d[float],
    older: wp.array2d[float],
    rms_translation: float,
    rms_rotation: float,
    features: wp.array2d[float],
):
    for c in range(6):
        rms = rms_translation
        if c >= 3:
            rms = rms_rotation
        features[b, c] = soft_clip(gradient[b, c] / rms)
        features[b, 6 + c] = soft_clip(last_gradient[b, c] / rms)
        features[b, 12 + c] = soft_clip(last_update[b, c])
        for start in range(0, older.shape[1], 12):
            features[b, 18 + start + c] = soft_clip(older[b, start + c] / rms)
            features[b, 24 + start + c] = soft_clip(older[b, start + 6 + c])


@wp.kernel
def evaluate_rigid_features(
    gradient: wp.array2d[float],
    last_gradient: wp.array2d[float],
    last_update: wp.array2d[float],
    older: wp.array2d[float],
    free: wp.array[wp.bool],
    body_object: wp.array[int],
    peak: wp.array2d[float],
    scaled_squares: wp.array2d[float],
    object_free_count: wp.array[float],
    # output
    features: wp.array2d[float],  # [B, 6 + 12 history_window]
):
    """Node inputs of NeDO rigid: the gradient, then the (gradient, direction) pairs of the last ``history_window``
    iterations, newest first. Every gradient is divided by the RMS of the current gradient of its object and part;
    a stored direction has no unit, so nothing divides it. Every value is soft-clipped; a kinematic body gets
    zeros."""
    b = wp.tid()
    if not free[b]:
        for column in range(features.shape[1]):
            features[b, column] = 0.0
        return
    o = body_object[b]
    count = object_free_count[o]
    rms_translation = object_rms(peak[o, 0], scaled_squares[o, 0], count)
    rms_rotation = object_rms(peak[o, 1], scaled_squares[o, 1], count)
    write_rigid_vectors(b, gradient, last_gradient, last_update, older, rms_translation, rms_rotation, features)


@wp.func
def softened_ring_rms(
    gradient: wp.array2d[float], sources: wp.array[int], begin: int, end: int, column: int, threshold: float
) -> float:
    # Scale before squaring. A stiff contact can exceed sqrt(float max).
    peak = float(0.0)
    for i in range(begin, end):
        peak = wp.max(peak, largest_magnitude(read3(gradient, sources[i], column)))
    if peak == 0.0:
        return threshold
    squares = float(0.0)
    for i in range(begin, end):
        scaled = read3(gradient, sources[i], column) / peak
        squares += wp.dot(scaled, scaled)
    rms = peak * wp.sqrt(squares / (3.0 * float(end - begin)))
    high = wp.max(rms, threshold)
    ratio = wp.min(rms, threshold) / high
    return high * wp.sqrt(1.0 + ratio * ratio)


@wp.kernel
def evaluate_local_rigid_features(
    gradient: wp.array2d[float],
    last_gradient: wp.array2d[float],
    last_update: wp.array2d[float],
    older: wp.array2d[float],
    free: wp.array[wp.bool],
    offsets: wp.array[int],
    sources: wp.array[int],
    log_scale: wp.array2d[float],
    features: wp.array2d[float],
):
    """Use the same softened denominators for current and past gradients and log magnitude inputs."""
    b = wp.tid()
    if not free[b]:
        for column in range(features.shape[1]):
            features[b, column] = 0.0
        return
    begin = offsets[b]
    end = offsets[b + 1]
    force = softened_ring_rms(gradient, sources, begin, end, 0, 1.0e-3)
    torque = softened_ring_rms(gradient, sources, begin, end, 3, 1.0e-4)
    write_rigid_vectors(b, gradient, last_gradient, last_update, older, force, torque, features)
    tail = features.shape[1] - 4
    features[b, tail] = soft_clip(wp.log10(force))
    features[b, tail + 1] = soft_clip(wp.log10(torque))
    features[b, tail + 2] = log_scale[b, 0]
    features[b, tail + 3] = log_scale[b, 1]


@wp.kernel
def evaluate_rigid_update(
    rotation: wp.array[wp.quat],
    free: wp.array[wp.bool],
    group: wp.array[int],
    network_direction: wp.array2d[float],  # [B, 6]
    new_log_scale: wp.array2d[float],  # [G, 2]: translation [m], rotation [rad]
    # outputs
    direction: wp.array2d[float],  # [B, 6]: the direction of the network, zero on a kinematic body
    proposed: wp.array2d[float],  # [B, 6]: the step in the world frame
):
    """The step of each body: its direction times the two step scales of its group, turned into the world frame."""
    b = wp.tid()
    translation = wp.vec3(0.0)
    turn = wp.vec3(0.0)
    if free[b]:
        translation = read3(network_direction, b, 0)
        turn = read3(network_direction, b, 3)
    write3(direction, b, 0, translation)
    write3(direction, b, 3, turn)
    g = group[b]
    write3(proposed, b, 0, rotate(rotation[b], wp.exp(new_log_scale[g, 0]) * translation))
    write3(proposed, b, 3, rotate(rotation[b], wp.exp(new_log_scale[g, 1]) * turn))


@wp.kernel
def evaluate_applied_direction(
    applied: wp.array2d[float],  # [B, 6]: the update that the solver applied, world frame
    proposed: wp.array2d[float],
    rotation: wp.array[wp.quat],
    group: wp.array[int],
    new_log_scale: wp.array2d[float],
    # in/out
    direction: wp.array2d[float],
):
    """The direction of the applied update. A body whose update the solver applied unchanged keeps the exact
    direction of the network. Where the solver changed the update, the direction is the applied step in the body
    frame divided by the step scale."""
    b = wp.tid()
    changed = int(0)
    for c in range(6):
        if applied[b, c] != proposed[b, c]:
            changed = 1
    if changed == 0:
        return
    g = group[b]
    for part in range(2):
        scale = wp.exp(new_log_scale[g, part])
        step = rotate_inverse(rotation[b], read3(applied, b, 3 * part))
        write3(direction, b, 3 * part, wp.vec3(step[0] / scale, step[1] / scale, step[2] / scale))


# ------------------------------------------------------------------------------------------- NeDO deformable
@wp.func
def to_local(frame: wp.mat33, v: wp.vec3) -> wp.vec3:
    """``F^T v``: a world vector in the local frame ``F`` (columns: two tangents, normal)."""
    return wp.vec3(
        frame[0, 0] * v[0] + frame[1, 0] * v[1] + frame[2, 0] * v[2],
        frame[0, 1] * v[0] + frame[1, 1] * v[1] + frame[2, 1] * v[2],
        frame[0, 2] * v[0] + frame[1, 2] * v[1] + frame[2, 2] * v[2],
    )


@wp.kernel
def particle_ring_gradient(forces: wp.array[wp.vec3], free: wp.array[wp.bool], gradient: wp.array2d[float]):
    i = wp.tid()
    value = wp.vec3(0.0)
    if free[i]:
        value = -forces[i]
    write3(gradient, i, 0, value)


@wp.func
def ring_denominator(
    i: int, gradient: wp.array2d[float], source: wp.array[int], row_ptr: wp.array[int], free: wp.array[wp.bool]
):
    # Closed one-ring of free XYZ coordinates. Scale before squaring and apply the G12 soft floor.
    peak = float(0.001)
    count = int(0)
    for k in range(row_ptr[i], row_ptr[i + 1]):
        j = source[k]
        if free[j]:
            peak = wp.max(peak, largest_magnitude(read3(gradient, j, 0)))
            count += 1
    total = float(0.0)
    for k in range(row_ptr[i], row_ptr[i + 1]):
        v = read3(gradient, source[k], 0) / peak
        total += wp.dot(v, v)
    floor = 0.001 / peak
    return peak * wp.sqrt(total / float(3 * wp.max(1, count)) + floor * floor)


@wp.kernel
def evaluate_particle_features(
    gradient: wp.array2d[float],
    last_gradient: wp.array2d[float],
    last_update: wp.array2d[float],
    older: wp.array2d[float],  # [P, 6 (history_window - 1)]: the pairs before the last pair, newest first
    frames: wp.array[wp.mat33],
    log_scale: wp.array2d[float],  # [P, 1]
    source: wp.array[int],
    row_ptr: wp.array[int],
    free: wp.array[wp.bool],
    # output
    features: wp.array2d[float],  # [P, 23]
):
    """Normalize gradients over the closed one-ring and updates by the vertex's previous step scale.
    Append the clipped log magnitude and the unmodified previous log step scale."""
    p = wp.tid()
    rms = ring_denominator(p, gradient, source, row_ptr, free)
    scale = wp.max(wp.exp(log_scale[p, 0]), 1.17549435e-38)
    frame = frames[p]
    current = read3(gradient, p, 0)
    last = read3(last_gradient, p, 0)
    first = to_local(frame, wp.vec3(current[0] / rms, current[1] / rms, current[2] / rms))
    second = to_local(frame, wp.vec3(last[0] / rms, last[1] / rms, last[2] / rms))
    third = to_local(frame, read3(last_update, p, 0))
    for c in range(3):
        features[p, c] = soft_clip(first[c])
        features[p, 3 + c] = soft_clip(second[c])
        features[p, 6 + c] = soft_clip(third[c] / scale)
    width = older.shape[1]
    for start in range(0, width, 6):
        old = read3(older, p, start)
        old_gradient = to_local(frame, wp.vec3(old[0] / rms, old[1] / rms, old[2] / rms))
        old_update = to_local(frame, read3(older, p, start + 3))
        for c in range(3):
            features[p, 9 + start + c] = soft_clip(old_gradient[c])
            features[p, 12 + start + c] = soft_clip(old_update[c] / scale)
    features[p, 9 + width] = soft_clip(wp.log10(rms))
    features[p, 10 + width] = log_scale[p, 0]


@wp.kernel
def evaluate_particle_update(
    network_direction: wp.array2d[float],  # [P, 3]
    new_log_scale: wp.array2d[float],  # [P, 1]
    frames: wp.array[wp.mat33],
    free: wp.array[wp.bool],
    # output
    proposed: wp.array2d[float],  # [P, 3]: the step in the world frame, zero on a kinematic particle
):
    """The step of each particle: its direction times its own step scale, turned into the world frame."""
    p = wp.tid()
    if not free[p]:
        write3(proposed, p, 0, wp.vec3(0.0))
        return
    scale = wp.exp(new_log_scale[p, 0])
    step = wp.vec3(scale * network_direction[p, 0], scale * network_direction[p, 1], scale * network_direction[p, 2])
    frame = frames[p]
    write3(
        proposed,
        p,
        0,
        wp.vec3(
            frame[0, 0] * step[0] + frame[0, 1] * step[1] + frame[0, 2] * step[2],
            frame[1, 0] * step[0] + frame[1, 1] * step[1] + frame[1, 2] * step[2],
            frame[2, 0] * step[0] + frame[2, 1] * step[1] + frame[2, 2] * step[2],
        ),
    )


@wp.kernel
def mask_kinematic_update(
    applied: wp.array2d[float],  # [P, 3]
    free: wp.array[wp.bool],
    # output
    update: wp.array2d[float],
):
    """The applied update with zeros on the kinematic particles."""
    p = wp.tid()
    for c in range(applied.shape[1]):
        if free[p]:
            update[p, c] = applied[p, c]
        else:
            update[p, c] = 0.0


# --------------------------------------------------------------------------------------------------- history
@wp.kernel
def start_history_check(
    new_log_scale: wp.array2d[float],  # [G, S]
    # output
    group_flag: wp.array[int],
):
    """Flag each group whose new step scale is not finite; clear the flag of every other group."""
    g = wp.tid()
    flag = int(0)
    for s in range(new_log_scale.shape[1]):
        if not wp.isfinite(new_log_scale[g, s]):
            flag = 1
    group_flag[g] = flag


@wp.kernel
def flag_history_not_finite(
    gradient: wp.array2d[float],
    update: wp.array2d[float],
    proposed: wp.array2d[float],
    group: wp.array[int],
    # in/out
    group_flag: wp.array[int],
):
    """Flag the group of each node with a value that is not finite. ``proposed`` is the update the optimizer
    returned: the solver zeroes its rows that are not finite, so the applied ``update`` no longer shows them."""
    i = wp.tid()
    for c in range(gradient.shape[1]):
        if not (wp.isfinite(gradient[i, c]) and wp.isfinite(update[i, c]) and wp.isfinite(proposed[i, c])):
            group_flag[group[i]] = 1  # every thread of a group writes the same value


@wp.kernel
def store_history(
    gradient: wp.array2d[float],
    update: wp.array2d[float],
    group: wp.array[int],
    group_flag: wp.array[int],
    # in/out
    last_gradient: wp.array2d[float],  # [N, V]
    last_update: wp.array2d[float],  # [N, V]
    older: wp.array2d[float],  # [N, 2 V (history_window - 1)]: the pairs before the last pair, newest first
):
    """Store the (gradient, update) pair of this iteration; a node of a flagged group gets the start history."""
    i = wp.tid()
    vector = gradient.shape[1]
    width = older.shape[1]
    if group_flag[group[i]] != 0:
        for c in range(vector):
            last_gradient[i, c] = 0.0
            last_update[i, c] = 0.0
        for c in range(width):
            older[i, c] = 0.0
        return
    if width > 0:
        # the last pair moves in, the oldest pair drops out
        for back in range(width - 2 * vector):
            c = width - 1 - back
            older[i, c] = older[i, c - 2 * vector]
        for c in range(vector):
            older[i, c] = last_gradient[i, c]
            older[i, vector + c] = last_update[i, c]
    for c in range(vector):
        last_gradient[i, c] = gradient[i, c]
        last_update[i, c] = update[i, c]


@wp.kernel
def store_log_scale(
    new_log_scale: wp.array2d[float],
    initial_log_scale: wp.array2d[float],
    group_flag: wp.array[int],
    # output
    log_scale: wp.array2d[float],  # [G, S]
):
    """Take the new step scale of each group; a flagged group gets its start scale."""
    g = wp.tid()
    for s in range(log_scale.shape[1]):
        if group_flag[g] != 0:
            log_scale[g, s] = initial_log_scale[g, s]
        else:
            log_scale[g, s] = new_log_scale[g, s]


# ----------------------------------------------------------------------------------------------------- reset
@wp.kernel
def flag_groups_of_worlds(
    world_mask: wp.array[wp.bool],  # [world_count + 1], Newton's global world last
    node_world: wp.array[int],  # -1 is Newton's global world
    group: wp.array[int],
    # in/out
    group_flag: wp.array[int],  # zero on entry
):
    """Flag the group of each node in a masked world."""
    i = wp.tid()
    last = world_mask.shape[0] - 1
    slot = node_world[i]
    if slot < 0 or slot > last:
        slot = last
    if world_mask[slot]:
        group_flag[group[i]] = 1  # every thread of a group writes the same value


@wp.kernel
def reset_history(
    group: wp.array[int],
    group_flag: wp.array[int],
    # in/out
    last_gradient: wp.array2d[float],
    last_update: wp.array2d[float],
    older: wp.array2d[float],
):
    """Clear the stored vectors of each node of a flagged group."""
    i = wp.tid()
    if group_flag[group[i]] == 0:
        return
    for c in range(last_gradient.shape[1]):
        last_gradient[i, c] = 0.0
        last_update[i, c] = 0.0
    for c in range(older.shape[1]):
        older[i, c] = 0.0


@wp.kernel
def reset_log_scale(
    initial_log_scale: wp.array2d[float],
    group_flag: wp.array[int],
    # in/out
    log_scale: wp.array2d[float],
):
    """Give each flagged group its start step scale."""
    g = wp.tid()
    if group_flag[g] == 0:
        return
    for s in range(log_scale.shape[1]):
        log_scale[g, s] = initial_log_scale[g, s]
