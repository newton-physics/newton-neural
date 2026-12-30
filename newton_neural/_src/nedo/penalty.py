# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fixed joint penalties for versions of Newton that only offer compliant ALM.

Adapted from Newton 1.8 rigid_vbd_kernels.evaluate_joint_force_hessian with soft rows,
fixed material stiffness and zero multipliers. Newton still supplies the joint geometry,
Jacobians, rod forces and mapping from axis forces to body wrenches.
"""

from __future__ import annotations

import warp as wp
from newton import JointType

from .vbd_access import rigid

wp.set_module_options({"enable_backward": False})


@wp.func
def joint_penalty_force(
    b: int,
    j: int,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_q_rest: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_rod_rest_kb_local: wp.array[wp.vec3],
    joint_rod_rest_twist: wp.array[float],
    joint_qd_start: wp.array[int],
    joint_target_q_start: wp.array[int],
    joint_constraint_start: wp.array[int],
    joint_material_k: wp.array[float],
    joint_penalty_kd: wp.array[float],
    joint_sigma_start: wp.array[wp.vec3],
    joint_C_fric: wp.array[wp.vec3],
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_target_q: wp.array[float],
    joint_target_qd: wp.array[float],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_limit_ke: wp.array[float],
    joint_limit_kd: wp.array[float],
    joint_dof_dim: wp.array2d[int],
    joint_rest_angle: wp.array[float],
    joint_angle_prev: wp.array[float],
    dt: float,
):
    """Return the force and torque on body b from joint j, both in world space."""
    jt = joint_type[j]
    zero = wp.vec3(0.0)
    if not joint_enabled[j] or jt == JointType.FREE or jt == JointType.DISTANCE:
        return zero, zero

    p = joint_parent[j]
    c = joint_child[j]
    is_parent = b == p
    parent = wp.transform_identity()
    prev_parent = wp.transform_identity()
    rest_parent = wp.transform_identity()
    parent_com = zero
    if p >= 0:
        parent = body_q[p]
        prev_parent = body_q_prev[p]
        rest_parent = body_q_rest[p]
        parent_com = body_com[p]
    xp = parent * joint_X_p[j]
    xc = body_q[c] * joint_X_c[j]
    xp_prev = prev_parent * joint_X_p[j]
    xc_prev = body_q_prev[c] * joint_X_c[j]
    qp = wp.transform_get_rotation(xp)
    qc = wp.transform_get_rotation(xc)
    qp_prev = wp.transform_get_rotation(xp_prev)
    qc_prev = wp.transform_get_rotation(xc_prev)
    row = joint_constraint_start[j]
    k = joint_material_k
    d = joint_penalty_kd
    force = zero
    torque = zero
    if jt == JointType.ROD:
        stretch = row
        shear = row + 1
        bend = row + 2
        twist = row + 3
        angular_damping = d[bend] > 0.0 or d[twist] > 0.0
        if k[bend] > 0.0 or k[twist] > 0.0 or angular_damping:
            mask = wp.vec3(float(k[bend] > 0.0), float(k[bend] > 0.0), float(k[twist] > 0.0))
            torque, _haa, _kappa, _jac = rigid.evaluate_rod_bend_twist_force_hessian_z(
                qp,
                qc,
                joint_rod_rest_kb_local[j],
                joint_rod_rest_twist[j],
                qp_prev,
                qc_prev,
                is_parent,
                wp.vec3(k[bend], k[bend], k[twist]),
                zero,
                wp.cw_mul(mask, joint_sigma_start[j]),
                wp.cw_mul(mask, joint_C_fric[j]),
                zero,
                wp.vec3(d[bend], d[bend], d[twist]),
                angular_damping,
                dt,
            )
        linear_damping = d[stretch] > 0.0 or d[shear] > 0.0
        if k[stretch] > 0.0 or k[shear] > 0.0 or linear_damping:
            force, moment, _ll, _al, _aa = rigid.evaluate_rod_stretch_shear_force_hessian(
                xp,
                xc,
                xp_prev,
                xc_prev,
                parent,
                body_q[c],
                parent_com,
                body_com[c],
                is_parent,
                wp.vec3(k[shear], k[shear], k[stretch]),
                zero,
                zero,
                wp.vec3(d[shear], d[shear], d[stretch]),
                linear_damping,
                dt,
            )
            torque = torque + moment
        return force, torque

    start = joint_qd_start[j]
    linear = joint_dof_dim[j, 0]
    angular = joint_dof_dim[j, 1]
    pl, pa = rigid.build_joint_projectors(jt, joint_axis, start, linear, angular, qp)
    arm = wp.transform_get_translation(xc) - wp.transform_point(body_q[c], body_com[c])
    if is_parent:
        arm = wp.transform_get_translation(xp) - wp.transform_point(parent, parent_com)
    delta = wp.transform_get_translation(xc) - wp.transform_get_translation(xp)
    prev = wp.transform_get_translation(xc_prev) - wp.transform_get_translation(xp_prev)
    rate = (delta - prev) * (1.0 / dt)
    if linear < 3 and k[row] > 0.0:
        force = k[row] * (pl * delta)
        if d[row] > 0.0:
            force = force + d[row] * (pl * rate)
        if not is_parent:
            force = -force
        torque = wp.cross(arm, force)
    if jt == JointType.BALL:
        return force, torque

    kappa, jac = rigid.compute_joint_kappa_and_jacobian(
        joint_axis,
        start + linear,
        angular,
        qp,
        qc,
        wp.transform_get_rotation(rest_parent * joint_X_p[j]),
        wp.transform_get_rotation(body_q_rest[c] * joint_X_c[j]),
    )
    spin = rigid.compute_kappa_dot(jac, rigid.quat_velocity(qp, qp_prev, dt), rigid.quat_velocity(qc, qc_prev, dt))
    if angular < 3 and k[row + 1] > 0.0:
        local = k[row + 1] * (pa * kappa)
        if d[row + 1] > 0.0:
            local = local + d[row + 1] * (pa * spin)
        moment = jac * local
        torque = torque + moment if is_parent else torque - moment

    # A violated limit replaces the drive. Inside the limits the drive target is clamped.
    for offset in range(linear + angular):
        dof = start + offset
        ke = joint_target_ke[dof]
        kd = joint_target_kd[dof]
        lower = joint_limit_lower[dof]
        upper = joint_limit_upper[dof]
        limited = rigid._limit_row_exists(joint_limit_ke[dof], lower, upper)
        if not limited and not rigid._drive_row_applies_force(ke, kd):
            continue
        axis = wp.normalize(joint_axis[dof])
        if offset < linear:
            axis = wp.normalize(wp.quat_rotate(qp, joint_axis[dof]))
            q = wp.dot(delta, axis)
            speed = wp.dot(rate, axis)
        else:
            q = wp.dot(kappa, axis) + joint_rest_angle[dof]
            if angular == 1:
                q = rigid._unwrap_hinge_angle(q, joint_angle_prev[dof])
            speed = wp.dot(spin, axis)
        target = joint_target_q[joint_target_q_start[j] + offset]
        target_speed = joint_target_qd[dof]
        if limited:
            target = wp.clamp(target, lower, upper)
            if q < lower or q > upper:
                target = wp.clamp(q, lower, upper)
                target_speed = 0.0
                ke = joint_limit_ke[dof]
                kd = joint_limit_kd[dof]
        strength = ke + kd * (1.0 / dt)
        if strength > 0.0:
            load = ke * (q - target) + kd * (speed - target_speed)
            if offset < linear:
                f, tau, _hll, _hal, _haa_drive = rigid.apply_linear_drive_limit_force(
                    axis, arm, is_parent, load, strength
                )
                force = force + f
                torque = torque + tau
            else:
                tau, _haa_ang = rigid.apply_angular_drive_limit_torque(axis, jac, is_parent, load, strength)
                torque = torque + tau
    return force, torque
