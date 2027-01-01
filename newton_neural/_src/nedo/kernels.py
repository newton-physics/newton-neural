# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Warp kernels of NeDO: the force pass without a solve, the start of the iterate, and the contact wrenches.

Every force kernel launches over its own elements (particles, triangles, bending edges, tets, springs, bodies,
joints, attachments, contacts) and adds to the nodes with atomic adds. The element forces are the functions of
Newton's VBD solver with their Hessians dropped, reached through :mod:`.vbd_access`. No kernel loops over the
elements of a node, so the pass needs no adjacency table and no colouring.
"""

from __future__ import annotations

import warp as wp
from newton import ParticleFlags

from .optimizer_kernels import relative_rotation
from .penalty import joint_penalty_force
from .vbd_access import (
    HAS_VBD_PENALTY,
    NUM_THREADS_PER_COLLISION_PRIMITIVE,
    SoftContactFilterData,
    TriMeshCollisionInfo,
    average_contact_material,
    compute_projected_isotropic_friction,
    contact_surface_point,
    contact_surface_separation,
    damp_collision,
    evaluate_dihedral_angle_based_bending_force_hessian,
    evaluate_joint_force_hessian,
    evaluate_neo_hookean_membrane_force_hessian,
    evaluate_spring_force_and_hessian_both_vertices,
    evaluate_volumetric_neo_hookean_force_and_hessian,
    get_edge_colliding_edges_count,
    get_vertex_colliding_triangles_count,
    integrate_rigid_body,
    rigid,
    soft_contact_force_enabled,
    triangle_closest_point,
)

wp.set_module_options({"enable_backward": False})

_SMALL_ANGLE = 1.0e-7
KINEMATIC = int(getattr(ParticleFlags, "KINEMATIC", 0))
_MOVABLE_MASK = int(ParticleFlags.ACTIVE) | KINEMATIC


@wp.func
def particle_is_dynamic(flags: int):
    return flags & _MOVABLE_MASK == int(ParticleFlags.ACTIVE)


# ------------------------------------------------------------------------------------------------- particles
@wp.kernel
def evaluate_particle_inertia_force(
    dt: float,
    pos: wp.array[wp.vec3],
    mass: wp.array[float],
    inertia: wp.array[wp.vec3],
    particle_flags: wp.array[wp.int32],
    # output
    particle_forces: wp.array[wp.vec3],
):
    """``f = m (y - x) / dt^2`` (the inertia line of ``solve_elasticity``); overwrites, 0 on kinematic rows."""
    p = wp.tid()
    if not particle_is_dynamic(particle_flags[p]) or mass[p] == 0.0:
        particle_forces[p] = wp.vec3(0.0)
        return
    particle_forces[p] = mass[p] * (inertia[p] - pos[p]) / (dt * dt)


@wp.kernel
def accumulate_triangle_force(
    dt: float,
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    tri_poses: wp.array[wp.mat22],
    tri_materials: wp.array2d[float],
    tri_areas: wp.array[float],
    # output
    particle_forces: wp.array[wp.vec3],
):
    """Membrane force of one triangle on its three vertices; one thread per triangle."""
    t = wp.tid()
    if not (tri_materials[t, 0] > 0.0 or tri_materials[t, 1] > 0.0):
        return
    for v_order in range(3):
        f, _h = evaluate_neo_hookean_membrane_force_hessian(
            t,
            v_order,
            pos,
            pos_prev,
            tri_indices,
            tri_poses[t],
            tri_areas[t],
            tri_materials[t, 0],
            tri_materials[t, 1],
            tri_materials[t, 2],
            dt,
        )
        wp.atomic_add(particle_forces, tri_indices[t, v_order], f)


@wp.kernel
def accumulate_bending_force(
    dt: float,
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    edge_indices: wp.array2d[wp.int32],
    edge_rest_angles: wp.array[float],
    edge_rest_length: wp.array[float],
    edge_bending_properties: wp.array2d[float],
    # output
    particle_forces: wp.array[wp.vec3],
):
    """Dihedral bending force of one edge on its four vertices; one thread per bending edge."""
    e = wp.tid()
    if not edge_bending_properties[e, 0] > 0.0:
        return
    if edge_indices[e, 0] == -1 or edge_indices[e, 1] == -1:
        return
    for v_order in range(4):
        f, _h = evaluate_dihedral_angle_based_bending_force_hessian(
            e,
            v_order,
            pos,
            pos_prev,
            edge_indices,
            edge_rest_angles,
            edge_rest_length,
            edge_bending_properties[e, 0],
            edge_bending_properties[e, 1],
            dt,
        )
        wp.atomic_add(particle_forces, edge_indices[e, v_order], f)


@wp.kernel
def accumulate_tet_force(
    dt: float,
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    tet_indices: wp.array2d[wp.int32],
    tet_poses: wp.array[wp.mat33],
    tet_materials: wp.array2d[float],
    # output
    particle_forces: wp.array[wp.vec3],
):
    """Stable Neo-Hookean force of one tet on its four vertices; one thread per tet."""
    t = wp.tid()
    if not (tet_materials[t, 0] > 0.0 or tet_materials[t, 1] > 0.0):
        return
    for v_order in range(4):
        f, _h = evaluate_volumetric_neo_hookean_force_and_hessian(
            t,
            v_order,
            pos_prev,
            pos,
            tet_indices,
            tet_poses[t],
            tet_materials[t, 0],
            tet_materials[t, 1],
            tet_materials[t, 2],
            dt,
        )
        wp.atomic_add(particle_forces, tet_indices[t, v_order], f)


@wp.kernel
def accumulate_spring_force(
    dt: float,
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    spring_indices: wp.array[int],
    spring_rest_length: wp.array[float],
    spring_stiffness: wp.array[float],
    spring_damping: wp.array[float],
    # output
    particle_forces: wp.array[wp.vec3],
):
    """Spring force on both vertices; one thread per spring."""
    s = wp.tid()
    _e0, _e1, force_v0, force_v1, _h = evaluate_spring_force_and_hessian_both_vertices(
        s, dt, pos, pos_prev, spring_indices, spring_rest_length, spring_stiffness, spring_damping
    )
    wp.atomic_add(particle_forces, spring_indices[s * 2], force_v0)
    wp.atomic_add(particle_forces, spring_indices[s * 2 + 1], force_v1)


# ---------------------------------------------------------------------------------------------------- bodies
@wp.kernel
def evaluate_body_inertia_force(
    dt: float,
    body_q: wp.array[wp.transform],
    body_inertia_q: wp.array[wp.transform],
    body_mass: wp.array[float],
    body_inv_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    body_com: wp.array[wp.vec3],
    # outputs
    body_forces: wp.array[wp.vec3],
    body_torques: wp.array[wp.vec3],
):
    """World force and torque about the centre of mass from the NeDO inertial energy. Zero on kinematic rows."""
    b = wp.tid()
    if body_inv_mass[b] == 0.0:
        body_forces[b] = wp.vec3(0.0)
        body_torques[b] = wp.vec3(0.0)
        return
    inv_dt2 = 1.0 / (dt * dt)
    pos = wp.transform_get_translation(body_q[b])
    rot = wp.transform_get_rotation(body_q[b])
    pos_star = wp.transform_get_translation(body_inertia_q[b])
    rot_star = wp.transform_get_rotation(body_inertia_q[b])
    com = pos + wp.quat_rotate(rot, body_com[b])
    com_star = pos_star + wp.quat_rotate(rot_star, body_com[b])
    body_forces[b] = (com_star - com) * (body_mass[b] * inv_dt2)
    axis, angle = wp.quat_to_axis_angle(relative_rotation(rot, rot_star))
    theta = axis * angle
    # Differentiate log(R^T R_star). Apply the inverse transpose of the SO(3) left Jacobian to I theta.
    # The series avoids cancellation in 1 - (angle / 2) cot(angle / 2) near zero.
    coefficient = 1.0 / 12.0 + angle * angle / 720.0
    if angle > 0.1:
        half = 0.5 * angle
        coefficient = (1.0 - half / wp.tan(half)) / (angle * angle)
    inertia_theta = body_inertia[b] * theta
    turn = wp.cross(theta, inertia_theta)
    tau_body = (inertia_theta + 0.5 * turn + coefficient * wp.cross(theta, turn)) * inv_dt2
    body_torques[b] = wp.quat_rotate(rot, tau_body)


@wp.kernel
def accumulate_joint_force(
    dt: float,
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
    joint_penalty_k: wp.array[float],
    joint_rho: wp.array[float],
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
    joint_drive_limit_support: wp.array[float],
    joint_zero_dof: wp.array[float],
    joint_zero_vec: wp.array[wp.vec3],
    joint_is_soft: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[int],
    joint_rest_angle: wp.array[float],
    joint_angle_prev: wp.array[float],
    # outputs
    body_forces: wp.array[wp.vec3],
    body_torques: wp.array[wp.vec3],
):
    """Plain penalty force of one joint on its parent and child on both; one thread per joint.

    On Newton 1.9 we supply the penalty terms removed from VBD. On 1.8
    ``evaluate_joint_force_hessian`` runs in its legacy branch with every row soft (``joint_is_soft`` is all 0), the
    fixed stiffness ``joint_penalty_k`` and zero multipliers; it then returns ``k P C`` and zeroes the stabilisation
    itself.
    """
    j = wp.tid()
    for side in range(2):
        b = joint_child[j]
        if side == 1:
            b = joint_parent[j]
        if b < 0:
            continue
        if wp.static(HAS_VBD_PENALTY):
            f, tau, _h_ll, _h_al, _h_aa = evaluate_joint_force_hessian(
                b,
                j,
                body_q,
                body_q_prev,
                body_q_rest,
                body_com,
                joint_type,
                joint_enabled,
                joint_parent,
                joint_child,
                joint_X_p,
                joint_X_c,
                joint_axis,
                joint_rod_rest_kb_local,
                joint_rod_rest_twist,
                joint_qd_start,
                joint_target_q_start,
                joint_constraint_start,
                joint_penalty_k,
                joint_rho,
                joint_material_k,
                joint_penalty_kd,
                joint_sigma_start,
                joint_C_fric,
                joint_target_ke,
                joint_target_kd,
                joint_target_q,
                joint_target_qd,
                joint_limit_lower,
                joint_limit_upper,
                joint_limit_ke,
                joint_limit_kd,
                joint_drive_limit_support,
                joint_zero_dof,  # drive multiplier
                joint_zero_dof,  # limit multiplier
                joint_zero_vec,  # lambda_lin
                joint_zero_vec,  # lambda_ang
                joint_zero_vec,  # C0_lin
                joint_zero_vec,  # C0_ang
                joint_is_soft,
                0.0,  # stabilisation alpha
                0,  # legacy branch: not compliant ALM
                joint_dof_dim,
                joint_rest_angle,
                joint_angle_prev,
                dt,
            )
        else:
            f, tau = joint_penalty_force(
                b,
                j,
                body_q,
                body_q_prev,
                body_q_rest,
                body_com,
                joint_type,
                joint_enabled,
                joint_parent,
                joint_child,
                joint_X_p,
                joint_X_c,
                joint_axis,
                joint_rod_rest_kb_local,
                joint_rod_rest_twist,
                joint_qd_start,
                joint_target_q_start,
                joint_constraint_start,
                joint_material_k,
                joint_penalty_kd,
                joint_sigma_start,
                joint_C_fric,
                joint_target_ke,
                joint_target_kd,
                joint_target_q,
                joint_target_qd,
                joint_limit_lower,
                joint_limit_upper,
                joint_limit_ke,
                joint_limit_kd,
                joint_dof_dim,
                joint_rest_angle,
                joint_angle_prev,
                dt,
            )
        wp.atomic_add(body_forces, b, f)
        wp.atomic_add(body_torques, b, tau)


@wp.func
def distance_beyond_range(length: float, lower: float, upper: float) -> float:
    """Signed distance [m] of ``length`` beyond the range [``lower``, ``upper``]; zero inside the range.

    A negative limit is no limit on that side, as :meth:`newton.ModelBuilder.add_joint_distance` defines it.
    """
    nearest = length
    if upper >= 0.0:
        nearest = wp.min(nearest, upper)
    return length - wp.max(nearest, lower)


@wp.kernel
def accumulate_distance_joint_force(
    dt: float,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    distance_joints: wp.array[wp.int32],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_qd_start: wp.array[int],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    linear_ke: float,
    linear_kd: float,
    # outputs
    body_forces: wp.array[wp.vec3],
    body_torques: wp.array[wp.vec3],
):
    """Penalty force of one distance joint on its parent and child; one thread per distance joint.

    ``SolverVBD`` has no term for :attr:`newton.JointType.DISTANCE`. This is the term of the objective that NeDO
    rigid trained with: with ``c`` the distance of the two anchors beyond the range of the joint, the energy is
    ``linear_ke c^2 / 2`` and the damper is ``linear_kd (c - c at the step start)^2 / (2 dt)``. The force acts at
    the anchors along their connecting line. The rotations of the two bodies are free.
    """
    j = distance_joints[wp.tid()]
    if not joint_enabled[j]:
        return
    parent = joint_parent[j]
    child = joint_child[j]
    anchor_parent = wp.transform_get_translation(joint_X_p[j])
    anchor_parent_prev = anchor_parent
    if parent >= 0:
        anchor_parent = wp.transform_point(body_q[parent], anchor_parent_prev)
        anchor_parent_prev = wp.transform_point(body_q_prev[parent], anchor_parent_prev)
    anchor_child = wp.transform_point(body_q[child], wp.transform_get_translation(joint_X_c[j]))
    anchor_child_prev = wp.transform_point(body_q_prev[child], wp.transform_get_translation(joint_X_c[j]))

    lower = joint_limit_lower[joint_qd_start[j]]
    upper = joint_limit_upper[joint_qd_start[j]]
    offset = anchor_child - anchor_parent
    length = wp.sqrt(wp.dot(offset, offset) + 1.0e-24)
    beyond = distance_beyond_range(length, lower, upper)
    if beyond == 0.0:
        return  # inside the range the distance has no spring and no damper
    load = linear_ke * beyond
    if linear_kd > 0.0:
        offset_prev = anchor_child_prev - anchor_parent_prev
        length_prev = wp.sqrt(wp.dot(offset_prev, offset_prev) + 1.0e-24)
        load += linear_kd / dt * (beyond - distance_beyond_range(length_prev, lower, upper))
    force = load * offset / length  # on the parent; the child takes the opposite force

    if parent >= 0:
        wp.atomic_add(body_forces, parent, force)
        lever = anchor_parent - wp.transform_point(body_q[parent], body_com[parent])
        wp.atomic_add(body_torques, parent, wp.cross(lever, force))
    wp.atomic_add(body_forces, child, -force)
    lever = anchor_child - wp.transform_point(body_q[child], body_com[child])
    wp.atomic_add(body_torques, child, wp.cross(lever, -force))


@wp.kernel
def mask_kinematic_body_forces(
    body_inv_mass: wp.array[float],
    body_forces: wp.array[wp.vec3],
    body_torques: wp.array[wp.vec3],
):
    """Zero the force and torque of every kinematic body; one thread per body."""
    b = wp.tid()
    if body_inv_mass[b] == 0.0:
        body_forces[b] = wp.vec3(0.0)
        body_torques[b] = wp.vec3(0.0)


@wp.kernel
def mask_kinematic_particle_forces(
    mass: wp.array[float],
    particle_flags: wp.array[wp.int32],
    particle_forces: wp.array[wp.vec3],
):
    """Zero the force of every kinematic particle; one thread per particle."""
    p = wp.tid()
    if not particle_is_dynamic(particle_flags[p]) or mass[p] == 0.0:
        particle_forces[p] = wp.vec3(0.0)


@wp.kernel
def apply_body_update(
    body_update: wp.array2d[float],  # [B, 6]: translation of the centre of mass [m], rotation vector [rad], world frame
    body_com: wp.array[wp.vec3],
    # in/out
    body_q: wp.array[wp.transform],
):
    """The pose update of ``solve_rigid_body``; one thread per body."""
    b = wp.tid()
    dx = wp.vec3(body_update[b, 0], body_update[b, 1], body_update[b, 2])
    w = wp.vec3(body_update[b, 3], body_update[b, 4], body_update[b, 5])
    pos = wp.transform_get_translation(body_q[b])
    rot = wp.transform_get_rotation(body_q[b])
    com = pos + wp.quat_rotate(rot, body_com[b])
    angle = wp.length(w)
    dq = wp.quat(0.0, 0.0, 0.0, 1.0)
    if angle > _SMALL_ANGLE:
        dq = wp.quat_from_axis_angle(w / angle, angle)
    else:
        dq = wp.normalize(wp.quat(0.5 * w[0], 0.5 * w[1], 0.5 * w[2], 1.0))
    rot_new = wp.normalize(wp.mul(dq, rot))
    com_new = com + dx
    body_q[b] = wp.transform(com_new - wp.quat_rotate(rot_new, body_com[b]), rot_new)


@wp.kernel
def body_pose_change(
    body_q_before: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    # output
    applied: wp.array2d[float],
):
    """The pose change of one iteration as [translation of the centre of mass, rotation vector], world frame."""
    b = wp.tid()
    rot0 = wp.transform_get_rotation(body_q_before[b])
    rot1 = wp.transform_get_rotation(body_q[b])
    com0 = wp.transform_get_translation(body_q_before[b]) + wp.quat_rotate(rot0, body_com[b])
    com1 = wp.transform_get_translation(body_q[b]) + wp.quat_rotate(rot1, body_com[b])
    # Express the relative rotation in world coordinates. Pure translations keep exactly zero rotation.
    axis, angle = wp.quat_to_axis_angle(relative_rotation(rot0, rot1))
    w = wp.quat_rotate(rot0, axis * angle)
    d = com1 - com0
    applied[b, 0] = d[0]
    applied[b, 1] = d[1]
    applied[b, 2] = d[2]
    applied[b, 3] = w[0]
    applied[b, 4] = w[1]
    applied[b, 5] = w[2]


@wp.kernel
def filter_body_update(
    update: wp.array2d[float],  # [B, 6]: the update of the optimizer
    body_inv_mass: wp.array[float],
    # output
    body_update: wp.array2d[float],
):
    """The update that the solver applies: zero on a kinematic body and on a row that is not finite."""
    b = wp.tid()
    finite = int(1)
    for c in range(6):
        if not wp.isfinite(update[b, c]):
            finite = 0
    for c in range(6):
        if finite == 1 and body_inv_mass[b] > 0.0:
            body_update[b, c] = update[b, c]
        else:
            body_update[b, c] = 0.0


@wp.kernel
def keep_update_without_truncation(
    proposed: wp.array[wp.transform],
    final: wp.array[wp.transform],
    body_update: wp.array2d[float],
    # in/out
    applied: wp.array2d[float],  # [B, 6]: the pose change of the iteration
):
    """A body that the truncation did not shorten keeps its update bit for bit; the optimizer history then keeps the
    exact body-frame step."""
    b = wp.tid()
    # The second pass resets the plane factors. Neither pass records the motion budget in those factors.
    for i in range(7):
        if proposed[b][i] != final[b][i]:
            return
    for c in range(6):
        applied[b, c] = body_update[b, c]


@wp.kernel
def filter_particle_update(
    update: wp.array[wp.vec3],  # the update of the optimizer
    particle_flags: wp.array[wp.int32],
    particle_mass: wp.array[float],
    # output
    particle_update: wp.array[wp.vec3],
):
    """The update that the solver applies: zero on a kinematic particle and on a row that is not finite."""
    p = wp.tid()
    value = update[p]
    keep = particle_is_dynamic(particle_flags[p]) and particle_mass[p] > 0.0
    if keep and wp.isfinite(value[0]) and wp.isfinite(value[1]) and wp.isfinite(value[2]):
        particle_update[p] = value
    else:
        particle_update[p] = wp.vec3(0.0)


@wp.kernel
def apply_incremental_dat(
    reference: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    update: wp.array[wp.vec3],
    fractions: wp.array[float],
    radius: float,
    # outputs
    displacement: wp.array[wp.vec3],
    positions: wp.array[wp.vec3],
    applied: wp.array[wp.vec3],
):
    """Clip the accepted segment to the motion budget around the last detection.

    The division plane bounds motion from the current iterate. A radial projection
    of the end point could leave that segment and violate the plane. Instead find
    the exit of the segment from the sphere, using the stable quadratic root.
    """
    i = wp.tid()
    start = current[i]
    offset = start - reference[i]
    delta = fractions[i] * update[i]
    a = wp.dot(delta, delta)
    end = offset + delta
    if wp.dot(end, end) > radius * radius and a > 0.0:
        b = wp.dot(offset, delta)
        c = wp.min(0.0, wp.dot(offset, offset) - radius * radius)
        root = wp.sqrt(wp.max(0.0, b * b - a * c))
        t = (root - b) / a
        if b > 0.0:
            t = -c / (root + b)
        delta = wp.clamp(t, 0.0, 1.0) * delta
    accepted = start + delta
    positions[i] = accepted
    displacement[i] = accepted - reference[i]
    applied[i] = accepted - start


@wp.kernel
def add_particle_update(
    particle_update: wp.array[wp.vec3],
    # in/out
    particle_displacements: wp.array[wp.vec3],
):
    """Add the update of this iteration to the displacement of the step."""
    p = wp.tid()
    particle_displacements[p] = particle_displacements[p] + particle_update[p]


@wp.kernel
def particle_position_change(
    particle_q_before: wp.array[wp.vec3],
    particle_q: wp.array[wp.vec3],
    # output
    applied: wp.array[wp.vec3],
):
    """The position change of one iteration."""
    p = wp.tid()
    applied[p] = particle_q[p] - particle_q_before[p]


# ----------------------------------------------------------------------------------------- start of the iterate
@wp.kernel
def set_velocity_only_particle_start(
    dt: float,
    vel: wp.array[wp.vec3],
    inv_mass: wp.array[float],
    particle_flags: wp.array[wp.int32],
    # output
    displacements: wp.array[wp.vec3],
):
    """``initialization = "inertia-velocity-only"``: the iterate starts at ``x + dt v``. The inertial target of the
    objective keeps gravity and the external force. One thread per particle."""
    p = wp.tid()
    if not particle_is_dynamic(particle_flags[p]) or inv_mass[p] == 0.0:
        displacements[p] = wp.vec3(0.0)
        return
    displacements[p] = vel[p] * dt


@wp.kernel
def set_velocity_only_body_start(
    dt: float,
    body_q_start: wp.array[wp.transform],
    body_qd_start: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_inertia: wp.array[wp.mat33],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    # output
    body_q: wp.array[wp.transform],
):
    """``initialization = "inertia-velocity-only"``: the pose after one step with the step-start velocity and no
    force and no gravity. The inertial target of the objective is not changed."""
    b = wp.tid()
    if body_inv_mass[b] == 0.0:
        return
    q_new, _qd = integrate_rigid_body(
        body_q_start[b],
        body_qd_start[b],
        wp.spatial_vector(),
        body_com[b],
        body_inertia[b],
        body_inv_mass[b],
        body_inv_inertia[b],
        wp.vec3(0.0),
        0.0,
        dt,
    )
    body_q[b] = q_new


# -------------------------------------------------------------------------------------------------- contact
CONTACT_PENALTY_CUBIC = 0
CONTACT_PENALTY_QUADRATIC = 1


@wp.func
def nedo_contact_load(contact_penalty: int, d: float, r: float, k: float) -> float:
    """Normal load [N] of a contact with penetration ``p = max(r - d, 0)``.

    ``contact_penalty`` 0, cubic (the law of the training): ``N = k p^2 / r``, energy ``k p^3 / (3 r)``.
    ``contact_penalty`` 1, quadratic (the penalty of Newton's solvers): ``N = k p``, energy ``k p^2 / 2``.

    ``d`` is the signed distance [m], ``r`` the distance [m] at which the force starts (for the cubic law also its
    length scale), ``k`` the stiffness [N/m]. The two laws give the same load at ``p = r``.
    """
    p = wp.max(r - d, 0.0)
    if contact_penalty == 1:
        return k * p
    if r <= 0.0:
        return 0.0
    return k * p * p / r


@wp.func
def body_particle_contact(
    i: int,
    contact_penalty: int,
    dt: float,
    friction_epsilon: float,
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    soft_contact_indices: wp.array[wp.vec3i],
    soft_contact_barycentric: wp.array[wp.vec3],
    soft_contact_shape: wp.array[int],
    soft_contact_body_pos: wp.array[wp.vec3],
    soft_contact_body_vel: wp.array[wp.vec3],
    soft_contact_normal: wp.array[wp.vec3],
    soft_contact_ke: float,
    soft_contact_kd: float,
    soft_contact_mu: float,
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_material_mu: wp.array[float],
    shape_margin: wp.array[float],
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
):
    """Contact load (``contact_penalty``), damping and friction of the soft contact record ``i``.

    The geometry is that of ``_eval_soft_ef_contact`` of ``SolverVBD``: a particle, edge or face record against a
    point on a shape.

    Returns:
        Whether the record is in contact; the force on the soft point [N]; the body of the shape (-1 for a static
        shape); the vector from the centre of mass of that body (the world origin for a static shape) to the
        contact point [m].
    """
    corners = soft_contact_indices[i]
    bary = soft_contact_barycentric[i]
    v0 = corners[0]
    c1 = corners[1]
    c2 = corners[2]
    if c1 < 0:
        bary = wp.vec3(1.0, 0.0, 0.0)
    x = bary[0] * pos[v0]
    x_prev = bary[0] * pos_prev[v0]
    radius = particle_radius[v0]
    if c1 >= 0:
        x += bary[1] * pos[c1]
        x_prev += bary[1] * pos_prev[c1]
        radius = wp.max(radius, particle_radius[c1])
    if c2 >= 0:
        x += bary[2] * pos[c2]
        x_prev += bary[2] * pos_prev[c2]
        radius = wp.max(radius, particle_radius[c2])

    shape_index = soft_contact_shape[i]
    body_index = shape_body[shape_index]
    X_wb = wp.transform_identity()
    X_wb_prev = wp.transform_identity()
    com_local = wp.vec3(0.0)
    if body_index >= 0:
        X_wb = body_q[body_index]
        X_wb_prev = body_q_prev[body_index]
        com_local = body_com[body_index]
    bx = wp.transform_point(X_wb, soft_contact_body_pos[i])
    n = soft_contact_normal[i]
    margin = shape_margin[shape_index]
    distance = wp.dot(n, x - bx)
    band = radius + margin
    if band - distance <= 0.0:
        return False, wp.vec3(0.0), body_index, wp.vec3(0.0)

    ke, kd, mu = average_contact_material(
        soft_contact_ke,
        soft_contact_kd,
        soft_contact_mu,
        shape_material_ke[shape_index],
        shape_material_kd[shape_index],
        shape_material_mu[shape_index],
    )
    load = nedo_contact_load(contact_penalty, distance, band, ke)
    force = load * n
    bx_prev = wp.transform_point(X_wb_prev, soft_contact_body_pos[i])
    bv = (bx - bx_prev) / dt + wp.transform_vector(X_wb, soft_contact_body_vel[i])
    u = (x - x_prev) - bv * dt  # relative displacement since step start
    approach = wp.dot(n, u)
    if approach < 0.0:
        force = force - (kd / dt) * approach * n  # damping on approach
    f_friction, _k = compute_projected_isotropic_friction(mu, load, n, u, friction_epsilon * dt)
    force = force + f_friction
    return True, force, body_index, bx - wp.transform_point(X_wb, com_local)


@wp.kernel
def accumulate_body_particle_contact_force(
    contact_penalty: int,
    dt: float,
    friction_epsilon: float,
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    soft_contact_count: wp.array[int],
    contact_filter: SoftContactFilterData,
    soft_contact_indices: wp.array[wp.vec3i],
    soft_contact_barycentric: wp.array[wp.vec3],
    soft_contact_shape: wp.array[int],
    soft_contact_body_pos: wp.array[wp.vec3],
    soft_contact_body_vel: wp.array[wp.vec3],
    soft_contact_normal: wp.array[wp.vec3],
    soft_contact_ke: float,
    soft_contact_kd: float,
    soft_contact_mu: float,
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_material_mu: wp.array[float],
    shape_margin: wp.array[float],
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    write_body: int,
    # outputs
    particle_forces: wp.array[wp.vec3],
    body_forces: wp.array[wp.vec3],
    body_torques: wp.array[wp.vec3],
):
    """Force of one soft contact on its particles and on its body; one thread per soft contact record.

    A record that Newton marks as carrying no force (``soft_contact_force_enabled``) is skipped, as in
    ``SolverVBD``."""
    i = wp.tid()
    if i >= soft_contact_count[0] or not soft_contact_force_enabled(i, contact_filter):
        return
    active, force, body_index, lever = body_particle_contact(
        i,
        contact_penalty,
        dt,
        friction_epsilon,
        pos,
        pos_prev,
        particle_radius,
        soft_contact_indices,
        soft_contact_barycentric,
        soft_contact_shape,
        soft_contact_body_pos,
        soft_contact_body_vel,
        soft_contact_normal,
        soft_contact_ke,
        soft_contact_kd,
        soft_contact_mu,
        shape_material_ke,
        shape_material_kd,
        shape_material_mu,
        shape_margin,
        shape_body,
        body_q,
        body_q_prev,
        body_com,
    )
    if not active:
        return
    corners = soft_contact_indices[i]
    bary = soft_contact_barycentric[i]
    if corners[1] < 0:
        bary = wp.vec3(1.0, 0.0, 0.0)
    wp.atomic_add(particle_forces, corners[0], bary[0] * force)
    if corners[1] >= 0:
        wp.atomic_add(particle_forces, corners[1], bary[1] * force)
    if corners[2] >= 0:
        wp.atomic_add(particle_forces, corners[2], bary[2] * force)
    if write_body == 1 and body_index >= 0:
        wp.atomic_add(body_forces, body_index, -force)
        wp.atomic_add(body_torques, body_index, wp.cross(lever, -force))


@wp.kernel
def export_body_particle_contact_force(
    contact_penalty: int,
    dt: float,
    friction_epsilon: float,
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    soft_contact_count: wp.array[int],
    contact_filter: SoftContactFilterData,
    soft_contact_indices: wp.array[wp.vec3i],
    soft_contact_barycentric: wp.array[wp.vec3],
    soft_contact_shape: wp.array[int],
    soft_contact_body_pos: wp.array[wp.vec3],
    soft_contact_body_vel: wp.array[wp.vec3],
    soft_contact_normal: wp.array[wp.vec3],
    soft_contact_ke: float,
    soft_contact_kd: float,
    soft_contact_mu: float,
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_material_mu: wp.array[float],
    shape_margin: wp.array[float],
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    # output (length >= soft_contact_max)
    contact_f: wp.array[wp.spatial_vector],
):
    """One wrench per soft contact record, as ``compute_body_particle_contact_forces`` of ``SolverVBD`` stores it:
    the force on the body of the contacted shape [N] and its torque about the centre of mass of that body [N m],
    the world origin for a static shape, in the world frame. A record without force gets zero."""
    i = wp.tid()
    wrench = wp.spatial_vector()
    if i < soft_contact_count[0] and soft_contact_force_enabled(i, contact_filter):
        active, force, _body_index, lever = body_particle_contact(
            i,
            contact_penalty,
            dt,
            friction_epsilon,
            pos,
            pos_prev,
            particle_radius,
            soft_contact_indices,
            soft_contact_barycentric,
            soft_contact_shape,
            soft_contact_body_pos,
            soft_contact_body_vel,
            soft_contact_normal,
            soft_contact_ke,
            soft_contact_kd,
            soft_contact_mu,
            shape_material_ke,
            shape_material_kd,
            shape_material_mu,
            shape_margin,
            shape_body,
            body_q,
            body_q_prev,
            body_com,
        )
        if active:
            wrench = wp.spatial_vector(-force, wp.cross(lever, -force))
    contact_f[i] = wrench


@wp.func
def body_body_contact(
    i: int,
    dt: float,
    friction_epsilon: float,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_offset0: wp.array[wp.vec3],
    rigid_contact_offset1: wp.array[wp.vec3],
    rigid_contact_surface_velocity: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[float],
    rigid_contact_margin1: wp.array[float],
    shape_body: wp.array[wp.int32],
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_material_mu: wp.array[float],
):
    """Contact load, damping and friction of the rigid contact record ``i``.

    The penetration ``p`` is Newton's: minus the separation of the two surfaces moved out by their margins, so the
    force starts where Newton's starts. The load is Newton's quadratic penalty ``N = k p`` (energy ``k p^2 / 2``),
    the law that NeDO rigid trained with. The damper is ``kd`` times the approach rate over the step, while the
    contact is loaded and only on approach. The geometry (skeleton points for the normal part, surface anchors for
    friction) is that of ``evaluate_rigid_contact_from_collision`` of ``SolverVBD``.

    Returns:
        Whether the record is in contact; the bodies of shape 0 and shape 1 (-1 for a static shape); the force [N]
        and the torque [N m] on body 0; the force and the torque on body 1. A torque is about the centre of mass of
        its body, the world origin for a static shape. World frame.
    """
    zero = wp.vec3(0.0)
    s0 = rigid_contact_shape0[i]
    s1 = rigid_contact_shape1[i]
    if s0 < 0 or s1 < 0:
        return False, -1, -1, zero, zero, zero, zero
    b0 = shape_body[s0]
    b1 = shape_body[s1]
    if b0 == b1:
        return False, b0, b1, zero, zero, zero, zero
    n = rigid_contact_normal[i]
    X_a = wp.transform_identity()
    X_a_prev = wp.transform_identity()
    com_a = wp.vec3(0.0)
    if b0 >= 0:
        X_a = body_q[b0]
        X_a_prev = body_q_prev[b0]
        com_a = body_com[b0]
    X_b = wp.transform_identity()
    X_b_prev = wp.transform_identity()
    com_b = wp.vec3(0.0)
    if b1 >= 0:
        X_b = body_q[b1]
        X_b_prev = body_q_prev[b1]
        com_b = body_com[b1]

    x_s_a = wp.transform_point(X_a, rigid_contact_point0[i])
    x_s_b = wp.transform_point(X_b, rigid_contact_point1[i])
    penetration = -contact_surface_separation(x_s_a, x_s_b, n, rigid_contact_margin0[i], rigid_contact_margin1[i])
    if penetration <= 1.0e-9:
        return False, b0, b1, zero, zero, zero, zero
    ke, kd, mu = average_contact_material(
        shape_material_ke[s0],
        shape_material_kd[s0],
        shape_material_mu[s0],
        shape_material_ke[s1],
        shape_material_kd[s1],
        shape_material_mu[s1],
    )
    velocity = wp.vec3(0.0)
    if rigid_contact_surface_velocity:
        velocity = rigid_contact_surface_velocity[i]
    if wp.static(HAS_VBD_PENALTY):
        f0, t0, _ll0, _al0, _aa0, f1, t1, _ll1, _al1, _aa1 = rigid.evaluate_rigid_contact_from_collision(
            b0,
            b1,
            body_q,
            body_q_prev,
            body_com,
            rigid_contact_point0[i],
            rigid_contact_point1[i],
            velocity,
            rigid_contact_offset0[i],
            rigid_contact_offset1[i],
            n,
            penetration,
            ke,
            ke,
            0.0,
            kd,
            zero,
            mu,
            friction_epsilon,
            0,
            0,
            dt,
            zero,
        )
        return True, b0, b1, f0, t0, f1, t1

    # Newton 1.9 dropped the soft branch. Keep its load and IPC friction at the same anchors.
    load = ke * penetration
    if load <= 0.0:
        return False, b0, b1, zero, zero, zero, zero
    x_s_a_prev = wp.transform_point(X_a_prev, rigid_contact_point0[i])
    x_s_b_prev = wp.transform_point(X_b_prev, rigid_contact_point1[i])
    x_c_a = contact_surface_point(X_a, rigid_contact_point0[i], rigid_contact_offset0[i])
    x_c_b = contact_surface_point(X_b, rigid_contact_point1[i], rigid_contact_offset1[i])
    x_c_a_prev = contact_surface_point(X_a_prev, rigid_contact_point0[i], rigid_contact_offset0[i])
    x_c_b_prev = contact_surface_point(X_b_prev, rigid_contact_point1[i], rigid_contact_offset1[i])

    f_n = load * n
    approach = wp.dot(n, (x_s_b - x_s_b_prev - x_s_a + x_s_a_prev) / dt)
    if kd > 0.0 and approach < 0.0:
        f_n = f_n - kd * approach * n  # damping on approach
    slip = (x_c_b - x_c_b_prev - x_c_a + x_c_a_prev) / dt + velocity
    slip = slip - n * wp.dot(n, slip)
    f_t = wp.vec3(0.0)
    if mu > 0.0:
        f_t, _k = compute_projected_isotropic_friction(mu, load, n, slip * dt, friction_epsilon * dt)

    # normal part at the skeleton points, friction at the surface anchors
    x_com_a = wp.transform_point(X_a, com_a)
    x_com_b = wp.transform_point(X_b, com_b)
    torque_a = wp.cross(x_s_a - x_com_a, -f_n) + wp.cross(x_c_a - x_com_a, -f_t)
    torque_b = wp.cross(x_s_b - x_com_b, f_n) + wp.cross(x_c_b - x_com_b, f_t)
    return True, b0, b1, -(f_n + f_t), torque_a, f_n + f_t, torque_b


@wp.kernel
def accumulate_body_body_contact_force(
    dt: float,
    friction_epsilon: float,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    rigid_contact_count: wp.array[int],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_offset0: wp.array[wp.vec3],
    rigid_contact_offset1: wp.array[wp.vec3],
    rigid_contact_surface_velocity: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[float],
    rigid_contact_margin1: wp.array[float],
    shape_body: wp.array[wp.int32],
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_material_mu: wp.array[float],
    # outputs
    body_forces: wp.array[wp.vec3],
    body_torques: wp.array[wp.vec3],
):
    """Force of one rigid contact on its two bodies; one thread per rigid contact record."""
    i = wp.tid()
    if i >= rigid_contact_count[0]:
        return
    active, b0, b1, force_0, torque_0, force_1, torque_1 = body_body_contact(
        i,
        dt,
        friction_epsilon,
        body_q,
        body_q_prev,
        body_com,
        rigid_contact_shape0,
        rigid_contact_shape1,
        rigid_contact_point0,
        rigid_contact_point1,
        rigid_contact_offset0,
        rigid_contact_offset1,
        rigid_contact_surface_velocity,
        rigid_contact_normal,
        rigid_contact_margin0,
        rigid_contact_margin1,
        shape_body,
        shape_material_ke,
        shape_material_kd,
        shape_material_mu,
    )
    if not active:
        return
    if b0 >= 0:
        wp.atomic_add(body_forces, b0, force_0)
        wp.atomic_add(body_torques, b0, torque_0)
    if b1 >= 0:
        wp.atomic_add(body_forces, b1, force_1)
        wp.atomic_add(body_torques, b1, torque_1)


@wp.kernel
def export_body_body_contact_force(
    dt: float,
    friction_epsilon: float,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    rigid_contact_count: wp.array[int],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_offset0: wp.array[wp.vec3],
    rigid_contact_offset1: wp.array[wp.vec3],
    rigid_contact_surface_velocity: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[float],
    rigid_contact_margin1: wp.array[float],
    shape_body: wp.array[wp.int32],
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_material_mu: wp.array[float],
    # output (length >= rigid_contact_max)
    contact_f: wp.array[wp.spatial_vector],
    body0: wp.array[int],
    body1: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    force1: wp.array[wp.vec3],
):
    """One wrench per rigid contact record, as ``compute_body_body_contact_forces`` of ``SolverVBD`` stores it: the
    force on body 0 [N] and its torque about the centre of mass of body 0 [N m], the world origin for a static
    shape, in the world frame. A record without force gets zero."""
    i = wp.tid()
    wrench = wp.spatial_vector()
    b0 = int(-1)
    b1 = int(-1)
    p0 = wp.vec3(0.0)
    p1 = wp.vec3(0.0)
    f1 = wp.vec3(0.0)
    if i < rigid_contact_count[0]:
        active, b0, b1, force_0, torque_0, f1, _torque_1 = body_body_contact(
            i,
            dt,
            friction_epsilon,
            body_q,
            body_q_prev,
            body_com,
            rigid_contact_shape0,
            rigid_contact_shape1,
            rigid_contact_point0,
            rigid_contact_point1,
            rigid_contact_offset0,
            rigid_contact_offset1,
            rigid_contact_surface_velocity,
            rigid_contact_normal,
            rigid_contact_margin0,
            rigid_contact_margin1,
            shape_body,
            shape_material_ke,
            shape_material_kd,
            shape_material_mu,
        )
        if active:
            wrench = wp.spatial_vector(force_0, torque_0)
        if force1 and rigid_contact_shape0[i] >= 0 and rigid_contact_shape1[i] >= 0:
            p0 = rigid_contact_point0[i] + rigid_contact_offset0[i]
            p1 = rigid_contact_point1[i] + rigid_contact_offset1[i]
            if b0 >= 0:
                p0 = wp.transform_point(body_q[b0], p0)
            if b1 >= 0:
                p1 = wp.transform_point(body_q[b1], p1)
    if contact_f:
        contact_f[i] = wrench
    if force1:
        body0[i] = b0
        body1[i] = b1
        point0[i] = p0
        point1[i] = p1
        force1[i] = f1


@wp.func
def nedo_self_contact_force(
    load: float,
    n: wp.vec3,
    dx: wp.vec3,
    kd: float,
    mu: float,
    friction_epsilon: float,
    dt: float,
):
    """(normal + friction force at the contact, gap rate) of a self-contact pair with the normal load ``load``.

    ``dx`` is the relative displacement of the two contact points since step start. Friction is the same law as
    ``compute_friction`` of ``SolverVBD``; the caller adds the damping of ``damp_collision`` per vertex."""
    f_friction, _k = compute_projected_isotropic_friction(mu, load, n, dx, friction_epsilon * dt)
    return load * n + f_friction, wp.dot(n, dx) / dt


@wp.kernel
def accumulate_self_contact_force(
    contact_penalty: int,
    dt: float,
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    edge_indices: wp.array2d[wp.int32],
    collision_info: TriMeshCollisionInfo,
    band: float,
    soft_contact_ke: float,
    soft_contact_kd: float,
    friction_mu: float,
    friction_epsilon: float,
    edge_edge_parallel_epsilon: float,
    # output
    particle_forces: wp.array[wp.vec3],
):
    """Contact load (``contact_penalty``), damping and friction of the vertex-triangle and edge-edge pairs of the
    self-contact detector. The launch and the pair lists are those of ``accumulate_self_contact_force_and_hessian`` of
    ``SolverVBD`` (``NUM_THREADS_PER_COLLISION_PRIMITIVE`` threads stride over the list of one primitive); the
    colour filter is gone and the band of the load is ``particle_self_contact_margin``."""
    t_id = wp.tid()
    primitive_id = t_id // NUM_THREADS_PER_COLLISION_PRIMITIVE
    stride_start = t_id % NUM_THREADS_PER_COLLISION_PRIMITIVE

    # edge-edge pairs: this edge's list gives the force on this edge's two vertices; the other edge has the pair too
    if primitive_id < collision_info.edge_colliding_edges_buffer_sizes.shape[0]:
        e1 = primitive_id
        offset = collision_info.edge_colliding_edges_offsets[primitive_id]
        count = get_edge_colliding_edges_count(collision_info, primitive_id)
        counter = stride_start
        while counter < count:
            e2 = collision_info.edge_colliding_edges[2 * (offset + counter) + 1]
            if e1 != -1 and e2 != -1:
                a1 = edge_indices[e1, 2]
                a2 = edge_indices[e1, 3]
                b1 = edge_indices[e2, 2]
                b2 = edge_indices[e2, 3]
                st = wp.closest_point_edge_edge(pos[a1], pos[a2], pos[b1], pos[b2], edge_edge_parallel_epsilon)
                s = st[0]
                t = st[1]
                dis = st[2]
                if 0.0 < dis < band:
                    c1 = pos[a1] + (pos[a2] - pos[a1]) * s
                    c2 = pos[b1] + (pos[b2] - pos[b1]) * t
                    n = (c1 - c2) / dis
                    c1_prev = pos_prev[a1] + (pos_prev[a2] - pos_prev[a1]) * s
                    c2_prev = pos_prev[b1] + (pos_prev[b2] - pos_prev[b1]) * t
                    dx = (c1 - c1_prev) - (c2 - c2_prev)
                    load = nedo_contact_load(contact_penalty, dis, band, soft_contact_ke)
                    force, gap_rate = nedo_self_contact_force(
                        load, n, dx, soft_contact_kd, friction_mu, friction_epsilon, dt
                    )
                    w0 = 1.0 - s
                    w1 = s
                    d0, _h0 = damp_collision(gap_rate, w0, n, soft_contact_kd, dt)
                    d1, _h1 = damp_collision(gap_rate, w1, n, soft_contact_kd, dt)
                    wp.atomic_add(particle_forces, a1, w0 * force + d0)
                    wp.atomic_add(particle_forces, a2, w1 * force + d1)
            counter += NUM_THREADS_PER_COLLISION_PRIMITIVE

    # vertex-triangle pairs: this vertex's list gives the force on the vertex and on the triangle's three vertices
    if primitive_id < collision_info.vertex_colliding_triangles_buffer_sizes.shape[0]:
        v = primitive_id
        offset = collision_info.vertex_colliding_triangles_offsets[primitive_id]
        count = get_vertex_colliding_triangles_count(collision_info, primitive_id)
        counter = stride_start
        while counter < count:
            tri = collision_info.vertex_colliding_triangles[(offset + counter) * 2 + 1]
            if v != -1 and tri != -1:
                ta = tri_indices[tri, 0]
                tb = tri_indices[tri, 1]
                tc = tri_indices[tri, 2]
                closest, bary, _feature = triangle_closest_point(pos[ta], pos[tb], pos[tc], pos[v])
                diff = pos[v] - closest
                dis = wp.length(diff)
                if 0.0 < dis < band:
                    n = diff / dis
                    closest_prev = bary[0] * pos_prev[ta] + bary[1] * pos_prev[tb] + bary[2] * pos_prev[tc]
                    dx = (pos[v] - pos_prev[v]) - (closest - closest_prev)
                    load = nedo_contact_load(contact_penalty, dis, band, soft_contact_ke)
                    force, gap_rate = nedo_self_contact_force(
                        load, n, dx, soft_contact_kd, friction_mu, friction_epsilon, dt
                    )
                    da, _ha = damp_collision(gap_rate, -bary[0], n, soft_contact_kd, dt)
                    db, _hb = damp_collision(gap_rate, -bary[1], n, soft_contact_kd, dt)
                    dc, _hc = damp_collision(gap_rate, -bary[2], n, soft_contact_kd, dt)
                    dv, _hv = damp_collision(gap_rate, 1.0, n, soft_contact_kd, dt)
                    wp.atomic_add(particle_forces, ta, -bary[0] * force + da)
                    wp.atomic_add(particle_forces, tb, -bary[1] * force + db)
                    wp.atomic_add(particle_forces, tc, -bary[2] * force + dc)
                    wp.atomic_add(particle_forces, v, force + dv)
            counter += NUM_THREADS_PER_COLLISION_PRIMITIVE


# ------------------------------------------------------------------------------------------------ local frames
@wp.kernel
def fit_local_frames(
    positions: wp.array[wp.vec3],
    sources: wp.array[wp.int32],
    row_ptr: wp.array[wp.int32],
    rest_edge: wp.array[wp.vec3],
    rest_frame: wp.array[wp.mat33],
    # output
    frames: wp.array[wp.mat33],
):
    """Frame of each particle: its rest frame carried by the best rotation of its rest 1-ring onto the current one.

    ``A = sum (x_k - c)(X_k - C)^T`` over the 1-ring and the particle itself, ``A = U S V^T``,
    ``R = U diag(1, 1, det(U V^T)) V^T``, ``F = R Q``. One thread per particle.
    """
    i = wp.tid()
    begin = row_ptr[i]
    end = row_ptr[i + 1]
    origin = positions[i]
    mean = wp.vec3(0.0)
    rest_mean = wp.vec3(0.0)
    covariance = wp.mat33(0.0)
    for e in range(begin, end):
        current = positions[sources[e]] - origin
        rest = rest_edge[e]
        mean += current
        rest_mean += rest
        covariance += wp.outer(current, rest)
    covariance -= wp.outer(mean, rest_mean) / float(wp.max(end - begin, 1))
    U = wp.mat33()
    S = wp.vec3()
    V = wp.mat33()
    wp.svd3(covariance, U, S, V)
    side = wp.sign(wp.determinant(U) * wp.determinant(V))
    frames[i] = U * wp.diag(wp.vec3(1.0, 1.0, side)) * wp.transpose(V) * rest_frame[i]


# ------------------------------------------------------------------------------------------- adaptive start
@wp.kernel
def set_adaptive_particle_start(
    dt: float,
    gravity: wp.array[wp.vec3],
    particle_world: wp.array[wp.int32],
    vel: wp.array[wp.vec3],
    inv_mass: wp.array[float],
    particle_flags: wp.array[wp.int32],
    adaptive_scale: wp.array[float],
    # output
    displacements: wp.array[wp.vec3],
):
    """``initialization = "inertia-adaptive"``: the iterate starts at ``x + dt v + dt^2 s g``, with the full velocity
    and gravity times the adaptive scale ``s`` of the particle. The inertial target of the objective keeps the full
    gravity and the external force. One thread per particle."""
    p = wp.tid()
    if not particle_is_dynamic(particle_flags[p]) or inv_mass[p] == 0.0:
        displacements[p] = wp.vec3(0.0)
        return
    displacements[p] = vel[p] * dt + gravity[particle_world[p]] * (adaptive_scale[p] * dt * dt)


@wp.kernel
def set_adaptive_body_start(
    dt: float,
    gravity: wp.array[wp.vec3],
    body_world: wp.array[wp.int32],
    body_q_start: wp.array[wp.transform],
    body_qd_start: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_inertia: wp.array[wp.mat33],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    body_f: wp.array[wp.spatial_vector],
    adaptive_scale: wp.array[float],
    # output
    body_q: wp.array[wp.transform],
):
    """``initialization = "inertia-adaptive"``: the free motion of the body over the step, as ``SolverVBD``
    integrates it, with gravity times the adaptive scale ``s`` of the body. The centre of mass starts at
    ``x + dt v + dt^2 (s g + f / m)``; the rotation starts from the angular velocity, the gyroscopic torque and
    the external torque. The inertial target of the objective is not changed. One thread per body."""
    b = wp.tid()
    if body_inv_mass[b] == 0.0:
        return
    q_new, _qd = integrate_rigid_body(
        body_q_start[b],
        body_qd_start[b],
        body_f[b],
        body_com[b],
        body_inertia[b],
        body_inv_mass[b],
        body_inv_inertia[b],
        gravity[body_world[b]] * adaptive_scale[b],
        0.0,
        dt,
    )
    body_q[b] = q_new


@wp.kernel
def update_particle_adaptive_scale(
    dt: float,
    gravity: wp.array[wp.vec3],
    particle_world: wp.array[wp.int32],
    pos_start: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    vel_start: wp.array[wp.vec3],
    inv_mass: wp.array[float],
    particle_flags: wp.array[wp.int32],
    # output
    adaptive_scale: wp.array[float],
):
    """Adaptive scale ``s`` of each particle for the start of the next step: the part of gravity that the particle
    followed in this step, ``clamp(dot(a, g) / dot(g, g), 0, 1)`` with the acceleration ``a`` of this step. It is 1
    in free fall and 0 at rest on a support. One thread per particle; runs before the velocity update."""
    p = wp.tid()
    g = gravity[particle_world[p]]
    gg = wp.dot(g, g)
    if gg == 0.0 or not particle_is_dynamic(particle_flags[p]) or inv_mass[p] == 0.0:
        adaptive_scale[p] = 0.0
        return
    vel_new = (pos[p] - pos_start[p]) / dt  # the velocity that the velocity update writes next
    acceleration = (vel_new - vel_start[p]) / dt
    adaptive_scale[p] = wp.clamp(wp.dot(acceleration, g) / gg, 0.0, 1.0)


@wp.kernel
def update_body_adaptive_scale(
    dt: float,
    gravity: wp.array[wp.vec3],
    body_world: wp.array[wp.int32],
    body_q_start: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_qd_start: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    # output
    adaptive_scale: wp.array[float],
):
    """Adaptive scale ``s`` of each body, as :func:`update_particle_adaptive_scale`, on the centre of mass. One
    thread per body; runs before the velocity update."""
    b = wp.tid()
    g = gravity[body_world[b]]
    gg = wp.dot(g, g)
    if gg == 0.0 or body_inv_mass[b] == 0.0:
        adaptive_scale[b] = 0.0
        return
    com_start = wp.transform_point(body_q_start[b], body_com[b])
    com = wp.transform_point(body_q[b], body_com[b])
    vel_new = (com - com_start) / dt
    acceleration = (vel_new - wp.spatial_top(body_qd_start[b])) / dt
    adaptive_scale[b] = wp.clamp(wp.dot(acceleration, g) / gg, 0.0, 1.0)


@wp.kernel
def reset_adaptive_scale(
    world_mask: wp.array[wp.bool],
    node_world: wp.array[wp.int32],
    start_value: float,
    # output
    adaptive_scale: wp.array[float],
):
    """Give the adaptive scale of the nodes of the masked worlds its start value; the last entry of the mask is
    Newton's global world. One thread per node."""
    i = wp.tid()
    world = node_world[i]
    if world < 0:
        world = world_mask.shape[0] - 1
    if world_mask[world]:
        adaptive_scale[i] = start_value


# --------------------------------------------------------------------------------------------- attachments
@wp.kernel
def accumulate_attachment_force(
    dt: float,
    particle_q: wp.array[wp.vec3],
    particle_q_prev: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    attachment_body: wp.array[wp.int32],
    attachment_particle: wp.array[wp.int32],
    attachment_body_point: wp.array[wp.vec3],
    attachment_stiffness: wp.array[float],
    attachment_damping: wp.array[float],
    attachment_enabled: wp.array[wp.bool],
    attachment_rho: wp.array[float],
    # outputs
    particle_forces: wp.array[wp.vec3],
    body_forces: wp.array[wp.vec3],
    body_torques: wp.array[wp.vec3],
):
    """Penalty force of one particle-body attachment on its particle and its body; one thread per attachment.

    ``C`` is the vector from the body point to the particle [m]. An attachment with a finite stiffness is a spring
    with the authored stiffness [N/m] and damping [N s/m]. A hard attachment (infinite stiffness) is a spring with
    the penalty value that ``SolverVBD`` computes for it once per step, ``attachment_rho``, and no damping; NeDO
    keeps no multiplier.
    """
    i = wp.tid()
    if not attachment_enabled[i]:
        return
    k = attachment_stiffness[i]
    if not k > 0.0:
        return
    kd = attachment_damping[i]
    if wp.isinf(k):
        k = attachment_rho[i]
        kd = 0.0
    p = attachment_particle[i]
    b = attachment_body[i]
    X_wb = wp.transform_identity()
    X_wb_prev = wp.transform_identity()
    com_local = wp.vec3(0.0)
    if b >= 0:
        X_wb = body_q[b]
        X_wb_prev = body_q_prev[b]
        com_local = body_com[b]
    anchor = wp.transform_point(X_wb, attachment_body_point[i])
    anchor_prev = wp.transform_point(X_wb_prev, attachment_body_point[i])
    C = particle_q[p] - anchor
    C_prev = particle_q_prev[p] - anchor_prev  # at the step start
    force = -k * C - kd * (C - C_prev) / dt
    wp.atomic_add(particle_forces, p, force)
    if b >= 0:
        wp.atomic_add(body_forces, b, -force)
        wp.atomic_add(body_torques, b, wp.cross(anchor - wp.transform_point(X_wb, com_local), -force))
