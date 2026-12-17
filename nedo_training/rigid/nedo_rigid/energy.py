# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The rigid step energy combines loaded inertia, joints, contact and friction."""

import math
from dataclasses import dataclass

import torch

from .lie import quat_exp, quat_log, quat_mul, quat_relative, quat_rotate, quat_rotate_inv
from .model import RigidModel


@dataclass
class Contacts:
    """Contact points that Newton's collision pipeline found at the start of a step; frozen during the step."""

    body0: torch.Tensor  # index `bodies` is the world
    body1: torch.Tensor
    point0: torch.Tensor  # in the body frame, from the centre of mass (world frame for the world)
    point1: torch.Tensor
    normal: torch.Tensor  # world frame, from shape 0 to shape 1
    margin: torch.Tensor  # sum of the two surface thicknesses
    world: torch.Tensor
    friction: torch.Tensor | None = None  # friction coefficient of each contact; None: the value of the world
    # Newton's friction anchors: the contact points on the surfaces (point + surface thickness along the normal), in the
    # body frame. Newton's points lie on the skeleton of a shape: the axis of a capsule, the centre of a sphere.
    # The slip of the friction term is measured at the anchors (Newton's rule). None: at the points.
    anchor0: torch.Tensor | None = None
    anchor1: torch.Tensor | None = None
    ke: torch.Tensor | None = None
    kd: torch.Tensor | None = None


@dataclass
class StepContext:
    target_x: torch.Tensor  # inertia target
    target_q: torch.Tensor
    start_x: torch.Tensor  # pose at the start of the step (friction slip and drive damping)
    start_q: torch.Tensor
    contacts: Contacts | None = None
    contact_scale: float = 1.0
    start_dof: torch.Tensor | None = None
    start_dof_rate: torch.Tensor | None = None  # velocity of the joint coordinates at the start of the step (armature)
    rod_stress: torch.Tensor | None = None  # Dahl friction stress on bend x, bend y, twist [R, 3], frozen in the step
    margin_contact: bool = False


def _extended(x, q):
    """Poses with the world as one more body at the end."""
    identity = q.new_zeros((1, 4))
    identity[0, 3].fill_(1.0)
    return torch.cat((x, x.new_zeros((1, 3)))), torch.cat((q, identity))


def joint_relative(model: RigidModel, x, q):
    """Relative anchor position and relative rotation (a quaternion) of each joint, in the parent joint frame."""
    xe, qe = _extended(x, q)
    parent, child = model.joint_parent, model.joint_child
    q_parent = quat_mul(qe[parent], model.joint_qp)
    x_parent = xe[parent] + quat_rotate(qe[parent], model.joint_xp)
    q_child = quat_mul(qe[child], model.joint_qc)
    x_child = xe[child] + quat_rotate(qe[child], model.joint_xc)
    return quat_rotate_inv(q_parent, x_child - x_parent), quat_relative(q_parent, q_child)


def joint_coordinates(model: RigidModel, x, q):
    """Relative anchor position and relative rotation vector of each joint, in the parent joint frame."""
    linear, relative = joint_relative(model, x, q)
    return linear, quat_log(relative)


ROD_CURVATURE_CAP = 20.0  # Newton's cap on the size of the curvature binormal


def _wrap(angle):
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


def rod_bend_twist(rel):
    """Measure bend and twist in the parent material frame for each relative rod rotation.

    Bend uses the curvature binormal of the two tangents. Twist measures the angle
    between the material x axes after aligning their tangents without twist.
    """
    basis = torch.eye(3, dtype=rel.dtype, device=rel.device)
    axis_z, axis_x = basis[2].expand(len(rel), 3), basis[0].expand(len(rel), 3)
    t1, m1 = quat_rotate(rel, axis_z), quat_rotate(rel, axis_x)
    denom = (1.0 + t1[:, 2:3].clamp(-1.0, 1.0)).clamp_min(1.0e-8)
    binormal = 2.0 / denom * torch.linalg.cross(axis_z, t1)
    size = (binormal.square().sum(-1, keepdim=True) + 1.0e-24).sqrt()
    binormal = binormal * (ROD_CURVATURE_CAP / size).clamp_max(1.0)
    carried = axis_x - t1[:, 0:1] / denom * (axis_z + t1)
    carried = carried / (carried.square().sum(-1, keepdim=True) + 1.0e-24).sqrt()
    twist = torch.atan2((t1 * torch.linalg.cross(carried, m1)).sum(-1), (carried * m1).sum(-1))
    return torch.cat((binormal[:, :2], twist[:, None]), -1)


DAHL_DEADBAND = 1.0e-6


def dahl_advance(change, last_change, stress, limit, tau):
    """Newton VBD's Dahl law for one strain increment `change`: the stress moves towards +-`limit` with the memory
    length `tau`. Inside the deadband the loading direction is that of `last_change`."""
    direction = torch.where(
        change > DAHL_DEADBAND,
        1.0,
        torch.where(change < -DAHL_DEADBAND, -1.0, torch.where(last_change >= 0.0, 1.0, -1.0)),
    )
    decay = torch.exp(-direction * change / tau)
    return direction * limit * (1.0 - decay) + stress * decay


def rod_strain(model: RigidModel, x, q):
    """Strain of each rod joint [R, 6]: the measure minus the rest shape; the twist is the principal angle."""
    linear, relative = joint_relative(model, x, q)
    angular = rod_bend_twist(relative[model.rod_joint]) - model.rod_rest
    return torch.cat((linear[model.rod_joint], angular[:, :2], _wrap(angular[:, 2:])), -1)


def dof_coordinates(model: RigidModel, linear, angular):
    value = torch.where(model.dof_angular[:, None], angular[model.dof_joint], linear[model.dof_joint])
    return (value * model.dof_axis).sum(-1)


def dof_rates(model, x, q, v, w, angular):
    """Time derivative of the joint coordinates for a new state. Spin is in each body's frame."""
    xe, qe = _extended(x, q)
    velocity = torch.cat((v, v.new_zeros((1, 3))))
    spin = torch.cat((quat_rotate(q, w), w.new_zeros((1, 3))))
    parent, child = model.joint_parent, model.joint_child
    frame = quat_mul(qe[parent], model.joint_qp)
    arm = quat_rotate(qe[child], model.joint_xc)
    point = xe[child] + arm
    # Compare both velocities at the child anchor. This includes rotation of the parent frame.
    vc = velocity[child] + torch.linalg.cross(spin[child], arm)
    vp = velocity[parent] + torch.linalg.cross(spin[parent], point - xe[parent])
    linear_rate = quat_rotate_inv(frame, vc - vp)
    # The derivative of log(R_parent^T R_child) uses the inverse left Jacobian of SO(3).
    relative = quat_rotate_inv(frame, spin[child] - spin[parent])
    cross = torch.linalg.cross(angular, relative)
    theta2 = angular.square().sum(-1, keepdim=True)
    half = 0.5 * theta2.clamp_min(1.0e-3).sqrt()
    coefficient = torch.where(theta2 < 1.0e-3, 1 / 12 + theta2 / 720, (1 - half / half.tan()) / (4 * half.square()))
    angular_rate = relative - 0.5 * cross + coefficient * torch.linalg.cross(angular, cross)
    return dof_coordinates(model, linear_rate, angular_rate)


def continuous_coordinates(model: RigidModel, value, start):
    """The rotation coordinates as the branch closest to `start`, so that a joint can turn past 180 degrees.

    `dof_coordinates` reads an angle from the relative rotation, so it lies in (-pi, pi]. `start` is the continuous
    coordinate at the start of the step; a joint turns much less than half a turn in one step."""
    turn = 2.0 * math.pi
    near = value + turn * torch.round((start - value) / turn)
    return torch.where(model.dof_angular, near, value)


def _contact_poses(contacts: Contacts, x, q):
    """Positions and rotations to index with the two bodies of each contact: (xe, qe, index0, index1).

    The world is a body of most contacts. `_extended` gives it one row, and the derivative of `xe[index]` sorts the
    index and adds each run of equal entries in one GPU thread: with thousands of contacts on the ground that run
    took most of the GPU time of a training update. Here each contact has a world row of its own, so the runs are
    as short as the contact count of a body. The values and the sums for the bodies are those of `_extended`."""
    rows, bodies = len(contacts.body0), len(x)
    identity = q.new_zeros((1, 4))
    identity[0, 3].fill_(1.0)
    xe, qe = torch.cat((x, x.new_zeros((rows, 3)))), torch.cat((q, identity.expand(rows, 4)))
    own = bodies + torch.arange(rows, device=x.device)
    return (
        xe,
        qe,
        torch.where(contacts.body0 == bodies, own, contacts.body0),
        torch.where(contacts.body1 == bodies, own, contacts.body1),
    )


def contact_points(contacts: Contacts, x, q):
    xe, qe, body0, body1 = _contact_poses(contacts, x, q)
    return (xe[body0] + quat_rotate(qe[body0], contacts.point0), xe[body1] + quat_rotate(qe[body1], contacts.point1))


def contact_anchors(contacts: Contacts, x, q):
    """World position of the friction anchors of each contact."""
    if contacts.anchor0 is None:
        return contact_points(contacts, x, q)
    xe, qe, body0, body1 = _contact_poses(contacts, x, q)
    return (xe[body0] + quat_rotate(qe[body0], contacts.anchor0), xe[body1] + quat_rotate(qe[body1], contacts.anchor1))


def _contact_energies(model, context, point0, point1, anchor0, anchor1):
    """Normal, damping and friction energies of each contact at the supplied world-space points."""
    contacts = context.contacts
    terms = {}
    # One contact radius for all worlds (a number), or one per world (a tensor [W]).
    stiffness = (model.k_contact[contacts.world] if contacts.ke is None else contacts.ke) * context.contact_scale
    distance = (contacts.normal * (point1 - point0)).sum(-1) - contacts.margin
    if context.margin_contact:
        penetration = (-distance).clamp_min(0.0)
        load = stiffness * penetration
        terms["contact"] = 0.5 * load * penetration
    else:
        radius = (
            model.contact_radius[contacts.world]
            if isinstance(model.contact_radius, torch.Tensor)
            else model.contact_radius
        )
        penetration = (radius - distance).clamp_min(0.0)
        load = stiffness * penetration * penetration / radius
        terms["contact"] = load * penetration / 3.0
    if contacts.kd is not None or model.kd_contact is not None:
        damping = model.kd_contact[contacts.world] if contacts.kd is None else contacts.kd
        # Newton VBD's contact damper: a force kd * (approach rate) along the normal, only while the contact is
        # loaded and only on approach. Here: on the growth of the penetration over the step, which is continuous
        # when a contact closes.
        with torch.no_grad():
            start_point0, start_point1 = contact_points(contacts, context.start_x, context.start_q)
            start_distance = (contacts.normal * (start_point1 - start_point0)).sum(-1) - contacts.margin
        if context.margin_contact:
            # Integrate VBD's approach-rate damper only over the loaded part of the step.
            # This primitive is continuous at first contact even when the start was separated.
            approach = (start_distance - distance).clamp_min(0.0)
            loaded_travel = torch.minimum(penetration, approach)
            work = torch.where(load > 0, loaded_travel * (2 * approach - loaded_travel), 0.0)
        else:
            start_penetration = (radius - start_distance).clamp_min(0.0)
            work = (penetration - start_penetration).clamp_min(0.0).square()
        terms["contact_damping"] = 0.5 * damping * context.contact_scale / model.timestep[contacts.world] * work
    # Friction: LeCO's smoothed Coulomb term on the slip since the start of the step, with a frozen load.
    start0, start1 = contact_anchors(contacts, context.start_x, context.start_q)
    slip = (anchor1 - start1) - (anchor0 - start0)
    tangent = slip - (slip * contacts.normal).sum(-1, keepdim=True) * contacts.normal
    size = (tangent.square().sum(-1) + 1.0e-24).sqrt()
    epsilon = model.friction_velocity * model.timestep[contacts.world]
    ratio = (size / epsilon).clamp_max(1.0)
    coefficient = model.friction[contacts.world] if contacts.friction is None else contacts.friction
    coulomb = coefficient * load.detach()
    work = torch.where(size < epsilon, size * ratio * (1.0 - ratio / 3.0), size - epsilon / 3.0)
    terms["friction"] = coulomb * work
    return terms


def contact_wrenches(model, x, q, context):
    """World-frame wrench on shape 0 about its body's COM for each active contact."""
    contacts = context.contacts
    p0, p1 = contact_points(contacts, x, q)
    a0, a1 = contact_anchors(contacts, x, q)
    # Differentiate the same frozen-load potential used during optimization. Normal and
    # tangential forces act at different points for shapes with a skeleton radius.
    with torch.enable_grad():
        p0 = p0.detach().requires_grad_()
        a0 = a0.detach().requires_grad_()
        terms = _contact_energies(model, context, p0, p1.detach(), a0, a1.detach())
        dp, da = torch.autograd.grad(sum(term.sum() for term in terms.values()), (p0, a0))
    center = torch.cat((x, x.new_zeros((1, 3))))[contacts.body0]
    torque = torch.linalg.cross(p0.detach() - center, -dp) + torch.linalg.cross(a0.detach() - center, -da)
    return torch.cat((-dp - da, torque), dim=-1)


def _body_terms(model: RigidModel, x, q, context: StepContext) -> dict[str, torch.Tensor]:
    """Fixed-shape body and joint energies per world [W]."""
    worlds = model.worlds

    def per_world(values, index):
        return values.new_zeros(worlds).index_add_(0, index, values)

    h = model.timestep[model.world]
    free = (~model.kinematic).to(x.dtype)
    theta = quat_log(quat_relative(q, context.target_q))
    inertia = (
        0.5
        * free
        / (h * h)
        * (
            model.mass * (x - context.target_x).square().sum(-1)
            + (theta * (model.inertia @ theta[:, :, None]).squeeze(-1)).sum(-1)
        )
    )
    # Gravity and the applied wrench already enter the target. At the full
    # prediction this residual is exactly zero, independent of world position.
    terms = {"inertia": per_world(inertia, model.world)}

    linear, angular = joint_coordinates(model, x, q)
    k_lin, k_ang = model.k_lin[model.joint_world], model.k_ang[model.joint_world]
    constrained_lin = linear - (model.joint_free_lin @ linear[:, :, None]).squeeze(-1)
    constrained_ang = angular - (model.joint_free_ang @ angular[:, :, None]).squeeze(-1)
    length = (linear.square().sum(-1) + 1.0e-24).sqrt()
    outside = length - torch.maximum(torch.minimum(length, model.joint_distance_hi), model.joint_distance_lo)
    joint = 0.5 * k_lin * (
        constrained_lin.square().sum(-1) + model.joint_distance * outside.square()
    ) + 0.5 * k_ang * constrained_ang.square().sum(-1)
    terms["joint"] = per_world(joint, model.joint_world)
    damped = model.kd_lin is not None and model.kd_ang is not None
    if damped:
        # Newton VBD's joint damper: a force kd * (rate of the constrained coordinates). With the start pose fixed,
        # it is
        # the gradient of kd / (2 h) * |change over the step|^2. A rigid motion of the two bodies gives no change.
        with torch.no_grad():
            start_linear, start_angular = joint_coordinates(model, context.start_x, context.start_q)
            start_lin = start_linear - (model.joint_free_lin @ start_linear[:, :, None]).squeeze(-1)
            start_ang = start_angular - (model.joint_free_ang @ start_angular[:, :, None]).squeeze(-1)
            start_length = (start_linear.square().sum(-1) + 1.0e-24).sqrt()
            start_outside = start_length - torch.maximum(
                torch.minimum(start_length, model.joint_distance_hi), model.joint_distance_lo
            )
        change = (constrained_lin - start_lin).square().sum(-1) + model.joint_distance * (
            outside - start_outside
        ).square()
        joint_damping = (
            0.5
            / model.timestep[model.joint_world]
            * (
                model.kd_lin[model.joint_world] * change
                + model.kd_ang[model.joint_world] * (constrained_ang - start_ang).square().sum(-1)
            )
        )
        terms["joint_damping"] = per_world(joint_damping, model.joint_world)

    if len(model.dof_joint):
        value = dof_coordinates(model, linear, angular)
        if context.start_dof is not None:
            value = continuous_coordinates(model, value, context.start_dof)
        dof_world = model.joint_world[model.dof_joint]
        stiffness = model.dof_limit_ke
        if stiffness is None:
            stiffness = torch.where(model.dof_angular, model.k_ang[dof_world], model.k_lin[dof_world])
        # Newton gives the active limit priority. Integrate the drive only as
        # far as the boundary, so its potential stays continuous across a stop.
        # At equality the drive is still active. Tensor clamp can split the derivative at a tie.
        inside = torch.where(value < model.dof_lo, model.dof_lo, torch.where(value > model.dof_hi, model.dof_hi, value))
        target = model.dof_target.clamp(model.dof_lo, model.dof_hi)
        beyond = value - inside
        terms["limit"] = per_world(0.5 * stiffness * beyond.square(), dof_world)
        drive = 0.5 * model.dof_ke * (inside - target).square()
        if context.start_dof is not None:
            inv_h = model.timestep[dof_world].reciprocal()
            drive_travel = inside - context.start_dof
            drive = drive + 0.5 * model.dof_kd * inv_h * drive_travel.square()
            damping = model.dof_limit_kd
            if damping is None and damped:
                damping = torch.where(model.dof_angular, model.kd_ang[dof_world], model.kd_lin[dof_world])
            if damping is not None:
                # The limit damper uses the whole step velocity outside the bound.
                work = beyond * (value + inside - 2 * context.start_dof)
                terms["limit_damping"] = per_world(0.5 * damping * inv_h * work, dof_world)
        terms["drive"] = per_world(drive, dof_world)
        if model.dof_armature is not None and context.start_dof is not None and context.start_dof_rate is not None:
            # Armature: the joint coordinate has its own inertia. Implicit Euler: it wants to keep its start velocity.
            h = model.timestep[dof_world]
            free = context.start_dof + h * context.start_dof_rate
            terms["armature"] = per_world(0.5 * model.dof_armature / (h * h) * (value - free).square(), dof_world)

    if model.rod_joint is not None:
        # Newton VBD's rod joint: a spring on each strain, and a damper on the change of the strain over the step.
        strain = rod_strain(model, x, q)
        with torch.no_grad():
            start = rod_strain(model, context.start_x, context.start_q)
        change = strain - start
        change = torch.cat((change[:, :5], _wrap(change[:, 5:])), -1)
        rod_world = model.joint_world[model.rod_joint]
        rod = 0.5 * (model.rod_ke * strain.square()).sum(-1) + 0.5 / model.timestep[rod_world] * (
            model.rod_kd * change.square()
        ).sum(-1)
        if context.rod_stress is not None:
            # Newton's rule: the Dahl stress of the step start acts as a constant moment on the bend and twist strain.
            rod = rod + (context.rod_stress * strain[:, 3:]).sum(-1)
        terms["rod"] = per_world(rod, rod_world)

    return terms


def _contact_terms(model, x, q, context):
    terms = {}
    contacts = context.contacts
    if contacts is not None and len(contacts.body0):
        points = contact_points(contacts, x, q)
        anchors = contact_anchors(contacts, x, q)
        for name, value in _contact_energies(model, context, *points, *anchors).items():
            terms[name] = value.new_zeros(model.worlds).index_add_(0, contacts.world, value)
    return terms


def energy_terms(model: RigidModel, x, q, context: StepContext) -> dict[str, torch.Tensor]:
    terms = _body_terms(model, x, q, context)
    terms.update(_contact_terms(model, x, q, context))
    return terms


def energy(model: RigidModel, x, q, context: StepContext) -> torch.Tensor:
    """Step objective per world [W]."""
    return torch.stack(tuple(energy_terms(model, x, q, context).values())).sum(0)


def body_gradient(model: RigidModel, x, q, context: StepContext, objective=energy):
    """Derivative of the objective with respect to a body step at zero [N, 6], and the objective per world."""
    with torch.enable_grad():
        step = x.new_zeros((len(x), 6), requires_grad=True)
        # Differentiate on the tangent at the supplied pose. Renormalizing the base quaternion
        # here can create a spurious torque at the exact inertia target.
        q = q.detach()
        value = objective(model, x.detach() + quat_rotate(q, step[:, :3]), quat_mul(q, quat_exp(step[:, 3:])), context)
        (gradient,) = torch.autograd.grad(value.sum(), step)
    return gradient, value.detach()
