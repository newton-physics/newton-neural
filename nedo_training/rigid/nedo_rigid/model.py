# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Rigid bodies and joints as packed tensors. All worlds of a batch are in one flat list of bodies."""

from dataclasses import dataclass, fields, replace

import numpy as np
import torch

from .baseline import body_object_ids
from .lie import quat_rotate

# Newton joint types (newton.JointType).
PRISMATIC, REVOLUTE, BALL, FIXED, FREE, DISTANCE, D6, ROD = 0, 1, 2, 3, 4, 5, 6, 7
_LIMIT_NONE = 1.0e5


@dataclass
class RigidModel:
    """Body frames have their origin at the centre of mass. Index `bodies` in a joint or contact means the world."""

    # bodies [N]
    world: torch.Tensor  # world index of each body, sorted
    lengths: torch.Tensor  # bodies per world [W]
    mass: torch.Tensor
    inertia: torch.Tensor  # [N, 3, 3], body frame, about the centre of mass
    kinematic: torch.Tensor  # bool; a kinematic body follows a prescribed pose and is a pinned node
    com: torch.Tensor  # centre of mass in Newton's body frame [N, 3]
    # joints [J]
    joint_parent: torch.Tensor
    joint_child: torch.Tensor
    joint_world: torch.Tensor
    joint_xp: torch.Tensor  # anchor in the parent body frame (world frame for the world) [J, 3]
    joint_qp: torch.Tensor
    joint_xc: torch.Tensor
    joint_qc: torch.Tensor
    joint_free_lin: torch.Tensor  # sum of a a^T over the free linear axes, in the parent joint frame [J, 3, 3]
    joint_free_ang: torch.Tensor
    joint_distance: torch.Tensor  # bool: distance joint
    joint_distance_lo: torch.Tensor
    joint_distance_hi: torch.Tensor
    # joint coordinates with a limit or a drive [D]
    dof_joint: torch.Tensor
    dof_angular: torch.Tensor  # bool
    dof_axis: torch.Tensor
    dof_lo: torch.Tensor
    dof_hi: torch.Tensor
    dof_ke: torch.Tensor  # drive stiffness
    dof_kd: torch.Tensor  # drive damping
    dof_target: torch.Tensor
    # per world [W]
    gravity: torch.Tensor  # [W, 3]
    timestep: torch.Tensor
    k_lin: torch.Tensor  # joint spring on constrained translations [N/m]
    k_ang: torch.Tensor  # joint spring on constrained rotations [N m/rad]
    k_contact: torch.Tensor  # contact stiffness of the cubic law [N/m]
    friction: torch.Tensor
    # network graph over bodies: the pairs of bodies that a joint connects [M, 2]
    pairs: torch.Tensor
    object_ids: torch.Tensor | None = None
    contact_radius: float | torch.Tensor = 0.005  # one value, or one per world [W]
    friction_velocity: float = 0.01
    # Joint armature [D]: an inertia on the joint coordinate (kg m^2 for a rotation, kg for a translation). None: no
    # term.
    dof_limit_ke: torch.Tensor | None = None
    dof_limit_kd: torch.Tensor | None = None
    dof_armature: torch.Tensor | None = None
    # Rod joints of Newton (the cable joint) [R]: an elastic joint with Newton VBD's strain measure. None: no rod joint.
    rod_joint: torch.Tensor | None = None  # index into the joints
    rod_ke: torch.Tensor | None = None  # [R, 6]: shear x, shear y, stretch [N/m]; bend x, bend y, twist [N m/rad]
    rod_kd: torch.Tensor | None = None  # [R, 6] damping on the strain rate
    rod_rest: torch.Tensor | None = None  # [R, 3]: bend x, bend y and twist of the rest shape
    # Dahl friction of Newton VBD's rod joint (bend and twist hysteresis). None: no friction.
    rod_dahl_eps: torch.Tensor | None = None  # [R] largest persistent strain [rad]; the stress envelope is ke * eps
    rod_dahl_tau: torch.Tensor | None = None  # [R] memory length in strain units [rad]
    # External force and torque on each body [N, 6], world axes, torque about the centre of mass. None: no term.
    body_wrench: torch.Tensor | None = None
    # Damping of Newton VBD's rigid solver, per world [W], absolute values. None: no term.
    kd_lin: torch.Tensor | None = None  # on the rate of the constrained joint translations and limits [N s/m]
    kd_ang: torch.Tensor | None = None  # on the rate of the constrained joint rotations and limits [N m s/rad]
    kd_contact: torch.Tensor | None = None  # on the approach rate of a contact that is loaded [N s/m]

    @property
    def bodies(self) -> int:
        return len(self.world)

    @property
    def worlds(self) -> int:
        return len(self.lengths)

    def to(self, device=None, dtype=None) -> "RigidModel":
        values = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, torch.Tensor):
                value = value.to(device=device, dtype=dtype if value.is_floating_point() else None)
            values[item.name] = value
        return RigidModel(**values)

    def with_values(self, **values) -> "RigidModel":
        return replace(self, **values)


def from_newton(
    model, *, device="cuda", timestep=1.0 / 240.0, k_lin=1.0e5, k_ang=1.0e3, k_contact=3.0e4, friction=0.5
) -> RigidModel:
    """Read bodies and joints from a finalized Newton model. Free joints give no term."""

    def array(name):
        return getattr(model, name).numpy()

    world = np.maximum(array("body_world"), 0).astype(np.int64)
    if np.any(np.diff(world) < 0):
        raise ValueError("bodies must be sorted by world")
    worlds = int(world.max()) + 1 if len(world) else 1
    bodies = len(world)
    com = array("body_com").astype(np.float64)
    # Newton's cable examples pin a body with a zero mass instead of the kinematic flag.
    kinematic = ((array("body_flags") & 2) != 0) | (array("body_mass") <= 0.0)
    joint_type, parent, child = array("joint_type"), array("joint_parent"), array("joint_child")
    x_p, x_c = array("joint_X_p").astype(np.float64), array("joint_X_c").astype(np.float64)
    axis, dims, start = array("joint_axis").astype(np.float64), array("joint_dof_dim"), array("joint_qd_start")
    lower, upper = array("joint_limit_lower"), array("joint_limit_upper")
    keep = np.flatnonzero(array("joint_enabled") & (joint_type != FREE))
    for j in keep:
        if joint_type[j] not in (PRISMATIC, REVOLUTE, BALL, FIXED, DISTANCE, D6, ROD):
            raise NotImplementedError(f"joint type {joint_type[j]}")
    joints = len(keep)
    free_lin, free_ang = np.zeros((joints, 3, 3)), np.zeros((joints, 3, 3))
    distance, distance_lo, distance_hi = np.zeros(joints, bool), np.zeros(joints), np.zeros(joints)
    dof = {"joint": [], "angular": [], "axis": [], "lo": [], "hi": []}
    rod = {"joint": [], "ke": [], "kd": []}
    target_ke, target_kd = array("joint_target_ke"), array("joint_target_kd")
    xp, xc = x_p[keep].copy(), x_c[keep].copy()
    for row, j in enumerate(keep):
        if parent[j] >= 0:
            xp[row, :3] -= com[parent[j]]
        xc[row, :3] -= com[child[j]]
        linear, angular = int(dims[j][0]), int(dims[j][1])
        if joint_type[j] == DISTANCE:
            distance[row] = True
            lo, hi = lower[start[j]], upper[start[j]]
            distance_lo[row] = max(0.0, lo)
            distance_hi[row] = hi if hi >= 0 else np.inf
            free_lin[row] = free_ang[row] = np.eye(3)
            continue
        if joint_type[j] == ROD:
            # Newton 1.8 stores the six material axes in strain order, X/Y/Z for
            # shear/shear/stretch and X/Y/Z for bend/bend/twist.
            free_lin[row] = free_ang[row] = np.eye(3)
            rod["joint"].append(row)
            rod["ke"].append(target_ke[start[j] : start[j] + 6])
            rod["kd"].append(target_kd[start[j] : start[j] + 6])
            continue
        for k in range(linear + angular):
            a = axis[start[j] + k]
            is_angular = k >= linear
            (free_ang if is_angular else free_lin)[row] += np.outer(a, a)
            dof["joint"].append(row)
            dof["angular"].append(is_angular)
            dof["axis"].append(a)
            lo, hi = float(lower[start[j] + k]), float(upper[start[j] + k])
            limited = joint_type[j] != BALL and (lo > -_LIMIT_NONE or hi < _LIMIT_NONE)
            dof["lo"].append(lo if limited else -np.inf)
            dof["hi"].append(hi if limited else np.inf)
    pairs = np.array([(parent[j], child[j]) for j in keep if parent[j] >= 0], dtype=np.int64).reshape(-1, 2)
    # Kinematic rows never contribute to inertia, but the batched free-motion solve includes them.
    inertia = array("body_inertia").reshape(-1, 3, 3).copy()
    inertia[kinematic] = np.eye(3)
    finite = np.isfinite(inertia).all(axis=(1, 2))
    valid = finite.copy()
    valid[finite] = np.linalg.eigvalsh(inertia[finite].astype(np.float64))[:, 0] > 0
    if not valid.all():
        bad = np.flatnonzero(~valid)
        raise ValueError(f"Invalid dynamic inertia for bodies {bad.tolist()} in worlds {world[bad].tolist()}")

    def f32(value):
        return torch.as_tensor(np.asarray(value), dtype=torch.float32, device=device)

    def i64(value):
        return torch.as_tensor(np.asarray(value, dtype=np.int64), device=device)

    def boolean(value):
        return torch.as_tensor(np.asarray(value, dtype=bool), device=device)

    def per_world(value):
        return torch.full((worlds,), float(value), dtype=torch.float32, device=device)

    gravity = array("gravity").astype(np.float64).reshape(-1, 3)
    if len(gravity) < worlds:
        gravity = np.broadcast_to(gravity, (worlds, 3)).copy()
    else:
        gravity = gravity[:worlds]
    rods = {}
    if rod["joint"]:
        rods = {"rod_joint": i64(rod["joint"]), "rod_ke": f32(rod["ke"]), "rod_kd": f32(rod["kd"])}

    articulation = array("joint_articulation") if model.joint_articulation is not None else None
    object_ids = body_object_ids(world, parent, child, articulation)
    result = RigidModel(
        world=i64(world),
        lengths=i64(np.bincount(world, minlength=worlds)),
        mass=f32(array("body_mass")),
        inertia=f32(inertia),
        kinematic=boolean(kinematic),
        com=f32(com),
        object_ids=i64(object_ids),
        joint_parent=i64([parent[j] if parent[j] >= 0 else bodies for j in keep]),
        joint_child=i64(child[keep]),
        joint_world=i64(world[child[keep]]),
        joint_xp=f32(xp[:, :3]),
        joint_qp=f32(xp[:, 3:]),
        joint_xc=f32(xc[:, :3]),
        joint_qc=f32(xc[:, 3:]),
        joint_free_lin=f32(free_lin),
        joint_free_ang=f32(free_ang),
        joint_distance=boolean(distance),
        joint_distance_lo=f32(distance_lo),
        joint_distance_hi=f32(distance_hi),
        dof_joint=i64(dof["joint"]),
        dof_angular=boolean(dof["angular"]),
        dof_axis=f32(np.reshape(dof["axis"], (-1, 3))),
        dof_lo=f32(dof["lo"]),
        dof_hi=f32(dof["hi"]),
        dof_ke=torch.zeros(len(dof["joint"]), device=device),
        dof_kd=torch.zeros(len(dof["joint"]), device=device),
        dof_target=torch.zeros(len(dof["joint"]), device=device),
        gravity=f32(gravity),
        timestep=per_world(timestep),
        k_lin=per_world(k_lin),
        k_ang=per_world(k_ang),
        k_contact=per_world(k_contact),
        friction=per_world(friction),
        pairs=i64(pairs),
        **rods,
    )
    if rods:
        # A bent or twisted initialization can differ from the authored rest rotation.
        from .energy import rod_bend_twist  # noqa: PLC0415 - energy imports RigidModel

        starts = array("joint_q_start")[keep[rod["joint"]]]
        rotations = f32(array("joint_rest_q")[starts[:, None] + np.arange(3, 7)])
        result.rod_rest = rod_bend_twist(rotations / rotations.norm(dim=-1, keepdim=True))
    return result


def newton_poses(model, device="cuda"):
    """Centre-of-mass positions and rotations [N, 3], [N, 4] of the Newton model's start state."""
    body_q = torch.as_tensor(model.body_q.numpy(), dtype=torch.float32, device=device)
    com = torch.as_tensor(model.body_com.numpy(), dtype=torch.float32, device=device)

    return body_q[:, :3] + quat_rotate(body_q[:, 3:], com), body_q[:, 3:].clone()


def dof_map(newton_model):
    """Bank columns use Newton order, including disabled joints. Select active columns when packing the pool."""
    joint_type = newton_model.joint_type.numpy()
    dims, qd_start, q_start = (
        newton_model.joint_dof_dim.numpy(),
        newton_model.joint_qd_start.numpy(),
        newton_model.joint_q_start.numpy(),
    )
    dofs, coords = [], []
    for j in range(len(joint_type)):
        if joint_type[j] in (FREE, DISTANCE, ROD):
            continue
        for k in range(int(dims[j][0]) + int(dims[j][1])):
            dofs.append(qd_start[j] + k)
            coords.append(q_start[j] + k)  # equal layout for joints with one coordinate per dof
    return np.array(dofs, dtype=np.int64), np.array(coords, dtype=np.int64)


def world_mass(model: RigidModel) -> torch.Tensor:
    """Mass [W] of the heaviest group of bodies that joints connect, per world. Free bodies do not add up."""
    group = np.arange(model.bodies + 1)

    def root(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for a, b in zip(model.joint_parent.tolist(), model.joint_child.tolist(), strict=False):
        if a < model.bodies:  # a joint to the world does not connect two bodies
            group[root(a)] = root(b)
    roots = torch.tensor([root(i) for i in range(model.bodies)], dtype=torch.int64)
    mass, world, moving = model.mass.cpu(), model.world.cpu(), ~model.kinematic.cpu()
    group_mass = torch.zeros(model.bodies).index_add(0, roots[moving], mass[moving])
    return torch.zeros(model.worlds).index_reduce(0, world, group_mass[roots], "amax", include_self=True)


def stiffness_rule(mass: torch.Tensor, gravity=9.81, sag=2.5e-4):
    """Joint and contact stiffness from the mass of the heaviest articulation of a world (see `world_mass`).

    A joint spring that carries that full weight stretches by `sag` (0.25 mm). The rotation spring is the
    translation spring times (0.1 m)^2. The contact stiffness is LeCO's 3e4 N/m for a world up to 5 kg and grows in
    proportion above that. Reason: with springs that are weak against the body mass the network is unstable
    (found on the 50 kg ANYmal D with the springs of the 2.5 kg DR Legs)."""
    k_lin = (mass * gravity / sag).clamp_min(1.0e4)
    return k_lin, k_lin / 100.0, 3.0e4 * (mass / 5.0).clamp_min(1.0)
