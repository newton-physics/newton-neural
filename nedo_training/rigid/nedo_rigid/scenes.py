# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Scene generator: chains of boxes with joints, free boxes and a ground plane, built as Newton models."""

import math
from dataclasses import dataclass, field

import newton
import numpy as np
import torch
import warp as wp

from .contact import NewtonCollider
from .model import FREE, from_newton
from .solver import Driver, RigidSim
from .turn import Turn, relative_turns, rotation_vectors

TRAIN_JOINTS = ("revolute", "prismatic", "ball", "fixed")
HELD_OUT_JOINTS = ("distance", "universal", "cylindrical", "planar", "rod")


@dataclass
class JointSpec:
    kind: str
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))
    lower: float = -np.inf
    upper: float = np.inf
    rod_ke: tuple = (3.0e3, 30.0)  # rod only: linear [N/m] and angular [N m/rad] spring


@dataclass
class WorldSpec:
    """A chain: root, then links joined in a row. The root is a kinematic body, or the world (root_half None)."""

    links: list  # half extents [3] of each link; the long axis is x
    joints: list  # JointSpec of each link to the body before it
    root_half: np.ndarray | None = None
    root_position: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    free: list = field(default_factory=list)  # half extents of free boxes
    loop: JointSpec | None = None  # closes the chain: end of the last link to `loop_to`
    loop_to: int = -1  # -1: a fixed point of the world; k: the start of link k
    floating: bool = False  # no root: the first link is a free body
    initial: list | None = None  # joint coordinates of the neutral pose (default: zero)
    density: float = 1000.0


def _unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _perpendicular(axis):
    other = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    first = _cross(axis, other)
    first /= np.linalg.norm(first)
    return first, _cross(axis, first)


def _cross(a, b):
    """The cross product of two vectors [3]; `numpy.cross` takes ten times as long for one pair."""
    return np.array((a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]))


def random_world(rng, *, joints=TRAIN_JOINTS, max_links=8, max_free=3, world_root=0.0, floating=0.0) -> WorldSpec:
    count = int(rng.integers(1, max_links + 1))
    links = [
        np.array([rng.uniform(0.06, 0.25), rng.uniform(0.03, 0.08), rng.uniform(0.03, 0.08)]) for _ in range(count)
    ]
    specs = []
    for _ in range(count):
        kind = str(rng.choice(joints))
        spec = JointSpec(kind, _unit(rng))
        if kind == "revolute" and rng.random() < 0.5:
            spec.lower, spec.upper = -rng.uniform(0.5, 2.0), rng.uniform(0.5, 2.0)
        if kind in ("prismatic", "cylindrical", "planar"):
            spec.lower, spec.upper = -rng.uniform(0.05, 0.2), rng.uniform(0.05, 0.2)
        if kind == "distance":
            spec.lower = rng.uniform(0.0, 0.1)
            spec.upper = spec.lower + rng.uniform(0.05, 0.3)
        if kind == "rod":
            spec.rod_ke = (
                float(np.exp(rng.uniform(math.log(1.0e3), math.log(3.0e4)))),
                float(np.exp(rng.uniform(math.log(10.0), math.log(300.0)))),
            )
        specs.append(spec)
    free = [rng.uniform(0.04, 0.15, size=3) for _ in range(int(rng.integers(0, max_free + 1)))]
    density = float(np.exp(rng.uniform(math.log(300.0), math.log(1500.0))))
    choice = rng.random()
    if choice < floating:  # no root: the first link is a free body
        return WorldSpec(
            links,
            specs,
            root_position=np.array([0.0, 0.0, rng.uniform(0.6, 2.2)]),
            free=free,
            density=density,
            floating=True,
        )
    if choice < floating + world_root:  # the chain hangs from a fixed point of the world, with no kinematic root body
        return WorldSpec(
            links, specs, root_position=np.array([0.0, 0.0, rng.uniform(0.6, 2.2)]), free=free, density=density
        )
    return WorldSpec(links, specs, root_half=np.full(3, rng.uniform(0.04, 0.08)), free=free, density=density)


def _anchors(spec: WorldSpec, index: int):
    """Joint anchors of link `index`: on the body before it and on the link, in their body frames."""
    if index == 0:
        parent = np.array([spec.root_half[0], 0.0, 0.0]) if spec.root_half is not None else spec.root_position
    else:
        parent = np.array([spec.links[index - 1][0], 0.0, 0.0])
    return parent, np.array([-spec.links[index][0], 0.0, 0.0])


def _dof(axis, lower=-np.inf, upper=np.inf):
    limited = np.isfinite(lower) or np.isfinite(upper)
    return newton.ModelBuilder.JointDofConfig(
        axis=tuple(axis),
        limit_lower=float(lower) if limited else -1.0e6,
        limit_upper=float(upper) if limited else 1.0e6,
    )


def _add_joint(builder, spec: JointSpec, parent, child, parent_anchor, child_anchor):
    frames = {
        "parent_xform": wp.transform(tuple(parent_anchor), wp.quat_identity()),
        "child_xform": wp.transform(tuple(child_anchor), wp.quat_identity()),
    }
    a = spec.axis
    b, c = _perpendicular(a)
    if spec.kind == "revolute":
        return builder.add_joint_d6(parent, child, angular_axes=[_dof(a, spec.lower, spec.upper)], **frames)
    if spec.kind == "prismatic":
        return builder.add_joint_d6(parent, child, linear_axes=[_dof(a, spec.lower, spec.upper)], **frames)
    if spec.kind == "ball":
        return builder.add_joint_ball(parent, child, **frames)
    if spec.kind == "fixed":
        return builder.add_joint_fixed(parent, child, **frames)
    if spec.kind == "universal":
        return builder.add_joint_d6(parent, child, angular_axes=[_dof(b), _dof(c)], **frames)
    if spec.kind == "cylindrical":
        return builder.add_joint_d6(
            parent, child, linear_axes=[_dof(a, spec.lower, spec.upper)], angular_axes=[_dof(a)], **frames
        )
    if spec.kind == "planar":
        return builder.add_joint_d6(
            parent,
            child,
            linear_axes=[_dof(b, spec.lower, spec.upper), _dof(c, spec.lower, spec.upper)],
            angular_axes=[_dof(a)],
            **frames,
        )
    if spec.kind == "distance":
        return builder.add_joint_distance(
            parent, child, min_distance=float(spec.lower), max_distance=float(spec.upper), **frames
        )
    if spec.kind == "rod":
        axes = np.eye(3)
        return builder.add_joint_d6(
            parent, child, linear_axes=[_dof(v) for v in axes], angular_axes=[_dof(v) for v in axes], **frames
        )
    raise ValueError(spec.kind)


def add_world(builder, spec: WorldSpec):
    """Add one world in its neutral pose. Returns the Newton joint ids of the rod joints."""
    config = newton.ModelBuilder.ShapeConfig(density=spec.density)
    joints, rods, links = [], [], []
    x, q = neutral_poses(spec)

    def pose(row):
        return wp.transform(tuple(x[row]), wp.quat(*q[row]))

    previous, row = -1, 0
    if spec.root_half is not None:
        previous = builder.add_link(xform=pose(0), is_kinematic=True)
        builder.add_shape_box(previous, hx=spec.root_half[0], hy=spec.root_half[1], hz=spec.root_half[2], cfg=config)
        joints.append(builder.add_joint_free(previous))
        row = 1
    for index, (half, joint) in enumerate(zip(spec.links, spec.joints, strict=False)):
        link = builder.add_link(xform=pose(row + index))
        builder.add_shape_box(link, hx=half[0], hy=half[1], hz=half[2], cfg=config)
        if index == 0 and spec.floating:
            joint_id = builder.add_joint_free(link)
        else:
            joint_id = _add_joint(builder, joint, previous, link, *_anchors(spec, index))
        joints.append(joint_id)
        if joint.kind == "rod":
            rods.append((joint_id, joint.rod_ke))
        previous = link
        links.append(link)
    if joints:
        builder.add_articulation(joints)
    if spec.loop is not None:
        end = np.array([spec.links[-1][0], 0.0, 0.0])
        if spec.loop_to < 0:
            anchor = x[-1] + Turn.from_quat(q[-1]).apply(end)
            _add_joint(builder, spec.loop, -1, links[-1], anchor, end)
        else:
            _add_joint(
                builder,
                spec.loop,
                links[spec.loop_to],
                links[-1],
                np.array([-spec.links[spec.loop_to][0], 0.0, 0.0]),
                end,
            )
    for half in spec.free:
        body = builder.add_body(xform=wp.transform((0.0, 1.0, 0.5), wp.quat_identity()))
        builder.add_shape_box(body, hx=half[0], hy=half[1], hz=half[2], cfg=config)
    return rods


def _joint_transform(spec: JointSpec, coordinates):
    """Rotation and translation of the child joint frame in the parent joint frame."""
    a = spec.axis
    if spec.kind == "revolute":
        return Turn.from_rotvec(a * coordinates[0]), np.zeros(3)
    if spec.kind == "prismatic":
        return Turn.identity(), a * coordinates[0]
    if spec.kind == "ball":
        return Turn.from_rotvec(coordinates[:3]), np.zeros(3)
    if spec.kind == "universal":
        b, c = _perpendicular(a)
        return Turn.from_rotvec(b * coordinates[0] + c * coordinates[1]), np.zeros(3)
    if spec.kind == "cylindrical":
        return Turn.from_rotvec(a * coordinates[1]), a * coordinates[0]
    if spec.kind == "planar":
        b, c = _perpendicular(a)
        return Turn.from_rotvec(a * coordinates[2]), b * coordinates[0] + c * coordinates[1]
    if spec.kind == "distance":
        return Turn.from_rotvec(coordinates[3:6]), coordinates[:3]
    if spec.kind == "rod" and len(coordinates) == 6:
        return Turn.from_rotvec(coordinates[3:]), coordinates[:3]
    return Turn.identity(), np.zeros(3)  # fixed, rod at rest


def _sample_coordinates(spec: JointSpec, rng, spread=1.0):
    """Joint coordinates and their rates."""

    def bounded(low, high, limit):
        low, high = max(low, -limit), min(high, limit)
        return rng.uniform(low, high)

    kind = spec.kind
    if kind == "revolute":
        return np.array([bounded(spec.lower, spec.upper, 1.5) * spread]), rng.normal(0.0, 1.5, 1)
    if kind == "prismatic":
        return np.array([bounded(spec.lower, spec.upper, 0.2) * spread]), rng.normal(0.0, 0.3, 1)
    if kind == "ball":
        return _unit(rng) * rng.uniform(0.0, 1.2) * spread, rng.normal(0.0, 1.5, 3)
    if kind == "universal":
        return rng.uniform(-1.0, 1.0, 2) * spread, rng.normal(0.0, 1.5, 2)
    if kind == "cylindrical":
        return np.array([bounded(spec.lower, spec.upper, 0.2), rng.uniform(-1.5, 1.5)]) * spread, rng.normal(
            0.0, 1.0, 2
        )
    if kind == "planar":
        return np.array(
            [bounded(spec.lower, spec.upper, 0.2), bounded(spec.lower, spec.upper, 0.2), rng.uniform(-1.5, 1.5)]
        ) * spread, rng.normal(0.0, 0.5, 3)
    if kind == "distance":
        length = rng.uniform(max(spec.lower, 0.0), spec.upper)
        return np.concatenate((_unit(rng) * length, _unit(rng) * rng.uniform(0.0, 1.0))), np.zeros(6)
    return np.zeros(0), np.zeros(0)


def chain_poses(spec: WorldSpec, root_rotation, root_position, coordinates):
    """Return positions [B, 3] and rotations (xyzw) [B, 4] of the root (if a body) and links."""
    positions, rotations = [], []
    rotation, position = root_rotation, np.asarray(root_position, dtype=float)
    if spec.root_half is not None:
        positions.append(position)
        rotations.append(rotation.as_quat())
    else:
        rotation, position = Turn.identity(), np.zeros(3)
    for index, (_half, joint) in enumerate(zip(spec.links, spec.joints, strict=False)):
        parent_anchor, child_anchor = _anchors(spec, index)
        if index == 0 and spec.floating:  # a free first link: `root_rotation` and `root_position` are its pose
            rotation, position = root_rotation, np.asarray(root_position, dtype=float)
            positions.append(position)
            rotations.append(rotation.as_quat())
            continue
        joint_rotation, joint_translation = _joint_transform(joint, coordinates[index])
        anchor = position + rotation.apply(parent_anchor + joint_translation)
        rotation = rotation * joint_rotation
        position = anchor - rotation.apply(child_anchor)
        positions.append(position)
        rotations.append(rotation.as_quat())
    return np.array(positions).reshape(-1, 3), np.array(rotations).reshape(-1, 4)


def neutral_poses(spec: WorldSpec):
    """Poses of the root (if a body) and the links at the initial joint coordinates."""
    initial = spec.initial if spec.initial is not None else [np.zeros(6) for _ in spec.joints]
    return chain_poses(spec, Turn.identity(), spec.root_position, initial)


def _velocities(positions0, rotations0, positions1, rotations1, epsilon):
    if not len(positions0):
        return np.zeros((0, 3)), np.zeros((0, 3))
    linear = (positions1 - positions0) / epsilon
    return linear, rotation_vectors(relative_turns(rotations0, rotations1)) / epsilon


def sample_state(spec: WorldSpec, rng, *, moving_root=True, spread=1.0, velocity=1.0):
    """A random start state of one world, and the path of its root.

    Returns x, q, v, w for the bodies of the world (root, links, free boxes) and the driver rows
    (amplitude, frequency, phase) [2, 6] of the root."""
    amplitude = np.zeros((2, 6))
    frequency = rng.uniform(0.2, 1.5, size=(2, 6))
    phase = rng.uniform(0.0, 2.0 * math.pi, size=(2, 6))
    if moving_root and spec.root_half is not None and rng.random() < 0.7:
        amplitude[:, :3] = rng.uniform(-0.3, 0.3, size=(2, 3)) * rng.uniform(0.0, 1.0)
        amplitude[:, 3:] = rng.uniform(-0.8, 0.8, size=(2, 3)) * rng.uniform(0.0, 1.0)
    epsilon = 1.0e-4
    drift = (amplitude * 2.0 * math.pi * frequency * np.cos(phase)).sum(0) * epsilon
    for attempt in range(20):
        moves = spec.root_half is not None or spec.floating  # a root body or a free first link: a random pose
        root_rotation = Turn.random(rng) if moves else Turn.identity()
        root_position = (
            np.array([0.0, 0.0, rng.uniform(0.4, 2.2) + 0.5 * (attempt // 5)]) if moves else spec.root_position
        )
        pairs = [_sample_coordinates(joint, rng, spread) for joint in spec.joints]
        coordinates = [pair[0] for pair in pairs]
        moved = [
            pair[0] + epsilon * velocity * pair[1]
            if joint.kind != "ball"
            else (Turn.from_rotvec(pair[0]) * Turn.from_rotvec(epsilon * velocity * pair[1])).as_rotvec()
            for pair, joint in zip(pairs, spec.joints, strict=False)
        ]
        x, q = chain_poses(spec, root_rotation, root_position, coordinates)
        if not moves or np.all(x[:, 2] > 0.2):
            break
    if spec.floating:  # the free first link starts with a random velocity
        drift = np.concatenate((rng.normal(0.0, 0.5, 3), rng.normal(0.0, 1.5, 3))) * velocity * epsilon
    x1, q1 = chain_poses(spec, root_rotation * Turn.from_rotvec(drift[3:]), root_position + drift[:3], moved)
    v, w = _velocities(x, q, x1, q1, epsilon)
    for _half in spec.free:
        x = np.concatenate((x, [[rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8), rng.uniform(0.2, 1.2)]]))
        q = np.concatenate((q, Turn.random(rng).as_quat()[None]))
        v = np.concatenate((v, rng.normal(0.0, 1.0, (1, 3)) * velocity))
        w = np.concatenate((w, rng.normal(0.0, 3.0, (1, 3)) * velocity))
    return x, q, v, w, (amplitude, frequency, phase)


def build_model(specs, *, device="cuda", ground=True, rigid_gap=0.03, **parameters):
    """Newton model and rigid model of a list of worlds."""
    builder = newton.ModelBuilder()
    builder.rigid_gap = rigid_gap
    if ground:
        builder.add_ground_plane()
    rods = []
    for spec in specs:
        builder.begin_world()
        rods += add_world(builder, spec)
        builder.end_world()
    newton_model = builder.finalize(device=device)
    model = from_newton(newton_model, device=device, **parameters)
    if rods:
        active = newton_model.joint_enabled.numpy() & (newton_model.joint_type.numpy() != FREE)
        kept = np.cumsum(active) - 1
        for joint_id, (linear, angular) in rods:
            if not active[joint_id]:
                continue
            rows = model.dof_joint == int(kept[joint_id])
            model.dof_ke[rows] = torch.where(model.dof_angular[rows], angular, linear).to(model.dof_ke.dtype)
    return newton_model, model


DAMPING_CAP = 5.0e5  # largest damping value in Newton's rigid examples (basic_shapes, contact) [N s/m]


def sample_damping(rng, share, time_range, k_lin, k_ang, k_contact):
    """Damping values of one world (joint translation, joint rotation, contact), as Newton VBD's absolute values.

    With the probability `share` the joints get a damper, and with the same probability (drawn separately) the
    contacts. A damper is the stiffness times a damping time, log-uniform in `time_range` [s], not above DAMPING_CAP."""

    def time():
        return float(np.exp(rng.uniform(math.log(time_range[0]), math.log(time_range[1]))))

    joint = time() if rng.random() < share else 0.0
    contact = time() if rng.random() < share else 0.0
    return min(joint * k_lin, DAMPING_CAP), min(joint * k_ang, DAMPING_CAP), min(contact * k_contact, DAMPING_CAP)


def _upload(arrays, dtype, device):
    """The host arrays of a dict on the device, with one copy for all of them."""
    arrays = {name: np.asarray(value, dtype) for name, value in arrays.items()}
    packed = torch.from_numpy(np.concatenate([value.ravel() for value in arrays.values()])).to(device)
    parts = packed.split([value.size for value in arrays.values()])
    return {name: part.reshape(value.shape) for (name, value), part in zip(arrays.items(), parts, strict=False)}


class Pool:
    """Batched random chains. Topology and shapes are fixed; states and parameters are resampled."""

    def __init__(
        self,
        network,
        *,
        worlds: int,
        seed: int,
        device="cuda",
        joints=TRAIN_JOINTS,
        budgets=(10, 20, 30),
        dt_range=None,
        timesteps=(1.0 / 120.0, 1.0 / 240.0),
        k_lin=(3.0e3, 1.0e5),
        k_ang=(30.0, 1.0e3),
        k_contact=(1.0e4, 1.0e5),
        friction=(0.2, 1.0),
        world_root=0.0,
        floating=0.0,
        drives=0.0,
        damping=0.0,
        damping_time=(1.0e-4, 0.2),
        pulse_worlds=0,
    ):
        """`drives`: share of the worlds that get a position drive (and, half of them, an armature) on their joint
        coordinates at each reset."""
        self.rng = np.random.default_rng(seed)
        self.specs = [
            random_world(self.rng, joints=joints, world_root=world_root, floating=floating) for _ in range(worlds)
        ]
        if not 0 <= pulse_worlds <= worlds:
            raise ValueError("pulse_worlds must fit in the chain pool")
        self.pulse_worlds = pulse_worlds
        for i in range(pulse_worlds):
            self.specs[i] = WorldSpec([], [], free=[self.rng.uniform(0.04, 0.15, 3)])
        self.budgets, self.drives = budgets, drives
        self.ranges = {
            "dt_range": dt_range,
            "timesteps": None if dt_range else timesteps,
            "k_lin": k_lin,
            "k_ang": k_ang,
            "k_contact": k_contact,
            "friction": friction,
            "drives": drives,
            "damping": damping,
            "damping_time": damping_time,
        }
        self.newton_model, self.model = build_model(self.specs, device=device)
        model = self.model
        if damping > 0.0:
            model.kd_lin, model.kd_ang, model.kd_contact = (torch.zeros_like(model.k_lin) for _ in range(3))
        dof_world = model.joint_world[model.dof_joint]
        self.dof_offsets = np.concatenate(
            ([0], np.cumsum(np.bincount(dof_world.cpu().numpy(), minlength=worlds)))
        ).tolist()
        self.rod_ke = model.dof_ke.clone()  # the springs of the soft joints; a drive goes on the other coordinates
        # host copies of what a reset reads, so that the sampling loop makes no device call
        self.host_rod_ke, self.host_angular = self.rod_ke.cpu().numpy(), model.dof_angular.cpu().numpy()
        self.host_hard = self.host_rod_ke == 0.0
        self.hard = self.rod_ke == 0.0
        if drives > 0.0:
            model.dof_armature = torch.zeros_like(model.dof_ke)
        kinematic = model.kinematic.nonzero().flatten()
        zeros = torch.zeros((len(kinematic), 2, 6), device=device)
        identity = torch.zeros((len(kinematic), 4), device=device)
        identity[:, 3] = 1.0
        self.driver = Driver(
            kinematic, torch.zeros((len(kinematic), 3), device=device), identity, zeros, zeros.clone(), zeros.clone()
        )
        self.driver_row = {int(model.world[body]): row for row, body in enumerate(kinematic.tolist())}
        self.collider = NewtonCollider(self.newton_model, model)
        self.sim = RigidSim(model, network, collider=self.collider, driver=self.driver)
        self.offsets = torch.cat((model.lengths.new_zeros(1), model.lengths.cumsum(0))).tolist()
        self.steps_left = torch.zeros(worlds, dtype=torch.int64)
        self.resets = 0
        self.target_offset = torch.zeros_like(model.dof_ke)
        if pulse_worlds:
            model.body_wrench = model.mass.new_zeros((model.bodies, 6))
            self.pulse = model.body_wrench[:pulse_worlds].clone()
            self.load_time = model.timestep[:pulse_worlds].clone()
            self.host_mass, self.host_inertia = (
                model.mass[:pulse_worlds].cpu().numpy(),
                model.inertia[:pulse_worlds].cpu().numpy(),
            )
            model.gravity[:pulse_worlds] = 0

    def apply_pulses(self):
        n = self.pulse_worlds
        self.model.body_wrench[:n] = self.pulse * (self.sim.time[:n] >= self.load_time)[:, None]

    def reset(self, worlds, horizons):
        """New start state, parameters and horizon for the given world indices.

        The loop draws every number on the host, in one fixed order, and writes nothing to the device. One packed
        upload follows: a reset costs the same number of device calls for one world and for all worlds."""
        worlds = list(worlds)
        sim, model, rng, device = self.sim, self.model, self.rng, self.model.world.device
        f32 = np.float32

        def log_uniform(low, high):
            return f32(np.exp(rng.uniform(math.log(low), math.log(high))))

        ranges = self.ranges
        state, drivers, scalars, budgets, drives, pulses = [], [], [], [], [], []
        for world in worlds:
            if world < self.pulse_worlds:
                half = self.specs[world].free[0]
                x = np.array([[0.0, 0.0, np.linalg.norm(half) + rng.uniform(0.01, 0.15)]])
                q = Turn.random(rng).as_quat()[None]
                v = w = np.zeros((1, 3))
            else:
                x, q, v, w, path = sample_state(self.specs[world], rng)
            state.append(np.concatenate((x, q, v, w), axis=1))
            row = self.driver_row.get(world)
            if row is not None:
                drivers.append((row, np.concatenate((x[0], q[0], *(part.ravel() for part in path)))))
            dt_range = ranges["dt_range"]
            timestep = f32(rng.uniform(*dt_range) if dt_range else rng.choice(ranges["timesteps"]))
            k_lin, k_ang, k_contact = (
                log_uniform(*ranges["k_lin"]),
                log_uniform(*ranges["k_ang"]),
                log_uniform(*ranges["k_contact"]),
            )
            friction = rng.uniform(*ranges["friction"])
            damping = (0.0, 0.0, 0.0)
            if model.kd_lin is not None:  # the dampers follow the float32 stiffness that the model holds
                damping = sample_damping(
                    rng, ranges["damping"], ranges["damping_time"], float(k_lin), float(k_ang), float(k_contact)
                )
            scalars.append((timestep, k_lin, k_ang, k_contact, friction, *damping))
            dof = slice(self.dof_offsets[world], self.dof_offsets[world + 1])
            if self.drives > 0.0 and dof.stop > dof.start:
                # A position drive towards a point near the start coordinate, as a robot holds a pose.
                hard, angular = self.host_hard[dof], self.host_angular[dof]
                ke = np.zeros(dof.stop - dof.start, f32)
                kd, armature = ke, ke
                if rng.random() < self.drives:
                    ke = np.where(angular, log_uniform(10.0, 2000.0), log_uniform(1.0e3, 1.0e5)) * hard
                    kd = ke * log_uniform(0.005, 0.1)
                    if rng.random() < 0.5:
                        armature = hard * log_uniform(1.0e-3, 0.1)
                offset = rng.uniform(-0.3, 0.3, dof.stop - dof.start).astype(f32)
                target_offset = np.where(angular, offset, f32(0.1) * offset) * hard
                drives.append(
                    (dof, np.stack((np.where(hard, ke, self.host_rod_ke[dof]), kd, armature, target_offset), 1))
                )
            budgets.append(int(rng.choice(self.budgets)))
            self.steps_left[world] = int(rng.choice(horizons))
            if world < self.pulse_worlds:
                rest = int(rng.choice([1, 5, 50]))
                self.steps_left[world] += rest
                acceleration = rng.normal(0, 4, 3)
                acceleration[2] = -rng.uniform(5, 30)
                force = self.host_mass[world] * acceleration.astype(f32)
                torque = self.host_inertia[world] @ rng.normal(0, 15, 3).astype(f32)
                pulses.append((world, np.concatenate((force, torque, [f32(rest - 0.5) * timestep]))))
        if worlds:
            arrays = {"state": np.concatenate(state), "scalars": np.array(scalars)}
            indices = {
                "world": np.array(worlds),
                "budget": np.array(budgets),
                "body": np.concatenate([np.arange(self.offsets[world], self.offsets[world + 1]) for world in worlds]),
            }
            for name, rows in (("driver", drivers), ("pulse", pulses)):
                if rows:
                    indices[name], arrays[name] = (
                        np.array([row for row, _ in rows]),
                        np.stack([value for _, value in rows]),
                    )
            if drives:
                indices["dof"] = np.concatenate([np.arange(dof.start, dof.stop) for dof, _ in drives])
                arrays["dof"] = np.concatenate([value for _, value in drives])
            arrays, indices = _upload(arrays, np.float32, device), _upload(indices, np.int64, device)

            def write(index, values, *targets):
                """Columns of `values` go to the rows `index` of the targets, in order."""
                widths = [target[0].numel() for target in targets]
                for target, part in zip(targets, values.split(widths, dim=1), strict=False):
                    target[index] = part.reshape(-1, *target.shape[1:]).to(target.dtype)

            world = indices["world"]
            write(indices["body"], arrays["state"], sim.x, sim.q, sim.v, sim.w)
            write(
                world,
                arrays["scalars"][:, :5],
                model.timestep,
                model.k_lin,
                model.k_ang,
                model.k_contact,
                model.friction,
            )
            if model.kd_lin is not None:
                write(world, arrays["scalars"][:, 5:], model.kd_lin, model.kd_ang, model.kd_contact)
            sim.time[world] = 0.0
            sim.budget[world] = indices["budget"].to(sim.budget.dtype)
            if "driver" in arrays:
                driver = self.driver
                write(
                    indices["driver"],
                    arrays["driver"],
                    driver.position,
                    driver.rotation,
                    driver.amplitude,
                    driver.frequency,
                    driver.phase,
                )
            if "dof" in arrays:
                write(indices["dof"], arrays["dof"], model.dof_ke, model.dof_kd, model.dof_armature, self.target_offset)
            if "pulse" in arrays:
                write(indices["pulse"], arrays["pulse"], self.pulse, self.load_time)
                model.body_wrench[indices["pulse"]] = 0
        if worlds:
            mask = torch.zeros(model.worlds, dtype=torch.bool, device=device)
            mask[world] = True
            # A drive holds a point near the start coordinate: the target of the hard coordinates follows the new state.
            sim.restart(mask, (self.target_offset, self.hard) if self.drives > 0.0 and len(model.dof_joint) else None)
            self.resets += len(worlds)
