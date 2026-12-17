# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The chain pool reset of the original rigid trainer: SciPy rotations and one device write per value and world.

``Pool.reset`` draws the same numbers, composes the rotations in Python floats and uploads the values once.
These copies are the reference of its test.
"""

import math

import numpy as np
import torch
from nedo_rigid.energy import dof_coordinates, joint_coordinates
from nedo_rigid.scenes import JointSpec, WorldSpec, _anchors, _sample_coordinates, sample_damping
from scipy.spatial.transform import Rotation


def _perpendicular(axis):
    other = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    first = np.cross(axis, other)
    first /= np.linalg.norm(first)
    return first, np.cross(axis, first)


def _joint_transform(spec: JointSpec, coordinates):
    """Rotation and translation of the child joint frame in the parent joint frame."""
    a = spec.axis
    if spec.kind == "revolute":
        return Rotation.from_rotvec(a * coordinates[0]), np.zeros(3)
    if spec.kind == "prismatic":
        return Rotation.identity(), a * coordinates[0]
    if spec.kind == "ball":
        return Rotation.from_rotvec(coordinates[:3]), np.zeros(3)
    if spec.kind == "universal":
        b, c = _perpendicular(a)
        return Rotation.from_rotvec(b * coordinates[0] + c * coordinates[1]), np.zeros(3)
    if spec.kind == "cylindrical":
        return Rotation.from_rotvec(a * coordinates[1]), a * coordinates[0]
    if spec.kind == "planar":
        b, c = _perpendicular(a)
        return Rotation.from_rotvec(a * coordinates[2]), b * coordinates[0] + c * coordinates[1]
    if spec.kind == "distance":
        return Rotation.from_rotvec(coordinates[3:6]), coordinates[:3]
    if spec.kind == "rod" and len(coordinates) == 6:
        return Rotation.from_rotvec(coordinates[3:]), coordinates[:3]
    return Rotation.identity(), np.zeros(3)  # fixed, rod at rest


def chain_poses(spec: WorldSpec, root_rotation, root_position, coordinates):
    """Return positions [B, 3] and rotations (xyzw) [B, 4] of the root (if a body) and links."""
    positions, rotations = [], []
    rotation, position = root_rotation, np.asarray(root_position, dtype=float)
    if spec.root_half is not None:
        positions.append(position)
        rotations.append(rotation.as_quat())
    else:
        rotation, position = Rotation.identity(), np.zeros(3)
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
    return chain_poses(spec, Rotation.identity(), spec.root_position, initial)


def _velocities(positions0, rotations0, positions1, rotations1, epsilon):
    if not len(positions0):
        return np.zeros((0, 3)), np.zeros((0, 3))
    linear = (positions1 - positions0) / epsilon
    angular = (Rotation.from_quat(rotations0).inv() * Rotation.from_quat(rotations1)).as_rotvec() / epsilon
    return linear, angular.reshape(-1, 3)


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
        root_rotation = Rotation.random(random_state=rng) if moves else Rotation.identity()
        root_position = (
            np.array([0.0, 0.0, rng.uniform(0.4, 2.2) + 0.5 * (attempt // 5)]) if moves else spec.root_position
        )
        pairs = [_sample_coordinates(joint, rng, spread) for joint in spec.joints]
        coordinates = [pair[0] for pair in pairs]
        moved = [
            pair[0] + epsilon * velocity * pair[1]
            if joint.kind != "ball"
            else (Rotation.from_rotvec(pair[0]) * Rotation.from_rotvec(epsilon * velocity * pair[1])).as_rotvec()
            for pair, joint in zip(pairs, spec.joints, strict=False)
        ]
        x, q = chain_poses(spec, root_rotation, root_position, coordinates)
        if not moves or np.all(x[:, 2] > 0.2):
            break
    if spec.floating:  # the free first link starts with a random velocity
        drift = np.concatenate((rng.normal(0.0, 0.5, 3), rng.normal(0.0, 1.5, 3))) * velocity * epsilon
    x1, q1 = chain_poses(spec, root_rotation * Rotation.from_rotvec(drift[3:]), root_position + drift[:3], moved)
    v, w = _velocities(x, q, x1, q1, epsilon)
    for _half in spec.free:
        x = np.concatenate((x, [[rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8), rng.uniform(0.2, 1.2)]]))
        q = np.concatenate((q, Rotation.random(random_state=rng).as_quat()[None]))
        v = np.concatenate((v, rng.normal(0.0, 1.0, (1, 3)) * velocity))
        w = np.concatenate((w, rng.normal(0.0, 3.0, (1, 3)) * velocity))
    return x, q, v, w, (amplitude, frequency, phase)


def reset_world_by_world(self, worlds, horizons):
    """New start state, parameters and horizon for the given world indices."""
    sim, model, rng, device = self.sim, self.model, self.rng, self.model.world.device

    def log_uniform(low, high):
        return float(np.exp(rng.uniform(math.log(low), math.log(high))))

    for world in worlds:
        if world < self.pulse_worlds:
            half = self.specs[world].free[0]
            x = np.array([[0.0, 0.0, np.linalg.norm(half) + rng.uniform(0.01, 0.15)]])
            q = Rotation.random(random_state=rng).as_quat()[None]
            v = w = np.zeros((1, 3))
        else:
            x, q, v, w, (amplitude, frequency, phase) = sample_state(self.specs[world], rng)
        rows = slice(self.offsets[world], self.offsets[world + 1])

        def as_tensor(value):
            return torch.as_tensor(value, dtype=torch.float32, device=device)

        sim.x[rows], sim.q[rows], sim.v[rows], sim.w[rows] = as_tensor(x), as_tensor(q), as_tensor(v), as_tensor(w)
        row = self.driver_row.get(world)
        if row is not None:
            self.driver.position[row], self.driver.rotation[row] = as_tensor(x[0]), as_tensor(q[0])
            self.driver.amplitude[row], self.driver.frequency[row], self.driver.phase[row] = (
                as_tensor(amplitude),
                as_tensor(frequency),
                as_tensor(phase),
            )
        dt_range = self.ranges["dt_range"]
        model.timestep[world] = float(rng.uniform(*dt_range) if dt_range else rng.choice(self.ranges["timesteps"]))
        model.k_lin[world] = log_uniform(*self.ranges["k_lin"])
        model.k_ang[world] = log_uniform(*self.ranges["k_ang"])
        model.k_contact[world] = log_uniform(*self.ranges["k_contact"])
        model.friction[world] = rng.uniform(*self.ranges["friction"])
        if model.kd_lin is not None:
            model.kd_lin[world], model.kd_ang[world], model.kd_contact[world] = sample_damping(
                rng,
                self.ranges["damping"],
                self.ranges["damping_time"],
                float(model.k_lin[world]),
                float(model.k_ang[world]),
                float(model.k_contact[world]),
            )
        dof = slice(self.dof_offsets[world], self.dof_offsets[world + 1])
        if self.drives > 0.0 and dof.stop > dof.start:
            # A position drive towards a point near the start coordinate, as a robot holds a pose.
            hard = self.rod_ke[dof] == 0.0
            angular = model.dof_angular[dof]
            ke = torch.zeros_like(model.dof_ke[dof])
            kd, armature = ke.clone(), ke.clone()
            if rng.random() < self.drives:
                ke = torch.where(angular, log_uniform(10.0, 2000.0), log_uniform(1.0e3, 1.0e5)) * hard
                kd = ke * log_uniform(0.005, 0.1)
                if rng.random() < 0.5:
                    armature = hard * log_uniform(1.0e-3, 0.1)
            model.dof_ke[dof], model.dof_kd[dof], model.dof_armature[dof] = (
                torch.where(hard, ke, self.rod_ke[dof]),
                kd,
                armature,
            )
            offset = torch.as_tensor(rng.uniform(-0.3, 0.3, dof.stop - dof.start), dtype=torch.float32, device=device)
            self.target_offset[dof] = torch.where(angular, offset, 0.1 * offset) * hard
        sim.time[world] = 0.0
        sim.budget[world] = int(rng.choice(self.budgets))
        self.steps_left[world] = int(rng.choice(horizons))
        if world < self.pulse_worlds:
            rest = int(rng.choice([1, 5, 50]))
            self.steps_left[world] += rest
            self.load_time[world] = (rest - 0.5) * model.timestep[world]
            acceleration = rng.normal(0, 4, 3)
            acceleration[2] = -rng.uniform(5, 30)
            self.pulse[world, :3] = model.mass[world] * as_tensor(acceleration)
            self.pulse[world, 3:] = model.inertia[world] @ as_tensor(rng.normal(0, 15, 3))
            model.body_wrench[world] = 0
    if len(worlds):
        mask = torch.zeros(model.worlds, dtype=torch.bool, device=device)
        mask[torch.as_tensor(list(worlds), device=device)] = True
        if self.drives > 0.0 and len(model.dof_joint):
            dofs = mask[model.joint_world[model.dof_joint]]
            raw = dof_coordinates(model, *joint_coordinates(model, sim.x, sim.q))
            target = torch.maximum(torch.minimum(raw + self.target_offset, model.dof_hi), model.dof_lo)
            model.dof_target[:] = torch.where(dofs & (self.rod_ke == 0.0), target, model.dof_target)
        fresh_start(sim, mask)
        self.resets += len(worlds)


def fresh_start(sim, worlds):
    """After new states were written for `worlds` (bool [W]): a fresh optimizer state, joint coordinates read anew,
    and each rotation target moved to the turn count of its joint coordinate."""
    model = sim.model
    sim.reset_history(worlds)
    sim.has_acceleration[worlds] = False
    sim.frozen[worlds] = False
    if len(model.dof_joint):
        dofs = worlds[model.joint_world[model.dof_joint]]
        raw = dof_coordinates(model, *joint_coordinates(model, sim.x, sim.q))
        turn = 2.0 * math.pi
        near = raw + torch.remainder(model.dof_target - raw + math.pi, turn) - math.pi
        model.dof_target[:] = torch.where(dofs & model.dof_angular, near, model.dof_target)
        if sim.dof_value is not None:
            sim.dof_value = torch.where(dofs, torch.nan, sim.dof_value)
