# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Small rigid worlds that isolate the energies and state transitions used by training."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import newton
import numpy as np
import torch
import warp as wp
from nedo_rigid import NeDORigidTraining
from nedo_rigid.assets import AssetPool, Source, load_source
from nedo_rigid.contact import NewtonCollider
from nedo_rigid.energy import StepContext, body_gradient, dof_coordinates, energy_terms, joint_coordinates
from nedo_rigid.lie import quat_exp, quat_mul
from nedo_rigid.model import from_newton, newton_poses
from nedo_rigid.scenes import JointSpec, WorldSpec, build_model, chain_poses
from nedo_rigid.solver import RigidSim
from nedo_rigid.turn import Turn


def box(builder, half=(0.1, 0.1, 0.1)):
    body = builder.add_link()
    builder.add_shape_box(body, hx=half[0], hy=half[1], hz=half[2])
    return body


class ImportTest(unittest.TestCase):
    def test_kamino_cart_keeps_floor_contact_but_ignores_rail(self):
        builder = newton.ModelBuilder()
        floor = builder.add_ground_plane()
        cart = builder.add_link()
        builder.add_shape_box(cart, hx=0.1, hy=0.25, hz=0.1, label="/cartpole/RigidBodies/cart/Geometry/box")
        builder.add_shape_box(-1, hx=0.015, hy=4.0, hz=0.015, label="/cartpole/StaticGeometry/rail")
        builder.add_articulation([builder.add_joint_prismatic(-1, cart, axis=newton.Axis.Y)])
        meta = {"name": "cart", "kind": "scene", "example": "kamino_basic_heterogeneous", "example_args": []}
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("nedo_rigid.assets.capture_example", return_value=(None, builder)),
        ):
            np.savez(Path(folder, "cart.npz"), poses=np.zeros((1, 1, 7)), twists=np.zeros((1, 1, 6)), targets=[[0.0]])
            source = load_source(Path(folder), meta)
        scene = source.builder.finalize(device="cpu")
        model = from_newton(scene, device="cpu")
        x, q = newton_poses(scene, device="cpu")
        x[0, 2] = 0.09
        collider = NewtonCollider(scene, model)
        contacts = collider.detect(x, q)
        count = len(contacts.world)
        self.assertEqual(count, 4)
        a = collider.contacts.rigid_contact_shape0.numpy()[:count]
        b = collider.contacts.rigid_contact_shape1.numpy()[:count]
        self.assertTrue(np.all((a == floor) | (b == floor)))

    def test_world_hinge_retains_floor_contacts(self):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        body = box(builder)
        builder.add_articulation([builder.add_joint_revolute(-1, body)])
        scene = builder.finalize(device="cpu")
        model = from_newton(scene, device="cpu")
        x, q = newton_poses(scene, device="cpu")
        x[0, 2] = 0.09
        collider = NewtonCollider(scene, model)
        contacts = collider.detect(x, q)
        self.assertEqual(len(contacts.world), 4)
        self.assertEqual(len(contacts.world), int(collider.contacts.rigid_contact_count.numpy()[0]))

    def test_authored_pair_filter(self):
        for exclude in (True, False):
            builder = newton.ModelBuilder()
            parent, child = box(builder), box(builder)
            free = builder.add_joint_free(parent)
            joint = builder.add_joint_fixed(parent, child, collision_filter_parent=exclude)
            builder.add_articulation([free, joint])
            scene = builder.finalize(device="cpu")
            model = from_newton(scene, device="cpu")
            x, q = newton_poses(scene, device="cpu")
            x[1, 0] = 0.19
            contacts = NewtonCollider(scene, model).detect(x, q)
            self.assertEqual(len(contacts.world) == 0, exclude)

    def test_disabled_joint_has_no_constraint_or_edge(self):
        builder = newton.ModelBuilder()
        parent, child = box(builder), box(builder)
        builder.add_articulation(
            [builder.add_joint_free(parent), builder.add_joint_revolute(parent, child, enabled=False)]
        )
        model = from_newton(builder.finalize(device="cpu"), device="cpu")
        self.assertEqual(len(model.joint_child), 0)
        self.assertEqual(len(model.dof_joint), 0)
        self.assertEqual(len(model.pairs), 0)

    def test_bank_skips_disabled_target_and_anchor_columns(self):
        builder = newton.ModelBuilder()
        a, b = box(builder), box(builder)
        builder.add_articulation(
            [
                builder.add_joint_revolute(-1, a, enabled=False, target_ke=1.0),
                builder.add_joint_revolute(a, b, target_ke=2.0),
            ]
        )
        poses = np.zeros((1, 2, 7), np.float32)
        poses[:, :, 6] = 1
        anchors = poses.copy()
        anchors[0, :, 0] = [3, 4]
        source = Source(
            "pair",
            "scene",
            builder,
            poses,
            np.zeros((1, 2, 6), np.float32),
            np.array([[5, 6]], np.float32),
            False,
            0.005,
            2,
            anchors=anchors,
        )
        with tempfile.TemporaryDirectory() as folder, patch("nedo_rigid.assets.load_source", return_value=source):
            Path(folder, "pair.json").write_text('{"name": "pair", "ok": true}')
            pool = AssetPool(NeDORigidTraining(), folder, worlds=2, seed=13, device="cpu", max_triangle_pairs=128)
        self.assertEqual(pool.base["ke"].tolist(), [2.0, 2.0])
        self.assertEqual(pool.bank[0]["targets"].tolist(), [[6.0]])
        self.assertEqual(pool.bank[0]["anchor_x"][0, :, 0].tolist(), [4.0])

    def test_negative_distance_bounds_are_open(self):
        for lo, hi in ((0.2, -1.0), (-1.0, -1.0), (-1.0, 1.0)):
            builder = newton.ModelBuilder()
            body = box(builder)
            builder.add_articulation([builder.add_joint_distance(-1, body, min_distance=lo, max_distance=hi)])
            scene = builder.finalize(device="cpu")
            model = from_newton(scene, device="cpu")
            x, q = newton_poses(scene, device="cpu")
            x[0, 0] = 0.5
            self.assertEqual(energy_terms(model, x, q, StepContext(x, q, x, q))["joint"].item(), 0)
            x[0, 0] = 0.1 if lo > 0 else 1.1
            if max(lo, hi) > 0:
                self.assertGreater(energy_terms(model, x, q, StepContext(x, q, x, q))["joint"].item(), 0)

    def test_slender_body_preserves_inertia(self):
        builder = newton.ModelBuilder()
        builder.add_articulation([builder.add_joint_free(box(builder, (0.5, 0.01, 0.01)))])
        scene = builder.finalize(device="cpu")
        model = from_newton(scene, device="cpu")
        np.testing.assert_array_equal(model.inertia.numpy(), scene.body_inertia.numpy())

    def test_singular_dynamic_inertia_reports_body_and_world(self):
        builder = newton.ModelBuilder()
        builder.add_articulation([builder.add_joint_free(box(builder))])
        scene = builder.finalize(device="cpu")
        scene.body_inertia.zero_()
        with self.assertRaisesRegex(ValueError, r"bodies \[0\] in worlds \[0\]"):
            from_newton(scene, device="cpu")

    def test_rod_uses_six_newton_material_axes(self):
        builder = newton.ModelBuilder()
        a, b = box(builder), box(builder)
        free = builder.add_joint_free(a)
        rod = builder.add_joint_rod(
            a,
            b,
            stretch_stiffness=11,
            shear_stiffness=12,
            bend_stiffness=13,
            twist_stiffness=14,
            stretch_damping=1,
            shear_damping=2,
            bend_damping=3,
            twist_damping=4,
        )
        builder.add_articulation([free, rod])
        model = from_newton(builder.finalize(device="cpu"), device="cpu")
        self.assertEqual(model.rod_ke.tolist(), [[12, 12, 11, 13, 13, 14]])
        self.assertEqual(model.rod_kd.tolist(), [[2, 2, 1, 3, 3, 4]])

    def test_rod_rest_twist_is_independent_of_initial_pose(self):
        builder = newton.ModelBuilder()
        a, b = box(builder), box(builder)
        twist = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.3)
        free = builder.add_joint_free(a)
        rod = builder.add_joint_rod(a, b, rest_rotation=twist, twist_stiffness=20.0)
        builder.add_articulation([free, rod])
        scene = builder.finalize(device="cpu")
        model = from_newton(scene, device="cpu")
        x, q = newton_poses(scene, device="cpu")
        self.assertAlmostEqual(model.rod_rest[0, 2].item(), 0.3, places=6)
        self.assertAlmostEqual(energy_terms(model, x, q, StepContext(x, q, x, q))["rod"].item(), 0.9, places=5)
        q[1] = torch.tensor(list(twist))
        self.assertLess(energy_terms(model, x, q, StepContext(x, q, x, q))["rod"].item(), 1e-10)

    def test_universal_starts_on_free_axes(self):
        spec = WorldSpec([np.full(3, 0.1)], [JointSpec("universal")])
        _, model = build_model([spec], ground=False, device="cpu")
        poses = chain_poses(spec, Turn.identity(), spec.root_position, [np.ones(2)])
        x, q = (torch.tensor(value, dtype=torch.float32) for value in poses)
        self.assertLess(energy_terms(model, x, q, StepContext(x, q, x, q))["joint"].item(), 1e-8)


class JointStateTest(unittest.TestCase):
    def test_partial_prepare_leaves_neighbors_untouched(self):
        spec = WorldSpec([np.full(3, 0.1)], [JointSpec("revolute")])
        _, model = build_model([spec, spec], ground=False, device="cpu")
        sim = RigidSim(model, NeDORigidTraining())
        sim.prepare()
        sim.dof_value[1] = torch.nan
        sim.prepare(torch.tensor([True, False]))
        self.assertTrue(torch.isnan(sim.dof_value[1]))
        sim.dof_value[1] = 2 * torch.pi + 0.01
        before = sim.dof_value[1].clone()
        sim.prepare(torch.tensor([True, False]))
        self.assertEqual(sim.dof_value[1], before)

    def test_small_angle_survives_repeated_prepares(self):
        spec = WorldSpec([np.full(3, 0.1)], [JointSpec("revolute")])
        _, model = build_model([spec], ground=False, device="cpu")
        sim = RigidSim(model, NeDORigidTraining())
        sim.q = quat_exp(torch.tensor([[0.0, 0.01, 0.0]]))
        sim.prepare()
        angle = sim.dof_value.clone()
        sim.prepare()
        torch.testing.assert_close(sim.dof_value, angle, rtol=0, atol=0)
        self.assertEqual(sim.context.start_dof_rate.item(), 0.0)

    def test_free_slider_has_no_initial_armature_impulse(self):
        spec = WorldSpec([np.full(3, 0.1)], [JointSpec("prismatic", axis=np.array([1.0, 0.0, 0.0]))])
        _, model = build_model([spec], ground=False, device="cpu")
        model.gravity.zero_()
        model.dof_armature = torch.tensor([0.1])
        sim = RigidSim(model, NeDORigidTraining())
        sim.v[0, 0] = 1.0
        sim.prepare()
        self.assertEqual(sim.context.start_dof_rate.item(), 1)
        self.assertLess(sim.terms()["armature"].item(), 1e-10)
        sim.finish()
        sim.prepare()
        self.assertAlmostEqual(sim.context.start_dof_rate.item(), 1, places=5)

    def test_coordinate_rates_match_moving_anchors(self):
        spec = WorldSpec([np.full(3, 0.1)] * 2, [JointSpec("planar"), JointSpec("universal")])
        _, model = build_model([spec], ground=False, device="cpu")
        model = model.to(dtype=torch.float64)
        rng = torch.Generator().manual_seed(7)
        x, v, spin, angle = torch.randn(4, 2, 3, generator=rng, dtype=torch.float64)
        q = quat_exp(angle)

        def coordinates(dt):
            pose = x + dt * v, quat_mul(q, quat_exp(dt * spin))
            return dof_coordinates(model, *joint_coordinates(model, *pose))

        h = 1.0e-6
        expected = (coordinates(h) - coordinates(-h)) / (2 * h)
        model.dof_armature = torch.ones_like(model.dof_ke)
        sim = RigidSim(model, NeDORigidTraining())
        sim.x, sim.q, sim.v, sim.w = x, q, v, spin
        sim.prepare()
        torch.testing.assert_close(sim.context.start_dof_rate, expected, rtol=1e-7, atol=1e-8)


class InertiaTest(unittest.TestCase):
    def test_vertical_translation_preserves_zero_free_fall_force(self):
        spec = WorldSpec([], [], free=[np.full(3, 0.1)])
        _, model = build_model([spec] * 3, ground=False, device="cpu", timestep=1 / 600)
        sim = RigidSim(model, NeDORigidTraining())
        sim.x[:, 2] = torch.tensor([0.0, 0.0625, 0.5])
        sim.prepare(pose_guess="full")
        gradient, _ = body_gradient(model, *sim.candidate, sim.context)
        torch.testing.assert_close(gradient[:, :3], torch.zeros_like(sim.x), atol=0, rtol=0)

    def test_velocity_guess_includes_gyroscopic_rotation(self):
        spec = WorldSpec([], [], free=[np.array([0.15, 0.08, 0.05])])
        _, model = build_model([spec], ground=False, device="cpu")
        model.gravity.zero_()
        sim = RigidSim(model, NeDORigidTraining())
        sim.w[:] = torch.tensor([4.0, 8.0, 12.0])
        sim.prepare(pose_guess="full")
        full = sim.candidate[1].clone()
        sim.prepare(pose_guess="velocity")
        torch.testing.assert_close(sim.candidate[1], full, atol=0, rtol=0)

    def test_accepted_rotation_sets_spin(self):
        spec = WorldSpec([], [], free=[np.array([0.15, 0.08, 0.05])])
        _, model = build_model([spec], ground=False, device="cpu")
        sim = RigidSim(model, NeDORigidTraining())
        sim.w[:] = torch.tensor([4.0, 8.0, 12.0])
        sim.prepare()
        accepted_spin = torch.tensor([[2.0, 3.0, -1.0]])
        sim.candidate = sim.x.clone(), quat_exp(accepted_spin * model.timestep[0])
        sim.finish()
        torch.testing.assert_close(sim.w, accepted_spin)

    def test_full_start_has_zero_spin_residual(self):
        spec = WorldSpec([], [], free=[np.array([0.15, 0.08, 0.05])])
        _, model = build_model([spec], ground=False, device="cpu")
        model.gravity.zero_()
        sim = RigidSim(model, NeDORigidTraining())
        sim.w[:] = torch.tensor([4.0, 8.0, 12.0])
        sim.prepare(pose_guess="full")
        gradient, energy = body_gradient(model, *sim.candidate, sim.context)
        self.assertEqual(torch.count_nonzero(gradient), 0)
        self.assertEqual(torch.count_nonzero(energy), 0)
        # Compare with an independent Euler update for the asymmetric box.
        h = model.timestep[0]
        inertia = model.inertia[0]
        spin = sim.w[0]
        alpha = torch.linalg.solve(inertia, -torch.linalg.cross(spin, inertia @ spin))
        turn = torch.cat((0.5 * h * (spin + h * alpha), torch.ones(1)))
        torch.testing.assert_close(sim.context.target_q[0], turn / turn.norm())

    def test_pose_guess_changes_only_the_initial_iterate(self):
        spec = WorldSpec([], [], free=[np.full(3, 0.1)])
        _, model = build_model([spec], ground=False, device="cpu")
        model.body_wrench = torch.tensor([[8.0, 0.0, 0.0, 0.0, 0.0, 0.25]])
        sim = RigidSim(model, NeDORigidTraining())
        sim.has_acceleration.fill_(True)
        sim.prepare(pose_guess="full")
        x, q = sim.candidate
        h = model.timestep[0]
        self.assertAlmostEqual(float(x[0, 0] / h.square()), 8 / float(model.mass[0]), places=5)
        self.assertGreater(q[0, 2], 0)
        for mode in ("full", "velocity", "adaptive-gravity"):
            sim.prepare(pose_guess=mode)
            torch.testing.assert_close(sim.context.target_x, x, rtol=0, atol=0)
            torch.testing.assert_close(sim.context.target_q, q, rtol=0, atol=0)
            gradient, _ = body_gradient(model, x, q, sim.context)
            self.assertEqual(torch.count_nonzero(gradient), 0)
            if mode == "velocity":
                torch.testing.assert_close(sim.candidate[0], sim.x)
                torch.testing.assert_close(sim.candidate[1], sim.q)
            elif mode == "adaptive-gravity":
                self.assertEqual(sim.candidate[0][0, 2], 0)
                self.assertEqual(sim.candidate[0][0, 0], x[0, 0])
                torch.testing.assert_close(sim.candidate[1], q)

    def test_slider_drive_and_limit_never_act_together(self):
        spec = WorldSpec([np.full(3, 0.1)], [JointSpec("prismatic", axis=np.array([1.0, 0.0, 0.0]))])
        _, model = build_model([spec], ground=False, device="cpu", timestep=0.01)
        model.dof_ke.fill_(100)
        model.dof_kd.fill_(2)
        model.dof_hi.fill_(0.5)
        model.dof_target.fill_(0.8)
        model.dof_limit_ke = torch.tensor([200.0])
        model.dof_limit_kd = torch.tensor([3.0])
        sim = RigidSim(model, NeDORigidTraining())
        sim.prepare()
        start = sim.context.start_dof.item()
        for value in (0.25, 0.5, 0.75):
            with self.subTest(coordinate=value):
                x = sim.x.clone()
                x[0, 0] += value - start
                x.requires_grad_()
                terms = energy_terms(model, x, sim.q, sim.context)
                loss = terms["drive"] + terms["limit"] + terms.get("limit_damping", 0.0)
                gradient = torch.autograd.grad(loss.sum(), x)[0]
                k, d = (100, 2) if value <= 0.5 else (200, 3)
                expected = k * (value - 0.5) + d * (value - start) / 0.01
                self.assertAlmostEqual(gradient[0, 0].item(), expected, places=4)
