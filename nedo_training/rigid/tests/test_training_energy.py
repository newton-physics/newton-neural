# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The CUDA-graph replays of the training energy and of the packed network against their eager forms.

Run from ``nedo_training/rigid`` with ``python -m unittest discover -s tests``.
"""

import copy
import unittest
from dataclasses import replace

import numpy as np
import torch
from nedo_rigid import NeDORigidTraining
from nedo_rigid.energy import body_gradient, energy
from nedo_rigid.scenes import HELD_OUT_JOINTS, TRAIN_JOINTS, Pool, neutral_poses, random_world, sample_state
from nedo_rigid.training_graph import UpdateGraph, capture_training_energy, network_proposal
from nedo_rigid.turn import Turn, relative_turns, rotation_vectors
from scipy.spatial.transform import Rotation

from . import reference_reset as reference
from .reference_reset import reset_world_by_world
from .test_optimizer import A7


@unittest.skipUnless(torch.cuda.is_available(), "CUDA graph test")
class TrainingEnergyTest(unittest.TestCase):
    def test_partial_reset_and_changing_contacts(self):
        torch.manual_seed(311)
        net = NeDORigidTraining.from_training(A7).cuda()
        pool = Pool(
            net,
            worlds=12,
            pulse_worlds=2,
            seed=986,
            damping=1.0,
            drives=1.0,
            dt_range=(0.001, 0.020),
            joints=TRAIN_JOINTS + HELD_OUT_JOINTS,
        )
        sim = pool.sim
        pool.reset(range(12), (1,))
        sim.x[:2, 2] = 0.02
        sim.prepare()
        graph = capture_training_energy(sim)
        self.assertGreater(len(sim.context.contacts.world), 0)
        changed = torch.tensor([0, 1, 4], device=sim.x.device)
        mask = torch.isin(torch.arange(12, device=sim.x.device), changed)
        for iteration in range(3):
            if iteration:
                pool.reset([0, 1, 4], (2,))
                sim.x[:2, 2] = 2 if iteration == 1 else 0.01
                old = sim.context.contacts
                sim.prepare(mask)
                new = sim.context.contacts
                for field, value in vars(old).items():
                    if value is not None:
                        torch.testing.assert_close(
                            getattr(new, field)[~mask[new.world]], value[~mask[old.world]], rtol=0, atol=0
                        )
            self.assertEqual(bool((sim.context.contacts.world < 2).any()), iteration != 1)
            model, context = sim.model, sim.context
            # Include a nonstationary pose as well as (possibly exact) free-motion targets.
            x, q = sim.candidate
            x = x + 0.001
            expected, before = body_gradient(model, x, q, context)
            actual, value = body_gradient(model, x, q, context, graph)
            torch.testing.assert_close(value, before, atol=1e-4, rtol=2e-5)
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=4e-4)
            # Unequal upstream world weights catch accidental summation across worlds.
            weight = torch.linspace(0.1, 2, 12, device=x.device)
            gradients = []
            for fn in (energy, graph):
                pos, rot = x.detach().requires_grad_(), q.detach().requires_grad_()
                gradients.append(torch.autograd.grad(fn(model, pos, rot, context), (pos, rot), weight))
            for actual, expected in zip(gradients[1], gradients[0], strict=True):
                torch.testing.assert_close(actual, expected, atol=0.02, rtol=4e-4)

        # Force growth and shrinkage, empty contacts, changed scale, and optional material fields.
        contacts = sim.context.contacts
        self.assertGreater(len(contacts.world), 0)
        for count, scale, use_world_material in ((70, 0.5, False), (2, 0.75, False), (0, 1.0, False), (2, 0.9, True)):
            indices = torch.arange(count, device=x.device) % len(contacts.world)
            rows = {name: value[indices] for name, value in vars(contacts).items() if value is not None}
            if use_world_material:
                rows.update(ke=None, kd=None, friction=None)
            context = replace(sim.context, contacts=replace(contacts, **rows), contact_scale=scale)
            expected, before = body_gradient(model, x, q, context)
            actual, value = body_gradient(model, x, q, context, graph)
            torch.testing.assert_close(value, before, atol=1e-4, rtol=2e-5)
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=4e-4)

    def test_packed_network_replay_tracks_weights_and_features(self):
        torch.manual_seed(138)
        net = NeDORigidTraining.from_training(A7).cuda()
        with torch.no_grad():  # the heads of new weights are zero, and a zero proposal tests nothing
            for parameter in net.network.parameters():
                if not parameter.count_nonzero():
                    parameter.normal_(std=0.05)
        reference = copy.deepcopy(net)
        pool = Pool(net, worlds=6, seed=201, joints=TRAIN_JOINTS)
        sim, model = pool.sim, pool.model
        for iteration in range(2):
            gradient = torch.randn(model.bodies, 6, device=model.world.device)
            features, _ = sim.features(gradient)
            scale = sim.history.log_scale + iteration
            eager = reference.propose(features, scale, sim.topology)
            weights = tuple(torch.randn_like(out) for out in eager)
            expected = torch.autograd.grad(eager, tuple(reference.parameters()), weights)
            outputs = network_proposal(sim, features, scale)
            actual = torch.autograd.grad(outputs, tuple(net.parameters()), weights)
            for a, b in zip(outputs, eager, strict=True):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=2e-5)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-4)
            with torch.no_grad():
                for a, b, grad in zip(net.parameters(), reference.parameters(), expected, strict=True):
                    a.add_(grad, alpha=-0.001)
                    b.add_(grad, alpha=-0.001)


@unittest.skipUnless(torch.cuda.is_available(), "the pools live on CUDA")
class ResetTest(unittest.TestCase):
    def test_packed_reset_draws_the_numbers_of_the_world_loop(self):
        """`Pool.reset` against the loop of the original trainer: the same random stream and the same values."""

        def pool():
            net = NeDORigidTraining.from_training(A7).cuda()
            return Pool(
                net,
                worlds=24,
                pulse_worlds=4,
                seed=77,
                damping=0.85,
                drives=0.5,
                world_root=0.25,
                floating=0.2,
                dt_range=(0.001, 0.020),
                joints=TRAIN_JOINTS + HELD_OUT_JOINTS,
                budgets=(1, 2, 5, 30),
            )

        packed, loop = pool(), pool()
        self.assertGreater(len(packed.driver.bodies), 0)
        self.assertGreater(len(packed.model.dof_joint), 0)
        for worlds in (range(24), [0, 3, 7, 8, 21], [], [5], range(24)):
            packed.reset(worlds, (1, 4, 16))
            reset_world_by_world(loop, worlds, (1, 4, 16))
            self.assertEqual(packed.rng.bit_generator.state, loop.rng.bit_generator.state)
            self.assertEqual(packed.resets, loop.resets)
            torch.testing.assert_close(packed.steps_left, loop.steps_left, rtol=0, atol=0)
            holders = (
                (
                    packed.sim,
                    loop.sim,
                    ("x", "q", "v", "w", "time", "budget", "frozen", "has_acceleration", "dof_value"),
                ),
                (
                    packed.model,
                    loop.model,
                    (
                        "timestep",
                        "k_lin",
                        "k_ang",
                        "k_contact",
                        "friction",
                        "kd_lin",
                        "kd_ang",
                        "kd_contact",
                        "dof_ke",
                        "dof_kd",
                        "dof_armature",
                        "dof_target",
                        "body_wrench",
                    ),
                ),
                (packed.driver, loop.driver, ("position", "rotation", "amplitude", "frequency", "phase")),
                (packed, loop, ("target_offset", "pulse", "load_time")),
                (packed.sim.history, loop.sim.history, ("last_gradient", "last_update", "log_scale", "older")),
            )
            for a, b, names in holders:
                for name in names:
                    # The products of the pulse (mass and inertia times a draw) round on the host here and on the
                    # device in the loop, and the poses and velocities come from rotations in Python floats here
                    # and from SciPy in the loop; every other value is the same float32.
                    exact = name not in ("pulse", "dof_target", "x", "q", "v", "w", "position", "rotation")
                    torch.testing.assert_close(
                        getattr(a, name),
                        getattr(b, name),
                        rtol=0 if exact else 1e-6,
                        atol=0 if exact else 1e-6,
                        equal_nan=True,
                        msg=lambda text, name=name: f"{name}: {text}",
                    )


class SamplingTest(unittest.TestCase):
    def test_turn_is_the_scipy_rotation(self):
        """`Turn` against SciPy's `Rotation`: the same values and the same use of the random stream."""
        ours, theirs = np.random.default_rng(5), np.random.default_rng(5)

        def close(a, b):
            return np.testing.assert_allclose(a, b, rtol=0, atol=1e-14)

        for scale in (1.0, 3.0, 1e-2, 1e-5, 0.0):
            first, second, point = (ours.normal(size=3) * scale for _ in range(3))
            theirs.normal(size=9)
            a, b = Turn.from_rotvec(first), Turn.from_rotvec(second)
            c, d = Rotation.from_rotvec(first), Rotation.from_rotvec(second)
            close(a.as_quat(), c.as_quat())
            close((a * b).as_quat(), (c * d).as_quat())
            close((a.inv() * b).as_rotvec(), (c.inv() * d).as_rotvec())
            close(a.as_rotvec(), c.as_rotvec())
            close(a.apply(point), c.apply(point))
            close(Turn.from_quat((a * b).as_quat() * 3.0).apply(point), (c * d).apply(point))
            close(Turn.random(ours).as_quat(), Rotation.random(random_state=theirs).as_quat())
            self.assertEqual(ours.bit_generator.state, theirs.bit_generator.state)
        stack = Rotation.random(40, random_state=theirs)
        other = stack * Rotation.from_rotvec(theirs.normal(size=(40, 3)) * np.logspace(-9, 0.4, 40)[:, None])
        close(rotation_vectors(relative_turns(stack.as_quat(), other.as_quat())), (stack.inv() * other).as_rotvec())
        close(Turn.identity().as_quat(), Rotation.identity().as_quat())

    def test_start_states_are_those_of_the_scipy_sampling(self):
        """`sample_state` and `neutral_poses` against the original functions, for all kinds of joint and root."""

        rng = np.random.default_rng(12)
        specs = [
            random_world(rng, joints=TRAIN_JOINTS + HELD_OUT_JOINTS, world_root=0.25, floating=0.2) for _ in range(60)
        ]
        self.assertEqual({joint.kind for spec in specs for joint in spec.joints}, set(TRAIN_JOINTS + HELD_OUT_JOINTS))
        ours, theirs = np.random.default_rng(3), np.random.default_rng(3)
        for spec in specs:
            for a, b in zip(neutral_poses(spec), reference.neutral_poses(spec), strict=False):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)
            for options in ({}, {"spread": 0.3, "velocity": 2.0}, {"moving_root": False}):
                new, old = sample_state(spec, ours, **options), reference.sample_state(spec, theirs, **options)
                self.assertEqual(ours.bit_generator.state, theirs.bit_generator.state)
                for a, b in zip((*new[:4], *new[4]), (*old[:4], *old[4]), strict=False):
                    self.assertEqual(a.shape, b.shape)
                    # The velocities are differences of two poses over 1e-4 s, which amplifies the rounding.
                    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA graph test")
class UpdateGraphTest(unittest.TestCase):
    def test_replay_is_the_eager_iteration(self):
        """Two CUDA graphs against `RigidSim.iterate` and its backward, over resets, new contacts and new weights."""
        self.check(fuse=False, value={"atol": 1e-4, "rtol": 2e-5}, slope={"atol": 1e-5, "rtol": 1e-3})

    def test_compiled_replay_is_the_eager_iteration_up_to_rounding(self):
        """The fused kernels round float32 in another order. Stiff joints amplify that in the force, and the
        network amplifies the force: the weight gradient agrees to a few percent of its largest entry."""
        self.check(fuse=True, value={"atol": 2e-2, "rtol": 2e-2}, slope=None)

    def check(self, *, fuse, value, slope):

        torch.manual_seed(52)
        net = NeDORigidTraining.from_training(A7).cuda()
        with torch.no_grad():
            for parameter in net.network.parameters():
                if not parameter.count_nonzero():
                    parameter.normal_(std=0.05)
        parameters = tuple(net.network.parameters())
        pool = Pool(
            net,
            worlds=12,
            pulse_worlds=2,
            seed=986,
            damping=1.0,
            drives=1.0,
            dt_range=(0.001, 0.020),
            joints=TRAIN_JOINTS + HELD_OUT_JOINTS,
        )
        sim = pool.sim
        pool.reset(range(12), (1,))
        sim.x[:2, 2] = 0.02
        sim.prepare()
        update = UpdateGraph(sim, fuse=fuse)
        contact_counts = set()
        for iteration in range(6):
            contact_counts.add(len(sim.context.contacts.world))
            after, valid = sim.iterate()
            expected = torch.autograd.grad(after.sum(), parameters)
            eager = (after.detach(), valid, sim.before, *sim.pending[:2], *vars(sim.pending[2]).values())
            replayed_after, replayed_valid = update.forward()
            replayed = (replayed_after, replayed_valid, sim.before, *sim.pending[:2], *vars(sim.pending[2]).values())
            self.assertTrue(bool(valid.all()))
            for a, b in zip(replayed, eager, strict=True):
                torch.testing.assert_close(a, b, **value)
            self.assert_gradients(update.backward(), expected, slope)
            sim.accept(valid)
            with torch.no_grad():  # the graphs read the weights where the optimizers write them
                for parameter, gradient in zip(parameters, expected, strict=True):
                    parameter.add_(gradient, alpha=-1e-4)
            if iteration % 2:
                done = torch.zeros(12, dtype=torch.bool, device=sim.x.device)
                done[[0, 1, 4]] = True
                sim.finish(done)
                pool.reset([0, 4], (2,))
                sim.x[:2, 2] = 2 if iteration == 1 else 0.01
                sim.prepare(done)
        self.assertGreater(len(contact_counts), 1)
        # A contact list beyond the capacity captures the graphs again; the values stay those of the eager code.
        captures, contacts = update.captures, sim.context.contacts
        rows = torch.arange(update.capacity + 5, device=sim.x.device) % len(contacts.world)
        sim.context = replace(
            sim.context,
            contacts=replace(
                contacts, **{name: value[rows] for name, value in vars(contacts).items() if value is not None}
            ),
        )
        after, valid = sim.iterate()
        expected = torch.autograd.grad(after.sum(), parameters)
        replayed_after, _ = update.forward()
        self.assertEqual(update.captures, captures + 1)
        torch.testing.assert_close(replayed_after, after.detach(), **value)
        self.assert_gradients(update.backward(), expected, slope)

    def assert_gradients(self, actual, expected, tolerance):
        for a, b in zip(actual, expected, strict=True):
            if tolerance is None:  # relative to the size of the whole tensor
                self.assertLess(float((a - b).norm() / b.norm()), 0.05)
            else:
                torch.testing.assert_close(a, b, **tolerance)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA graph test")
class StepGraphTest(unittest.TestCase):
    def test_replays_are_the_eager_step_functions(self):
        """The CUDA graphs of the start of a step, its end and the restart of a world against the eager functions."""
        self.check(fuse=False, tolerance={"rtol": 1e-6, "atol": 1e-7})

    def test_compiled_replays_are_the_eager_step_functions_up_to_rounding(self):
        """The fused kernels round float32 in another order: 1e-7 in the poses. The rates divide a difference of
        poses or velocities by the time step (1 ms at the least), so their rounding is near 2e-5."""
        self.check(fuse=True, tolerance={"rtol": 1e-4, "atol": 1e-4})

    def check(self, *, fuse, tolerance):
        torch.manual_seed(52)
        net = NeDORigidTraining.from_training(A7).cuda()
        pool = Pool(
            net,
            worlds=12,
            pulse_worlds=2,
            seed=986,
            damping=1.0,
            drives=1.0,
            world_root=0.25,
            floating=0.2,
            dt_range=(0.001, 0.020),
            joints=TRAIN_JOINTS + HELD_OUT_JOINTS,
        )
        sim = pool.sim
        sim.sample_training_initializations(7)  # mixed start poses, as in training
        sim.use_graphs(fuse=fuse)
        replay, seen, gaps = sim.run, [], {}

        def both(name, function, state, *options):
            expected = function(*options, state)  # the step functions are pure: tensors in, new tensors out
            actual = replay(name, function, state, *options)
            self.assertEqual(set(actual), set(expected))
            for key, value in expected.items():
                torch.testing.assert_close(
                    actual[key], value, equal_nan=True, **tolerance, msg=lambda text, key=key: f"{name} {key}: {text}"
                )
                if value.is_floating_point() and value.numel():
                    gap = ((actual[key] - value).abs() / (1 + value.abs())).nan_to_num(0.0).max()
                    gaps[name] = max(gaps.get(name, 0.0), float(gap))
            seen.append(name)
            return actual

        sim.run = both
        pool.reset(range(12), (1,))
        sim.x[:2, 2] = 0.02
        sim.prepare()
        for iteration in range(8):
            _, valid = sim.iterate()
            sim.accept(valid)
            done = torch.zeros(12, dtype=torch.bool, device=sim.x.device)
            done[[0, 1, 4, iteration % 12]] = True
            sim.finish(done)
            pool.reset([0, 4] if iteration % 2 else [1, iteration % 12], (2,))
            sim.prepare(done)
        self.assertEqual(set(seen), {"start", "end", "restart"})
        self.assertGreaterEqual(seen.count("start"), 9)
        self.assertLessEqual(len(sim.replays), 4)  # one graph for each function and code path, captured once
        if not fuse:  # the same kernels in the same order
            self.assertEqual(max(gaps.values()), 0.0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA graph test")
class CollisionGraphTest(unittest.TestCase):
    def test_replay_finds_the_contacts_of_the_pipeline(self):
        """Newton's collision pass as a Warp CUDA graph: the same contact rows. Their order is not fixed in
        either form, so the rows are compared after a sort."""
        net = NeDORigidTraining.from_training(A7).cuda()
        pool = Pool(
            net,
            worlds=24,
            pulse_worlds=4,
            seed=986,
            damping=1.0,
            drives=1.0,
            dt_range=(0.001, 0.020),
            joints=TRAIN_JOINTS + HELD_OUT_JOINTS,
        )
        sim, collider = pool.sim, pool.collider
        pool.reset(range(24), (1,))
        generator = torch.Generator(device="cuda").manual_seed(3)
        poses = []
        for _ in range(6):
            x = sim.x.clone()
            x[:, 2] = torch.rand(len(x), generator=generator, device="cuda") * 0.08
            poses.append((x, sim.q.clone()))

        def rows(contacts):
            table = torch.cat(
                [
                    value.double().reshape(len(contacts.world), -1)
                    for value in vars(contacts).values()
                    if value is not None
                ],
                1,
            )
            order = torch.arange(len(table), device=table.device)
            for column in reversed(range(table.shape[1])):
                order = order[torch.sort(table[order, column], stable=True).indices]
            return table[order]

        eager = [rows(collider.detect(x, q)) for x, q in poses]
        collider.use_graph()
        self.assertIsNotNone(collider.graph)
        self.assertGreater(len({len(table) for table in eager}), 1)
        for (x, q), expected in zip(reversed(poses), reversed(eager), strict=True):
            torch.testing.assert_close(rows(collider.detect(x, q)), expected, rtol=0, atol=0)
