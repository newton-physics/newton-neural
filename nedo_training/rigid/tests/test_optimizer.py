# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The trainable optimizer is the NeDO rigid of the package: class, weights, proposal and files.

Run from ``nedo_training/rigid`` with ``python -m unittest discover -s tests``.
"""

import tempfile
import unittest
from pathlib import Path

import newton
import numpy as np
import torch
import warp as wp
from nedo_rigid import NeDORigidTraining
from nedo_rigid.baseline import baseline_features
from nedo_rigid.lie import quat_rotate, quat_rotate_inv
from nedo_rigid.model import from_newton
from nedo_rigid.optim import build_optimizers
from nedo_rigid.optimizer import NormalizePackedBackward, training_config
from nedo_rigid.scenes import TRAIN_JOINTS, add_world, random_world
from nedo_rigid.solver import RigidSim
from nedo_rigid.state import History

from newton_neural._src.core import checkpoint as checkpoint_file
from newton_neural._src.nedo.conversion import convert_training_checkpoint
from newton_neural._src.nedo.learned import LearnedOptimizer
from newton_neural._src.nedo.optimizer import NeDOStateData, NeuralDynamicsOptimizer
from newton_neural.nedo import NeDODeformable, NeDORigid, SolverNeDO

A7 = {
    "width": 192,
    "depth": 1,
    "use_pin_feature": False,
    "vector_size": 6,
    "rigid_baseline": True,
    "scale_split": True,
    "scale_mode": "global",
    "history_window": 3,
    "scale_carry_ratio": 1.0e8,
    "initial_linear_scale": 1.0e-4,
    "initial_rotational_scale": 1.0e-4,
    "scale_scope": "world",
    "step_history": "carry",
    "pose_guess": "mixed",
    "scale_response": "log-reciprocal",
}
"""Network configuration of the A7 recipe, as the trainer writes it."""


def random_weights(config: dict, seed: int = 5) -> NeDORigidTraining:
    """A training optimizer whose heads are not zero, so that a proposal is not trivial."""
    torch.manual_seed(seed)
    learned = NeDORigidTraining.from_training(config)
    with torch.no_grad():
        for parameter in learned.network.parameters():
            if not parameter.count_nonzero():
                parameter.normal_(std=0.05)
    return learned


def chain_model(worlds: int = 4, seed: int = 11) -> newton.Model:
    """A coloured Newton model of random training chains, one per world."""
    rng = np.random.default_rng(seed)
    builder = newton.ModelBuilder()
    for _ in range(worlds):
        builder.begin_world()
        add_world(builder, random_world(rng, joints=TRAIN_JOINTS))
        builder.end_world()
    builder.color()
    return builder.finalize(device="cuda")


class HierarchyTest(unittest.TestCase):
    def test_class_is_the_rigid_optimizer_of_the_solver(self):
        self.assertEqual(
            [cls.__name__ for cls in NeDORigidTraining.__mro__[:4]],
            ["NeDORigidTraining", "NeDORigid", "LearnedOptimizer", "NeuralDynamicsOptimizer"],
        )
        self.assertTrue(issubclass(NeDORigidTraining, torch.nn.Module))
        # The registry of the package still names NeDORigid as the holder of a rigid file.
        self.assertIs(NeuralDynamicsOptimizer.registered("NeDORigid"), NeDORigid)
        self.assertIs(LearnedOptimizer, NeDORigid.__mro__[1])

    def test_packaged_weights_load_and_train(self):
        learned, deployed = NeDORigidTraining(), NeDORigid()
        self.assertEqual(learned.checkpoint, deployed.checkpoint)
        self.assertTrue(learned.network.training)
        self.assertTrue(all(parameter.requires_grad for parameter in learned.network.parameters()))
        self.assertFalse(any(parameter.requires_grad for parameter in deployed.network.parameters()))
        for (name, value), (other_name, other) in zip(
            learned.network.state_dict().items(), deployed.network.state_dict().items(), strict=True
        ):
            self.assertEqual(name, other_name)
            torch.testing.assert_close(value, other, rtol=0, atol=0)
        # The manifest of the package gives the training configuration back.
        self.assertEqual(learned.training_config, A7)

    def test_file_of_the_other_optimizer_is_refused(self):
        with self.assertRaisesRegex(ValueError, "holds the weights of NeDODeformable"):
            NeDORigidTraining(checkpoint=NeDODeformable().checkpoint)

    def test_unsupported_design_is_refused(self):
        with self.assertRaises(ValueError):
            NeDORigidTraining.from_training(dict(A7, width=128))
        with self.assertRaises(ValueError):
            NeDORigidTraining.from_training(dict(A7, scale_scope="body"))


class BackwardTest(unittest.TestCase):
    def test_backward_has_unit_size_per_world(self):
        torch.manual_seed(2)
        lengths = torch.tensor([3, 1, 4])
        world = torch.repeat_interleave(torch.arange(3), lengths)
        value = torch.randn(8, 6, dtype=torch.float64, requires_grad=True)
        out = NormalizePackedBackward.apply(value, lengths, world)
        torch.testing.assert_close(out, value, rtol=0, atol=0)
        upstream = torch.randn(8, 6, dtype=torch.float64) * torch.tensor([1.0e-30, 1.0, 1.0e30])[world, None]
        (gradient,) = torch.autograd.grad(out, value, upstream)
        for w in range(3):
            rows = world == w
            torch.testing.assert_close(gradient[rows].norm(), torch.tensor(1.0, dtype=torch.float64))
            # the direction of the upstream gradient stays
            cosine = (gradient[rows] * upstream[rows]).sum() / upstream[rows].norm()
            torch.testing.assert_close(cosine, torch.tensor(1.0, dtype=torch.float64))
        # a world without a signal gives zero, not NaN
        upstream[world == 1] = 0.0
        (gradient,) = torch.autograd.grad(NormalizePackedBackward.apply(value, lengths, world), value, upstream)
        self.assertTrue(bool((gradient[world == 1] == 0).all()))
        self.assertTrue(bool(torch.isfinite(gradient).all()))


@unittest.skipUnless(torch.cuda.is_available(), "the solver comparison runs on CUDA")
class DeployedProposalTest(unittest.TestCase):
    """The training proposal against the kernels that ``NeDORigidTraining`` inherits, on one ``SolverNeDO``."""

    def check(self, scale_scope: str, width=192):
        learned = random_weights(dict(A7, scale_scope=scale_scope, width=width)).cuda()
        newton_model = chain_model()
        solver = SolverNeDO(newton_model, rigid_optimizer=learned, precision="fp32", compile=False)
        self.assertIs(solver.rigid_optimizer, learned)
        model = from_newton(newton_model)
        topology = learned.topology(model)

        # one graph, one set of groups, one set of objects
        for name in ("source", "target", "inv_degree", "group", "inv_group_size", "free"):
            torch.testing.assert_close(getattr(topology.graph, name), getattr(learned.graph, name), rtol=0, atol=0)
        torch.testing.assert_close(model.object_ids, learned.body_object, rtol=0, atol=0)
        torch.testing.assert_close(model.kinematic, learned.kinematic, rtol=0, atol=0)

        generator = torch.Generator().manual_seed(7)
        bodies, groups = model.bodies, learned.graph.group_count

        def draw(*shape):
            return torch.randn(*shape, generator=generator).cuda()

        def unit(value):
            return value / value.norm(dim=-1, keepdim=True)

        old_q, new_q = unit(draw(bodies, 4)), unit(draw(bodies, 4))
        free = (~model.kinematic)[:, None]
        # a stored history in the frame of old_q, a carried step scale and the forces of this iteration
        history = History(
            draw(bodies, 6) * 30.0 * free,
            torch.tanh(draw(bodies, 6)) * free,
            learned.initial_log_scale + draw(groups, 2),
            draw(bodies, 24) * torch.tensor([30.0] * 6 + [0.3] * 6).repeat(2).cuda() * free,
        )
        force, torque = draw(bodies, 3) * 200.0, draw(bodies, 3) * 20.0
        with torch.no_grad():
            learned.last_gradient.copy_(history.last_gradient)
            learned.last_update.copy_(history.last_update)
            learned.older.copy_(history.older)
            learned.log_scale.copy_(history.log_scale)
        wp.copy(learned._rotation, wp.from_torch(old_q.contiguous(), dtype=wp.quat))
        data = NeDOStateData(
            body_q=torch.cat((draw(bodies, 3), new_q), dim=-1).contiguous(), body_forces=force, body_torques=torque
        )
        with torch.inference_mode():
            learned.initialize(data)
            deployed_update = learned.iterate(data, False).clone()
        deployed_features = learned._features.clone()
        deployed_log_scale = learned._new_log_scale.clone()

        # the training path from the same numbers
        gradient = -torch.cat((quat_rotate_inv(new_q, force), quat_rotate_inv(new_q, torque)), dim=-1)
        transported = RigidSim.transport_history(history, old_q, new_q)
        object_count = int(model.object_ids.max()) + 1
        features, _ = baseline_features(gradient, transported, model.kinematic, model.object_ids, object_count)
        direction, log_scale = learned.propose(features, history.log_scale, topology)
        direction = direction.masked_fill(model.kinematic[:, None], 0.0)
        step = log_scale[topology.group].repeat_interleave(3, dim=-1).exp() * direction
        update = torch.cat((quat_rotate(new_q, step[:, :3]), quat_rotate(new_q, step[:, 3:])), dim=-1)

        torch.testing.assert_close(features, deployed_features, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(log_scale, deployed_log_scale, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(update, deployed_update, rtol=1e-4, atol=1e-9)
        self.assertGreater(float(update.abs().max()), 0.0)
        # the proposal carries the gradient to the weights that the solver deploys
        update.square().sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in learned.network.parameters()))

    def test_scale_by_world(self):
        self.check("world")

    def test_wide_rigid_proposal(self):
        self.check("world", width=256)

    def test_scale_by_articulation(self):
        self.check("articulation")


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name)

    def test_wide_checkpoint_round_trip(self):
        config = dict(A7, width=256)
        learned = random_weights(config)
        path = self.path / "wide.pt"
        learned.export(path, name="wide", training_step=1)
        restored = NeDORigidTraining(checkpoint=path)
        self.assertEqual(restored.training_config, config)
        self.assertEqual(restored.network.width, 256)
        torch.testing.assert_close(restored.network.state_dict(), learned.network.state_dict(), rtol=0, atol=0)

    def test_export_is_the_conversion_of_the_training_file(self):
        learned = random_weights(A7)
        training_file, exported, converted = (self.path / name for name in ("weights_7.pt", "a.pt", "b.pt"))
        optimizers = build_optimizers(learned.network, rate=1.0e-4, weight_decay=1.0e-6)
        torch.save(
            dict(
                learned.training_state(),
                step=7,
                skipped=2,
                optimizers={name: optimizer.state_dict() for name, optimizer in optimizers.items()},
            ),
            training_file,
        )
        learned.export(exported, name="run", training_step=7, skipped=2)
        convert_training_checkpoint(training_file, converted, "rigid", name="run", training_step=7)
        (manifest, state), (other_manifest, other_state) = (
            checkpoint_file.read(exported),
            checkpoint_file.read(converted),
        )
        self.assertEqual(manifest, other_manifest)
        self.assertEqual(manifest["model"], "NeDORigid")
        self.assertEqual(manifest["metadata"]["skipped_training_steps"], 2)
        self.assertEqual(list(state), list(other_state))
        for name in state:
            torch.testing.assert_close(state[name], other_state[name], rtol=0, atol=0)

        # The training file keeps the layout of the original trainer and resumes here.
        saved = torch.load(training_file, map_location="cpu", weights_only=True)
        self.assertEqual(set(saved), {"network", "config", "step", "skipped", "optimizers"})
        self.assertEqual(saved["config"], A7)
        resumed = NeDORigidTraining.from_training(saved["config"], saved["network"])
        for name, value in resumed.network.state_dict().items():
            torch.testing.assert_close(value, learned.network.state_dict()[name], rtol=0, atol=0)
        for name, optimizer in build_optimizers(resumed.network, rate=1.0e-4, weight_decay=1.0e-6).items():
            optimizer.load_state_dict(saved["optimizers"][name])

        # The deployed class and the training class both load the exported file; the manifest gives the config.
        deployed = NeDORigid(checkpoint=exported)
        self.assertEqual((deployed.scale_by, deployed.history_at_step_start), ("world", "carry"))
        again = NeDORigidTraining(checkpoint=exported)
        self.assertEqual(again.training_config, A7)
        self.assertEqual(training_config(manifest), A7)
        for name, value in deployed.network.state_dict().items():
            torch.testing.assert_close(value, again.network.state_dict()[name], rtol=0, atol=0)

    def test_settings_around_the_network_follow_the_config(self):
        config = dict(A7, scale_scope="articulation", step_history="keep-scale", pose_guess="full")
        learned = NeDORigidTraining.from_training(config)
        self.assertEqual((learned.scale_by, learned.history_at_step_start), ("articulation", "keep_scale"))
        learned.export(self.path / "c.pt", name="run", training_step=1)
        again = NeDORigidTraining(checkpoint=self.path / "c.pt")
        self.assertEqual(again.training_config, config)
        self.assertEqual(
            (again.scale_scope, again.step_history, again.pose_guess), ("articulation", "keep-scale", "full")
        )

    @unittest.skipUnless(torch.cuda.is_available(), "the solver runs on CUDA")
    def test_exported_file_steps_in_the_solver(self):
        learned = random_weights(A7)
        learned.export(self.path / "d.pt", name="run", training_step=3)
        model = chain_model(worlds=2)
        solver = SolverNeDO(model, rigid_optimizer=NeDORigid(checkpoint=self.path / "d.pt"), iterations=4)
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        start = state_0.body_q.numpy().copy()
        for _ in range(3):
            solver.step(state_0, state_1, None, None, 1.0 / 240.0)
            state_0, state_1 = state_1, state_0
        end = state_0.body_q.numpy()
        self.assertTrue(np.isfinite(end).all())
        self.assertGreater(float(np.abs(end - start).max()), 0.0)


if __name__ == "__main__":
    unittest.main()
