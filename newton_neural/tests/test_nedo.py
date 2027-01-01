# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for NeDO: checkpoints, network parity with the training code, the force pass, the options of the
solver and of the optimizers, the adaptive start, the terms for Newton 1.8, precision and graph capture."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import newton
import numpy as np
import torch
import warp as wp

from newton_neural._src.core import checkpoint as checkpoint_file
from newton_neural._src.nedo import kernels as K
from newton_neural._src.nedo import optimizer_kernels as OK
from newton_neural._src.nedo import vbd_access
from newton_neural._src.nedo.learned import WEIGHTS
from newton_neural._src.nedo.network import SOFT_CLIP, Graph
from newton_neural._src.nedo.rigid import body_objects, dynamic_ring
from newton_neural.examples.nedo_scene import FRAME_DT, ExampleNeDO
from newton_neural.models import Precision
from newton_neural.nedo import (
    NeDODeformable,
    NeDONetwork,
    NeDORigidMaximal,
    NeDOStateData,
    NeuralDynamicsOptimizer,
    SolverNeDO,
)
from newton_neural.tests.fixtures import layered_cloth_model
from newton_neural.tests.unittest_utils import add_function_test, get_cuda_test_devices

REFERENCE = Path(__file__).parent / "reference"
"""Tensors recorded from the training code for the two networks of the package."""

MARGIN = 0.0025
"""Shape margin [m] of the test scenes with contact."""

START_LOG_SCALE = math.log(1.0e-4)
"""Logarithm of the start step scale of both networks of the package."""


def _quat_rotate(q: torch.Tensor, v: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Rotate ``v`` [N, 3] by the quaternions ``q`` [N, 4] (x, y, z, w), or by their inverses."""
    u, w = q[:, :3], q[:, 3:4]
    t = 2.0 * torch.linalg.cross(u, v)
    return v + (-w if inverse else w) * t + torch.linalg.cross(u, t)


def _view(tensor: torch.Tensor, dtype: Any = None) -> wp.array:
    """Warp view of a float32 or int32 copy of ``tensor``; the kernels of the optimizers take these."""
    kind = torch.float32 if tensor.is_floating_point() else torch.bool if tensor.dtype == torch.bool else torch.int32
    wp.init()  # a view needs the devices of Warp; a test of a kernel can be the first user of Warp
    return wp.from_torch(tensor.to(kind).contiguous().clone(), dtype=dtype, requires_grad=False)


def _launch(kernel: wp.Kernel, dim: int, inputs: list[Any], outputs: list[Any]) -> None:
    wp.launch(kernel, dim=dim, inputs=inputs, outputs=outputs, device=outputs[0].device)


def _rigid_features(
    gradient: torch.Tensor,
    last_gradient: torch.Tensor,
    last_update: torch.Tensor,
    older: torch.Tensor,
    kinematic: torch.Tensor,
    body_object: torch.Tensor,
) -> torch.Tensor:
    """Node inputs of NeDO rigid [B, 6 + 12 window] from the kernels of an iteration, for gradients and a history
    that are given in the body frames."""
    device = wp.get_device(str(gradient.device))
    count, objects = len(gradient), int(body_object.max()) + 1
    free = ~kinematic
    free_count = torch.zeros(objects, device=gradient.device).index_add_(0, body_object, free.float())
    identity = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (count, 1))
    rotation = wp.array(identity, dtype=wp.quat, device=device)
    current = wp.zeros((count, 6), dtype=float, device=device)
    peak = wp.zeros((objects, 2), dtype=float, device=device)
    squares = wp.zeros((objects, 2), dtype=float, device=device)
    features = wp.zeros((count, 6 + 6 * 2 + older.shape[1]), dtype=float, device=device)
    group = _view(body_object)
    _launch(
        OK.evaluate_rigid_gradient,
        count,
        [rotation, _view(-gradient[:, :3], wp.vec3), _view(-gradient[:, 3:], wp.vec3), _view(free), group],
        [current, peak],
    )
    _launch(OK.accumulate_scaled_squares, count, [current, group, peak], [squares])
    _launch(
        OK.evaluate_rigid_features,
        count,
        [
            current,
            _view(last_gradient),
            _view(last_update),
            _view(older),
            _view(free),
            group,
            peak,
            squares,
            _view(free_count),
        ],
        [features],
    )
    return wp.to_torch(features).clone()


def _shape_cfg(ke: float = 3.0e4, kd: float = 0.0, mu: float = 0.6) -> newton.ModelBuilder.ShapeConfig:
    cfg = newton.ModelBuilder.ShapeConfig()
    cfg.ke, cfg.kd, cfg.mu, cfg.margin = ke, kd, mu, MARGIN
    return cfg


def _add_cloth(builder: newton.ModelBuilder, n: int = 8, pos: tuple = (0.0, 0.0, 1.0), fix_left: bool = False) -> None:
    cell = 0.02
    builder.add_cloth_grid(
        pos=wp.vec3(*pos),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=n,
        dim_y=n,
        cell_x=cell,
        cell_y=cell,
        mass=0.2 * cell * cell,
        fix_left=fix_left,
        tri_ke=10.0,
        tri_ka=20.0,
        tri_kd=0.0,
        edge_ke=1.0e-3,
        edge_kd=0.0,
        particle_radius=0.004,
    )


def _cloth_model(device: torch.device, n: int = 8, fix_left: bool = False) -> newton.Model:
    builder = newton.ModelBuilder()
    _add_cloth(builder, n, fix_left=fix_left)
    builder.color()
    return builder.finalize(device=str(device))


def _chain_model(device: torch.device, links: int = 3, free_boxes: int = 0) -> newton.Model:
    builder = newton.ModelBuilder()
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    hx = 0.1
    joints, prev = [], -1
    for i in range(links):
        link = builder.add_link(xform=wp.transform(wp.vec3(hx + 2 * hx * i, 0.0, 1.5), wp.quat_identity()))
        builder.add_shape_box(link, hx=hx, hy=0.03, hz=0.03, cfg=_shape_cfg())
        parent_xform = (
            wp.transform(wp.vec3(0.0, 0.0, 1.5), wp.quat_identity())
            if prev < 0
            else wp.transform(wp.vec3(hx, 0, 0), wp.quat_identity())
        )
        joints.append(
            builder.add_joint_revolute(
                parent=prev,
                child=link,
                axis=wp.vec3(0, 1, 0),
                parent_xform=parent_xform,
                child_xform=wp.transform(wp.vec3(-hx, 0, 0), wp.quat_identity()),
                custom_attributes={"vbd:joint_is_hard": 0} if vbd_access.HAS_VBD_PENALTY else {},
            )
        )
        prev = link
    if joints:
        builder.add_articulation(joints)
    for i in range(free_boxes):
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.5 + 0.3 * i, 0.058), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.06, hy=0.06, hz=0.05, cfg=_shape_cfg())
    builder.color()
    return builder.finalize(device=str(device))


def _box_model(device: torch.device, height: float = 0.058, cloth: bool = False, ground: bool = True) -> newton.Model:
    builder = newton.ModelBuilder()
    if ground:
        builder.add_ground_plane(cfg=_shape_cfg())
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, height), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.06, hy=0.06, hz=0.05, cfg=_shape_cfg())
    if cloth:
        _add_cloth(builder, 8, pos=(-0.08, -0.08, height + 0.3))
    builder.color()
    return builder.finalize(device=str(device))


def _run(
    solver: SolverNeDO | newton.solvers.SolverVBD,
    model: newton.Model,
    steps: int,
    dt: float,
    contacts: newton.Contacts | None = None,
) -> newton.State:
    s0, s1, control = model.state(), model.state(), model.control()
    if model.joint_count:
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    for _ in range(steps):
        s0.clear_forces()
        solver.step(s0, s1, control, contacts, dt)
        s0, s1 = s1, s0
    return s0


def _vbd_reference(model: newton.Model, iterations: int) -> newton.solvers.SolverVBD:
    """Use soft penalties when available and converged compliant VBD on Newton 1.9."""
    if not vbd_access.HAS_VBD_PENALTY:
        return newton.solvers.SolverVBD(model, iterations=iterations)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return newton.solvers.SolverVBD(model, iterations=iterations, rigid_compliant_alm=False)


class TestNeDOCheckpoints(unittest.TestCase):
    pass


class TestNeDONetwork(unittest.TestCase):
    pass


class TestSolverNeDO(unittest.TestCase):
    pass


# ---------------------------------------------------------------------------------------------- checkpoints
def test_packaged_checkpoints_load(test: TestNeDOCheckpoints, device: torch.device) -> None:
    """The checkpoints of the package load into their classes, with the networks of the trainings."""
    for name, digest in (
        ("nedo_deformable_g12.pt", "c7e90bca9149afd608c5d61ef925029d6d8a5d18977505fdde06a76fd0321d72"),
        ("nedo_rigid.pt", "5858fcf6e42f92be203b016dab55ea3ef889f3fd91febc1d9df9ee50664d3448"),
        ("nedo_rigid_world.pt", "766e5fa603aeee1694c1cf5689e5b7ebd49c48bbf8ee415dde078e636710e53d"),
    ):
        test.assertEqual(hashlib.sha256((WEIGHTS / name).read_bytes()).hexdigest(), digest)
    rigid, deformable = NeDORigidMaximal(), NeDODeformable()
    test.assertEqual(
        rigid.network.settings(),
        {
            "input_size": 46,
            "width": 256,
            "vector_size": 6,
            "scale_size": 2,
            "depth": 1,
            "initial_scale": 1.0e-4,
            "history_window": 3,
            "initial_rotational_scale": 1.0e-4,
            "scale_carry_ratio": None,
            "scale_response": "absolute",
        },
    )
    test.assertEqual(sum(p.numel() for p in rigid.network.parameters()), 935944)
    test.assertEqual((deformable.network.input_size, deformable.network.width), (23, 96))
    test.assertEqual((deformable.network.history_window, deformable.network.scale_response), (3, "absolute"))
    test.assertFalse(any(p.requires_grad for p in rigid.network.parameters()))
    test.assertIn("nedo_rigid.pt", repr(rigid))
    test.assertIn("training_step=1000000", repr(rigid))
    # what the training did around the network: the group and the history are the defaults of the optimizer; the
    # training drew the start of the iterate from the three values of the solver
    test.assertEqual(
        rigid.metadata,
        {
            "source": "one-ring-soft-log-rms-local-sender-per-body-absolute",
            "source_sha256": "b3f7fe3774c669e16de0ca079b64904abf5ecab2dfbfe359b6bf31d6006aa932",
            "training_step": 1000000,
            "scale_by": "body",
            "history_at_step_start": "carry",
            "initialization": "mixed",
            "skipped_training_steps": 0,
        },
    )
    test.assertEqual((rigid.scale_by, rigid.history_at_step_start), ("body", "carry"))
    test.assertEqual(deformable.checkpoint.name, "nedo_deformable_g12.pt")
    test.assertEqual(deformable.metadata["source"], "deformable_v2_h3_g12_1m")
    test.assertIs(NeuralDynamicsOptimizer.registered("NeDORigidMaximal"), NeDORigidMaximal)
    test.assertIs(NeuralDynamicsOptimizer.registered("NeDODeformable"), NeDODeformable)


def test_optimizer_options(test: TestNeDOCheckpoints, device: torch.device) -> None:
    """An optimizer with options and no checkpoint uses the file of the package; a wrong value raises."""
    rigid = NeDORigidMaximal(scale_by="articulation", history_at_step_start="clear")
    test.assertEqual(
        (rigid.scale_by, rigid.history_at_step_start, rigid.checkpoint.name),
        ("articulation", "clear", "nedo_rigid_world.pt"),
    )
    test.assertEqual(NeDORigidMaximal(checkpoint=rigid.checkpoint).scale_by, "world")
    with test.assertRaisesRegex(ValueError, "scale_by"):
        NeDORigidMaximal(checkpoint=WEIGHTS / "nedo_rigid.pt", scale_by="world")
    with test.assertRaisesRegex(ValueError, "scale_by"):
        NeDORigidMaximal(checkpoint=rigid.checkpoint, scale_by="body")
    deformable = NeDODeformable()
    test.assertEqual(deformable.history_at_step_start, "carry")
    with test.assertRaisesRegex(ValueError, "scale_by"):
        NeDORigidMaximal(scale_by="planet")
    with test.assertRaisesRegex(TypeError, "scale_by"):
        NeDODeformable(scale_by="vertex")
    with test.assertRaisesRegex(ValueError, "history_at_step_start"):
        NeDODeformable(history_at_step_start="sometimes")
    with test.assertRaisesRegex(ValueError, "holds the weights of NeDODeformable"):
        NeDORigidMaximal(checkpoint=WEIGHTS / "nedo_deformable_g12.pt")

    # A class that derives from the holder of a file loads the file; the holder stays the registered class.
    class Derived(NeDORigidMaximal):
        pass

    try:
        test.assertEqual(Derived().checkpoint.name, "nedo_rigid.pt")
        test.assertIs(NeuralDynamicsOptimizer.registered("NeDORigidMaximal"), NeDORigidMaximal)
        with test.assertRaisesRegex(ValueError, "holds the weights of NeDODeformable"):
            Derived(checkpoint=WEIGHTS / "nedo_deformable_g12.pt")
    finally:
        del NeuralDynamicsOptimizer.registry["Derived"]  # the class of this test leaves no name behind


def test_unsupported_setting_raises(test: TestNeDOCheckpoints, device: torch.device) -> None:
    """A checkpoint with a network setting outside the closed list is an error, not a fallback."""
    manifest, state = checkpoint_file.read(WEIGHTS / "nedo_deformable_g12.pt")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "changed.pt"
        checkpoint_file.write(path, manifest, state)
        test.assertEqual(NeDODeformable(checkpoint=path).network.settings(), manifest["settings"])
        incomplete = dict(state)
        del incomplete["position_encoder.0.weight"]
        checkpoint_file.write(path, manifest, incomplete)
        with test.assertRaisesRegex(RuntimeError, "position_encoder"):
            NeDODeformable(checkpoint=path)
        legacy = {**manifest["settings"], "input_size": 22, "scale_response": "original"}
        checkpoint_file.write(path, {"model": "NeDODeformable", "settings": legacy}, state)
        with test.assertRaisesRegex(ValueError, "scale_response.*absolute"):
            NeDODeformable(checkpoint=path)
        for key, value, pattern in (
            ("scale_carry_ratio", 10.0, "scale_carry_ratio"),
            ("scale_response", "log_reciprocal", "scale_response"),
            ("width", 97, "width"),
            ("input_size", 9, "input_size"),  # the size of a window of 1; the file has a window of 3
            ("history_window", 0, "history_window"),
            ("neighbours", 2, "differ from the arguments"),
        ):
            settings = {**manifest["settings"], key: value}
            checkpoint_file.write(path, {"model": "NeDODeformable", "settings": settings}, state)
            with test.assertRaisesRegex(ValueError, pattern):
                NeDODeformable(checkpoint=path)
        manifest, state = checkpoint_file.read(WEIGHTS / "nedo_rigid.pt")
        checkpoint_file.write(
            path, {"model": "NeDORigidMaximal", "settings": {**manifest["settings"], "input_size": 18}}, state
        )
        with test.assertRaisesRegex(ValueError, "input_size"):
            NeDORigidMaximal(checkpoint=path)
        for key, value in (
            ("scale_carry_ratio", 0.5),
            ("initial_rotational_scale", 0.0),
            ("scale_size", 6),
            ("scale_response", "linear"),
        ):
            checkpoint_file.write(
                path, {"model": "NeDORigidMaximal", "settings": {**manifest["settings"], key: value}}, state
            )
            with test.assertRaisesRegex(ValueError, key):
                NeDORigidMaximal(checkpoint=path)
        checkpoint_file.write(path, {"model": "SolverNeDO", "settings": manifest["settings"]}, state)
        with test.assertRaisesRegex(ValueError, "unknown NeuralDynamicsOptimizer"):
            NeDORigidMaximal(checkpoint=path)


# -------------------------------------------------------------------------------------------- network parity
def test_rigid_local_parity(test: TestNeDONetwork, device: torch.device) -> None:
    """Compare with the training implementation on parallel joints, a pinned link and isolated bodies."""
    ref = torch.load(REFERENCE / "nedo_rigid_local_parity.pt", map_location=device, weights_only=True)
    n = len(ref["kinematic"])
    ids = torch.arange(n, device=device)
    graph = Graph(ref["pairs"], n, ids, ~ref["kinematic"])
    offsets, sources = dynamic_ring(graph, wp.get_device(str(device)))
    features = torch.empty_like(ref["features"])
    _launch(
        OK.evaluate_local_rigid_features,
        n,
        [_view(ref[key]) for key in ("gradient", "last_gradient", "last_update", "older")]
        + [_view(graph.free), offsets, sources, _view(ref["log_scale"])],
        [wp.from_torch(features)],
    )
    torch.testing.assert_close(features, ref["features"], atol=3.0e-6, rtol=2.0e-6)
    net = NeDORigidMaximal().network.to(device)
    direction, scale = net(
        features, graph.source, graph.target, graph.inv_degree, ids, graph.inv_group_size, ref["log_scale"]
    )
    torch.testing.assert_close(direction, ref["direction"], atol=1.0e-4, rtol=1.0e-5)
    torch.testing.assert_close(scale, ref["new_log_scale"], atol=1.0e-4, rtol=1.0e-5)


def test_local_impact(test: TestSolverNeDO, device: torch.device) -> None:
    """An impact can affect a neighbour but cannot reach a distant link or a separate box in one iteration."""
    model = _chain_model(device, 5, free_boxes=1)
    optimizer = SolverNeDO(model, precision="fp32", compile=False).rigid_optimizer
    test.assertEqual(optimizer.log_scale.shape, (6, 2))
    data = NeDOStateData(
        body_q=wp.to_torch(model.body_q),
        body_forces=torch.ones(6, 3, device=device),
        body_torques=torch.zeros(6, 3, device=device),
    )
    optimizer.initialize(data)
    before = optimizer.iterate(data, True).clone()
    scales = optimizer._new_log_scale.clone()
    data.body_forces[0, 0] = 1.0e5
    after = optimizer.iterate(data, True)
    test.assertFalse(torch.equal(before[1], after[1]))
    torch.testing.assert_close(before[3:], after[3:], atol=1.0e-10, rtol=1.0e-5)
    torch.testing.assert_close(scales[3:], optimizer._new_log_scale[3:], atol=1.0e-5, rtol=1.0e-6)


def test_rigid_network_parity(test: TestNeDONetwork, device: torch.device) -> None:
    """The inputs and the network of NeDO rigid reproduce the tensors recorded from the training code: two
    worlds, an articulation and a free body in each, one kinematic body."""
    ref = torch.load(REFERENCE / "nedo_rigid_parity.pt", weights_only=True)
    ref = {
        k: v.to(device=device, dtype=torch.float32 if v.is_floating_point() else v.dtype)
        for k, v in ref.items()
        if k != "start"
    }
    net = NeDORigidMaximal(scale_by="world").network.to(device)
    world, body_object, kinematic = ref["world"], ref["object"], ref["kinematic"]
    graph = Graph(ref["pairs"], len(world), world, ~kinematic)  # one pair of step scales per world
    features = _rigid_features(
        ref["gradient"], ref["last_gradient"], ref["last_update"], ref["older"], kinematic, body_object
    )
    test.assertEqual(tuple(features.shape), (7, 42))
    test.assertLess(float((features - ref["features"]).abs().max()), 1.0e-5)
    with torch.no_grad():
        direction, new_scale = net(
            ref["features"], graph.source, graph.target, graph.inv_degree, world, graph.inv_group_size, ref["log_scale"]
        )
    test.assertLess(float((direction - ref["direction"]).abs().max()), 1.0e-4)
    test.assertLess(float((new_scale - ref["new_log_scale"]).abs().max()), 1.0e-4)
    # the step of the kernel in the frame of each body: the frames of this recording are the world frame
    count = len(world)
    identity = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (count, 1))
    kept = wp.zeros((count, 6), dtype=float, device=wp.get_device(str(device)))
    update = wp.zeros((count, 6), dtype=float, device=kept.device)
    _launch(
        OK.evaluate_rigid_update,
        count,
        [
            wp.array(identity, dtype=wp.quat, device=kept.device),
            _view(~kinematic),
            _view(world),
            _view(direction),
            _view(new_scale),
        ],
        [kept, update],
    )
    update = wp.to_torch(update)
    free = ~kinematic
    test.assertLess(float((update[free] / ref["update"][free] - 1.0).abs().max()), 1.0e-3)
    test.assertEqual(float(update[kinematic].abs().max()), 0.0)
    test.assertTrue(torch.equal(wp.to_torch(kept)[free], direction[free]))


def test_rigid_history_transport_parity(test: TestNeDONetwork, device: torch.device) -> None:
    """The history of NeDO rigid in the frame of a turned body equals the transport of the training code."""
    ref = torch.load(REFERENCE / "nedo_rigid_parity.pt", weights_only=True)
    ref = {
        k: v.to(device=device, dtype=torch.float32 if v.is_floating_point() else v.dtype)
        for k, v in ref.items()
        if k != "start"
    }
    names = ("last_gradient", "last_update", "older")
    history = [_view(ref[name]) for name in names]
    rotation = _view(ref["old_q"], wp.quat)
    body_q = torch.cat((torch.zeros(len(ref["new_q"]), 3, device=device), ref["new_q"]), -1)
    _launch(OK.transport_rigid_history, len(body_q), [_view(body_q, wp.transform)], [rotation, *history])
    for name, value in zip(names, history, strict=True):
        expected = ref["moved_" + name]
        test.assertLess(float((wp.to_torch(value) - expected).abs().max() / expected.abs().max()), 1.0e-5, name)
    test.assertTrue(torch.equal(wp.to_torch(rotation), ref["new_q"]))


def test_history_store(test: TestNeDONetwork, device: torch.device) -> None:
    """The history kernels shift the stored pairs by one iteration and take the new step scale; a group with a
    value that is not finite, in a node or in its step scale, gets the start history."""
    generator = torch.Generator().manual_seed(3)
    nodes, vector, width = 7, 6, 24  # a history window of 3
    group = torch.tensor([0, 0, 0, 1, 1, 2, 2], device=device)
    values = {
        name: torch.randn(nodes, size, generator=generator).to(device)
        for name, size in (("gradient", vector), ("update", vector), ("proposed", vector))
    }
    values["proposed"][4, 2] = float("nan")  # a node of group 1
    old = {
        name: torch.randn(nodes, size, generator=generator).to(device)
        for name, size in (("last_gradient", vector), ("last_update", vector), ("older", width))
    }
    initial = torch.tensor([[-9.0, -7.0]], device=device).expand(3, -1)
    new_scale = torch.randn(3, 2, generator=generator).to(device)
    new_scale[2, 1] = float("inf")  # the step scale of group 2
    stored = {name: _view(value) for name, value in old.items()}
    log_scale = _view(torch.zeros(3, 2, device=device))
    flag = wp.zeros(3, dtype=wp.int32, device=log_scale.device)
    gradient, update, nodes_group = _view(values["gradient"]), _view(values["update"]), _view(group)
    _launch(OK.start_history_check, 3, [_view(new_scale)], [flag])
    _launch(OK.flag_history_not_finite, nodes, [gradient, update, _view(values["proposed"]), nodes_group], [flag])
    _launch(OK.store_history, nodes, [gradient, update, nodes_group, flag], list(stored.values()))
    _launch(OK.store_log_scale, 3, [_view(new_scale), _view(initial), flag], [log_scale])
    test.assertEqual(flag.numpy().tolist(), [0, 1, 1])
    kept = group == 0
    shifted = torch.cat((old["last_gradient"], old["last_update"], old["older"]), -1)[:, :width]
    for name, expected in (
        ("last_gradient", values["gradient"]),
        ("last_update", values["update"]),
        ("older", shifted),
    ):
        value = wp.to_torch(stored[name])
        test.assertTrue(torch.equal(value[kept], expected[kept]), name)
        test.assertEqual(float(value[~kept].abs().max()), 0.0, name)
    test.assertTrue(torch.equal(wp.to_torch(log_scale)[0], new_scale[0]))
    test.assertTrue(torch.equal(wp.to_torch(log_scale)[1:], initial[1:]))


def test_applied_direction(test: TestNeDONetwork, device: torch.device) -> None:
    """A body whose update the solver applied unchanged keeps the direction of the network bit for bit; a body
    whose update the solver shortened gets the applied step in its frame over the step scale."""
    generator = torch.Generator().manual_seed(5)
    rotation = torch.nn.functional.normalize(torch.randn(3, 4, generator=generator), dim=-1).to(device)
    direction = torch.tanh(torch.randn(3, 6, generator=generator)).to(device)
    new_scale = torch.tensor([[-8.0, -6.5]], device=device)
    scale = new_scale.exp().repeat_interleave(3, dim=-1)
    step = scale * direction
    proposed = torch.cat((_quat_rotate(rotation, step[:, :3]), _quat_rotate(rotation, step[:, 3:])), -1)
    applied = proposed.clone()
    applied[1] *= 0.25  # shortened by a truncation
    applied[2] = 0.0  # not applied
    stored = _view(direction)
    _launch(
        OK.evaluate_applied_direction,
        3,
        [
            _view(applied),
            _view(proposed),
            _view(rotation, wp.quat),
            _view(torch.zeros(3, device=device).long()),
            _view(new_scale),
        ],
        [stored],
    )
    stored = wp.to_torch(stored)
    test.assertTrue(torch.equal(stored[0], direction[0]))
    np.testing.assert_allclose(stored[1].cpu().numpy(), 0.25 * direction[1].cpu().numpy(), rtol=1.0e-4, atol=1.0e-6)
    test.assertEqual(float(stored[2].abs().max()), 0.0)


def test_update_filters(test: TestNeDONetwork, device: torch.device) -> None:
    """The solver applies no row of a kinematic body or particle and no row that is not finite; every other row
    it applies bit for bit."""
    generator = torch.Generator().manual_seed(7)
    warp_device = wp.get_device(str(device))
    update = torch.randn(4, 6, generator=generator).to(device)
    update[1, 4] = float("nan")
    inv_mass = torch.tensor([1.0, 1.0, 0.0, 2.0], device=device)  # body 2 is kinematic
    body_update = wp.zeros((4, 6), dtype=float, device=warp_device)
    _launch(K.filter_body_update, 4, [_view(update), _view(inv_mass)], [body_update])
    filtered = wp.to_torch(body_update)
    test.assertTrue(torch.equal(filtered[[0, 3]], update[[0, 3]]))
    test.assertEqual(float(filtered[[1, 2]].abs().max()), 0.0)
    # a body that the truncation did not shorten keeps its update
    applied = _view(torch.full((4, 6), 9.0, device=device))
    proposed = wp.zeros(4, dtype=wp.transform, device=warp_device)
    final = wp.clone(proposed)
    wp.to_torch(final)[3, 0] = 0.5
    _launch(
        K.keep_update_without_truncation,
        4,
        [proposed, final, body_update],
        [applied],
    )
    test.assertTrue(torch.equal(wp.to_torch(applied)[:3], filtered[:3]))
    test.assertEqual(float(wp.to_torch(applied)[3].min()), 9.0)

    displacement = torch.randn(4, 3, generator=generator).to(device)
    displacement[0, 0] = float("inf")
    active = int(newton.ParticleFlags.ACTIVE)
    flags = torch.tensor([active, active, 0, active], device=device)  # particle 2 is not active
    mass = torch.tensor([1.0, 1.0, 1.0, 0.0], device=device)  # particle 3 is kinematic
    particle_update = wp.zeros(4, dtype=wp.vec3, device=warp_device)
    _launch(K.filter_particle_update, 4, [_view(displacement, wp.vec3), _view(flags), _view(mass)], [particle_update])
    filtered = wp.to_torch(particle_update)
    test.assertTrue(torch.equal(filtered[1], displacement[1]))
    test.assertEqual(float(filtered[[0, 2, 3]].abs().max()), 0.0)
    total = _view(torch.ones(4, 3, device=device), wp.vec3)
    _launch(K.add_particle_update, 4, [particle_update], [total])
    test.assertTrue(torch.equal(wp.to_torch(total), 1.0 + filtered))
    change = wp.zeros(4, dtype=wp.vec3, device=warp_device)
    _launch(K.particle_position_change, 4, [_view(torch.ones(4, 3, device=device), wp.vec3), total], [change])
    test.assertTrue(torch.equal(wp.to_torch(change), wp.to_torch(total) - 1.0))


def test_frame_fit_parity(test: TestNeDONetwork, device: torch.device) -> None:
    """The frame fit kernel reproduces the frames recorded from the training code."""
    ref = torch.load(REFERENCE / "nedo_frame_parity.pt", weights_only=True)
    group = torch.arange(len(ref["positions"]), device=device)
    graph = Graph(ref["mesh_edges"], len(group), group, torch.ones_like(group, dtype=torch.bool))
    frames = torch.zeros(len(group), 3, 3, device=device)
    wp.launch(
        K.fit_local_frames,
        dim=len(group),
        device=wp.get_device(str(device)),
        inputs=[
            wp.from_torch(ref["positions"].to(device).contiguous(), dtype=wp.vec3),
            wp.from_torch(graph.source.to(torch.int32).contiguous(), dtype=wp.int32),
            wp.from_torch(graph.row_ptr.to(torch.int32).contiguous(), dtype=wp.int32),
            wp.from_torch(ref["rest_edge"].to(device).contiguous(), dtype=wp.vec3),
            wp.from_torch(ref["rest_frame"].to(device).contiguous(), dtype=wp.mat33),
        ],
        outputs=[wp.from_torch(frames, dtype=wp.mat33)],
    )
    test.assertLess(float((frames - ref["frames"].to(device)).abs().max()), 1.0e-4)


def test_network_with_two_step_scales(test: TestNeDONetwork, device: torch.device) -> None:
    """A network with two step scales gives two values per group; it has a rotational start scale and a carry
    ratio, and a network with one step scale has neither."""
    torch.manual_seed(0)
    net = NeDONetwork(18, 16, 6, 2, initial_scale=1.0e-3, initial_rotational_scale=1.0e-2, scale_carry_ratio=1.0e6)
    net = net.to(device)
    test.assertEqual(net.scale_head[-1].out_features, 2)
    test.assertEqual(net.initial_log_scale, [math.log(1.0e-3), math.log(1.0e-2)])
    group = torch.tensor([0, 0, 1], device=device)
    graph = Graph(torch.tensor([[0, 1]]), 3, group, torch.ones(3, dtype=torch.bool, device=device))
    log_scale = torch.zeros(2, 2, device=device)
    with torch.no_grad():
        direction, new_scale = net(
            torch.randn(3, 18, device=device),
            graph.source,
            graph.target,
            graph.inv_degree,
            group,
            graph.inv_group_size,
            log_scale,
        )
    test.assertEqual((tuple(direction.shape), tuple(new_scale.shape)), ((3, 6), (2, 2)))
    test.assertEqual(NeDODeformable().network.initial_log_scale, [START_LOG_SCALE])
    for arguments in ({"initial_rotational_scale": 1.0e-2}, {"scale_carry_ratio": 1.0e6}):
        with test.assertRaisesRegex(ValueError, "two step scales"):
            NeDONetwork(18, 16, 6, 2, **arguments)
        with test.assertRaisesRegex(ValueError, "two step scales"):
            NeDONetwork(23, 96, 3, 1, history_window=3, scale_response="absolute", **arguments)


def test_scale_response(test: TestNeDONetwork, device: torch.device) -> None:
    """The change of the log step scale is ``2 tanh(c / 2) - 1`` for the response ``"original"`` and
    ``sign(c) log(1 + log(1 + |c|))`` for ``"log_reciprocal"``, with ``c`` the output of the scale head."""
    torch.manual_seed(0)
    group = torch.tensor([0, 0, 1, 2], device=device)
    graph = Graph(torch.tensor([[0, 1]]), 4, group, torch.ones(4, dtype=torch.bool, device=device))
    features = torch.randn(4, 18, device=device)
    log_scale = torch.tensor([[-9.0, -7.0], [-3.0, -11.0], [-5.0, -8.0]], device=device)
    arguments = {"initial_scale": 1.0e-3, "initial_rotational_scale": 1.0e-2, "scale_carry_ratio": 1.0e8}
    original = NeDONetwork(18, 16, 6, 2, **arguments).to(device)
    with torch.no_grad():
        # scale head outputs of both signs and of a large size
        original.scale_head[-1].weight.mul_(40.0)
        hidden = original.trunk(features, graph.source, graph.target, graph.inv_degree)
        pooled = torch.zeros(3, 16, device=device).index_add_(0, group, hidden) * graph.inv_group_size
        controller = original.scale_head(pooled).double()
    test.assertTrue(bool((controller > 1.0).any()) and bool((controller < -1.0).any()))
    expected = {
        "original": 2.0 * torch.tanh(controller / 2.0) - 1.0,
        "log_reciprocal": torch.sign(controller) * torch.log1p(torch.log1p(controller.abs())),
    }
    for response, change in expected.items():
        net = NeDONetwork(18, 16, 6, 2, scale_response=response, **arguments).to(device)
        net.load_state_dict(original.state_dict())
        test.assertEqual(net.settings()["scale_response"], response)
        with torch.no_grad():
            direction, new_scale = net(
                features, graph.source, graph.target, graph.inv_degree, group, graph.inv_group_size, log_scale
            )
        np.testing.assert_allclose((new_scale - log_scale).cpu().numpy(), change.cpu().numpy(), atol=2.0e-5)
        test.assertEqual(tuple(direction.shape), (4, 6))
    # the same size for a longer and for a shorter step
    test.assertTrue(torch.allclose(expected["log_reciprocal"].abs(), torch.log1p(torch.log1p(controller.abs()))))
    with test.assertRaisesRegex(ValueError, "scale_response"):
        NeDONetwork(18, 16, 6, 2, scale_response="linear", **arguments)
    with test.assertRaisesRegex(ValueError, "two step scales"):
        NeDONetwork(9, 16, 3, 1, scale_response="log_reciprocal")
    # A scale head at exactly zero, the start of a training, still has the unit derivative of the response.
    net = NeDONetwork(18, 16, 6, 2, scale_response="log_reciprocal", **arguments).to(device)
    torch.nn.init.zeros_(net.scale_head[-1].weight)
    torch.nn.init.zeros_(net.scale_head[-1].bias)
    _, new_scale = net(features, graph.source, graph.target, graph.inv_degree, group, graph.inv_group_size, log_scale)
    test.assertTrue(torch.equal(new_scale, log_scale))
    new_scale.sum().backward()
    np.testing.assert_allclose(net.scale_head[-1].bias.grad.cpu().numpy(), [3.0, 3.0])


# ----------------------------------------------------------------------------------------------------- solver
class _FixedUpdate(NeuralDynamicsOptimizer):
    """Propose a known update and record the configuration seen on each call."""

    def __init__(self, update: torch.Tensor):
        super().__init__()
        self.update = update
        self.starts = []
        self.proposals = []
        self.commits = []

    def initialize(self, data: NeDOStateData) -> None:
        self.data = data
        self.starts.append((data.body_q, data.particle_q))

    def iterate(self, data: NeDOStateData, clear_history: bool) -> torch.Tensor:
        self.proposals.append((clear_history, data.body_q.clone(), data.particle_q.clone()))
        return self.update

    def commit(self, applied: torch.Tensor) -> None:
        self.commits.append((applied.clone(), self.data.body_q.clone(), self.data.particle_q.clone()))


def _inertia_torque(rotation: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    count, device = len(rotation), rotation.device
    zero = torch.zeros(count, 3, device=device)
    mass = _view(torch.ones(count, device=device))
    inertia = torch.diag(torch.tensor([0.001, 0.003, 0.0035], device=device)).expand(count, -1, -1)
    torque = _view(zero, wp.vec3)
    _launch(
        K.evaluate_body_inertia_force,
        count,
        [
            0.01,
            _view(torch.cat((zero, rotation), dim=1), wp.transform),
            _view(torch.cat((zero, target), dim=1), wp.transform),
            mass,
            mass,
            _view(inertia, wp.mat33),
            _view(zero, wp.vec3),
        ],
        [_view(zero, wp.vec3), torque],
    )
    return wp.to_torch(torque)


def test_rotational_inertia_gradient(test: TestSolverNeDO, device: torch.device) -> None:
    """Compare the world torque with the negative central difference of the rotation energy at identity."""
    theta = np.array([0.15, 0.2, 0.0])
    angle = np.linalg.norm(theta)
    v = theta * (np.sin(angle / 2) / angle)
    w = np.cos(angle / 2)
    inertia = np.diag([0.001, 0.003, 0.0035])

    def energy(axis: np.ndarray, step: float) -> float:
        # Quaternion product inverse(R(step)) * R_star, evaluated in double precision.
        u, s = -axis * np.sin(step / 2), np.cos(step / 2)
        xyz = s * v + w * u + np.cross(u, v)
        length = np.linalg.norm(xyz)
        log = xyz * (2 * np.arctan2(length, s * w - u @ v) / length)
        return log @ inertia @ log / (2 * 0.01**2)

    eps = 1.0e-6
    expected = [(energy(a, -eps) - energy(a, eps)) / (2 * eps) for a in np.eye(3)]
    rotation = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)
    target = torch.tensor([[*v, w]], device=device)
    np.testing.assert_allclose(_inertia_torque(rotation, target)[0].cpu().numpy(), expected, atol=2.0e-6)


def test_rotational_inertia_at_target(test: TestSolverNeDO, device: torch.device) -> None:
    """The RMS normalization must see exact zeros for identical and sign-flipped orientations."""
    rng = torch.Generator(device=device).manual_seed(7)
    rotation = torch.nn.functional.normalize(torch.randn(4096, 4, device=device, generator=rng))
    for target in (rotation, -rotation):
        test.assertEqual(_inertia_torque(rotation, target).count_nonzero().item(), 0)


def test_projected_translation(test: TestSolverNeDO, device: torch.device) -> None:
    """Measuring a translation after projection must not add rotation to the optimizer history."""
    rng = torch.Generator(device=device).manual_seed(17)
    rotation = torch.nn.functional.normalize(torch.randn(4096, 4, device=device, generator=rng))
    zero = torch.zeros(4096, 3, device=device)
    before = _view(torch.cat((zero, rotation), dim=1), wp.transform)
    after = _view(torch.cat((zero + 0.01, rotation), dim=1), wp.transform)
    applied = _view(torch.empty(4096, 6, device=device))
    _launch(K.body_pose_change, len(rotation), [before, after, _view(zero, wp.vec3)], [applied])
    test.assertEqual(wp.to_torch(applied)[:, 3:].count_nonzero().item(), 0)


def test_mimic_sliders(test: TestSolverNeDO, device: torch.device) -> None:
    """Two sliders share a coordinate. The optimizer must commit the projected motion on every iteration."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    joints = []
    for mass in (1.0, 4.0):
        link = builder.add_link(mass=mass, inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        joint = builder.add_joint_prismatic(-1, link, axis=newton.Axis.X)
        joints.append(joint)
    builder.add_articulation(joints)
    builder.set_joint_mimic(joints[1], joints[0])
    builder.color()
    model = builder.finalize(device=str(device))
    solver = SolverNeDO(model, iterations=10, compile=False)
    s0, s1 = model.state(), model.state()
    wp.to_torch(s0.body_qd)[0, 0] = 1.0
    optimizer = solver.rigid_optimizer
    iterate, commit = optimizer.iterate, optimizer.commit
    proposals, changes = [], []

    def propose(data: NeDOStateData, first: bool) -> torch.Tensor:
        update = iterate(data, first)
        proposals.append((data.body_q[:, :3].clone(), update[:, :3].clone()))
        return update

    def record(applied: torch.Tensor) -> None:
        changes.append((wp.to_torch(s0.body_q)[:, :3].clone(), applied[:, :3].clone()))
        commit(applied)

    with patch.object(optimizer, "iterate", propose), patch.object(optimizer, "commit", record):
        solver.step(s0, s1, None, None, 0.01)
    test.assertEqual(len(changes), 10)
    for (before, update), (after, applied) in zip(proposals, changes, strict=True):
        # Projection preserves the mass-weighted position of the proposed pair.
        x = (before + update)[:, 0]
        expected = (x[0] + 4.0 * x[1]) / 5.0
        torch.testing.assert_close(after[:, 0], expected.expand(2), atol=1.0e-8, rtol=1.0e-5)
        torch.testing.assert_close(applied, after - before, atol=1.0e-8, rtol=1.0e-5)
    torch.testing.assert_close(wp.to_torch(s1.body_q)[:, :3], changes[-1][0])


def test_mimic_truncation(test: TestSolverNeDO, device: torch.device) -> None:
    """The particle DAT pass can shorten the motion of a body again after mimic projection."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    joints = []
    for y in (-0.1, 0.1):
        pose = wp.transform(wp.vec3(0.0, y, 0.0), wp.quat_identity())
        link = builder.add_link(xform=pose)
        builder.add_shape_box(link, hx=0.01, hy=0.01, hz=0.01)
        joints.append(builder.add_joint_prismatic(-1, link, axis=newton.Axis.X, parent_xform=pose))
    builder.add_articulation(joints)
    # The 20 mm offset pushes the follower past its DAT limit even after the first truncation.
    builder.set_joint_mimic(joints[1], joints[0], coeffs=(0.02, 1.0))
    _add_cloth(builder, n=2)
    builder.color()
    model = builder.finalize(device=str(device))
    update = torch.zeros(2, 6, device=device)
    update[0, 0] = 0.1
    rigid = _FixedUpdate(update)
    solver = SolverNeDO(
        model,
        iterations=3,
        rigid_optimizer=rigid,
        particle_optimizer=_FixedUpdate(torch.zeros(model.particle_count, 3, device=device)),
        rigid_soft_enable_dat=True,
        collision_pipeline=newton.CollisionPipeline(model, soft_contact_gap=0.01),
    )
    projected = []
    project = vbd_access.project_joint_mimics

    def record_projection(model, body_q, *args):
        project(model, body_q, *args)
        projected.append(body_q.numpy()[1, 0])

    with patch.object(vbd_access, "project_joint_mimics", record_projection):
        solver.step(model.state(), model.state(), None, None, 0.01)
    test.assertEqual(len(projected), solver.iterations)
    for x, (_, before, _), (applied, after, _) in zip(projected, rigid.proposals, rigid.commits, strict=True):
        test.assertLess(after[1, 0].item(), x - 1.0e-3)
        torch.testing.assert_close(applied[:, :3], after[:, :3] - before[:, :3], atol=1.0e-8, rtol=1.0e-5)
    # The follower moved through projection. The DAT motion budget limited the 100 mm proposal.
    first = rigid.commits[0][0][:, 0]
    test.assertGreater(first[1].item(), 0.0)
    test.assertLess(first.sum().item(), 0.1)


def test_nonfinite_deployment(test: TestSolverNeDO, device: torch.device) -> None:
    """A nonfinite direction or log-scale change must fail the first deployed call."""
    model = _box_model(device, ground=False)
    solver = SolverNeDO(model, iterations=1, compile=False)
    optimizer = solver.rigid_optimizer
    deployed = optimizer._deployed_call
    for index in (0, 1):

        def poison(*inputs, index=index):
            outputs = deployed(*inputs)
            outputs[index].fill_(float("nan"))
            return outputs

        with patch.object(optimizer, "_deployed_call", poison), test.assertRaisesRegex(RuntimeError, "not finite"):
            solver.step(model.state(), model.state(), None, None, 0.01)
        test.assertFalse(optimizer._checked)


def test_example_frame(test: TestSolverNeDO, device: torch.device) -> None:
    """Construction leaves the scene at frame zero. Warm-up and replay each advance one frame."""
    model = _box_model(device, height=0.3, ground=False)
    scene = ExampleNeDO(
        Mock(),
        Mock(),
        model,
        sim_dt=FRAME_DT,
        camera=(wp.vec3(0.0), 0.0, 0.0),
        contact=False,
        solver_options={"compile": False},
    )
    np.testing.assert_array_equal(scene.state_0.body_q.numpy(), model.body_q.numpy())
    test.assertEqual(scene.frame, 0)
    test.assertEqual(scene.sim_time, 0.0)
    for frame in (1, 2):
        height = scene.state_0.body_q.numpy()[0, 2]
        scene.step()
        test.assertEqual(scene.frame, frame)
        test.assertAlmostEqual(scene.sim_time, frame * FRAME_DT)
        test.assertLess(scene.state_0.body_q.numpy()[0, 2], height)
    test.assertEqual(scene.graph is not None, model.device.is_cuda)


def test_shared_iteration(test: TestSolverNeDO, device: torch.device) -> None:
    """Both proposals see one configuration. Both commits see the changes after both truncation passes."""
    model = _box_model(device, cloth=True, ground=False)
    model.gravity.zero_()
    for dat in (False, True):
        # The box and cloth are far apart. Only the DAT motion budget can shorten these changes.
        body = _FixedUpdate(torch.tensor([[0.1, 0, 0, 0, 0, 0]], device=device))
        cloth = _FixedUpdate(torch.full((model.particle_count, 3), 0.02, device=device))
        solver = SolverNeDO(
            model,
            iterations=2,
            rigid_optimizer=body,
            particle_optimizer=cloth,
            rigid_soft_enable_dat=dat,
            collision_pipeline=newton.CollisionPipeline(model, soft_contact_gap=0.01),
        )
        s0, s1 = model.state(), model.state()
        with patch.object(solver, "_evaluate_forces", wraps=solver._evaluate_forces) as forces:
            test.assertIsNone(solver.step(s0, s1, None, None, 1.0 / 240.0))
            test.assertEqual(forces.call_count, 2)
        for optimizer in (body, cloth):
            test.assertEqual(len(optimizer.starts), 1)
            test.assertTrue(all(view is not None for view in optimizer.starts[0]))
            test.assertEqual([first for first, *_ in optimizer.proposals], [True, False])
            test.assertEqual(len(optimizer.commits), 2)
        for i in range(2):
            _, q, x = body.proposals[i]
            applied, q_new, x_new = body.commits[i]
            torch.testing.assert_close(cloth.proposals[i][1:], (q, x))
            torch.testing.assert_close(cloth.commits[i][1:], (q_new, x_new))
            torch.testing.assert_close(applied[:, :3], q_new[:, :3] - q[:, :3])
            torch.testing.assert_close(cloth.commits[i][0], x_new - x)
            if i == 0:
                test.assertGreater(float(applied[0, 0]), 0.0)
                test.assertEqual(float(applied[0, 0]) < float(body.update[0, 0]), dat)
                torch.testing.assert_close(body.proposals[1][1:], (q_new, x_new))
        torch.testing.assert_close(wp.to_torch(s1.body_q), q_new)
        torch.testing.assert_close(wp.to_torch(s1.particle_q), x_new)


def test_update_shapes(test: TestSolverNeDO, device: torch.device) -> None:
    """Reject malformed updates before a kernel reads beyond the optimizer buffer."""
    model = _box_model(device, cloth=True)
    for role, width in (("rigid_optimizer", 5), ("particle_optimizer", 3)):
        optimizer = _FixedUpdate(torch.zeros((1, width), device=device))
        solver = SolverNeDO(model, iterations=1, compile=False, **{role: optimizer})
        with test.assertRaisesRegex(ValueError, role):
            solver.step(model.state(), model.state(), None, None, 1.0 / 240.0)


def test_scene_options(test: TestSolverNeDO, device: torch.device) -> None:
    """Omitted values use the registered VBD scene options. Explicit options take precedence."""
    builder = newton.ModelBuilder()
    SolverNeDO.register_custom_attributes(builder)
    builder.add_shape_box(builder.add_body(), hx=0.1, hy=0.1, hz=0.1)
    builder.color()
    model = builder.finalize(device=str(device))
    model.vbd.max_solver_iterations.fill_(7)
    fields = ("rigid_joint_linear_ke", "rigid_joint_angular_ke", "rigid_joint_linear_kd", "rigid_joint_angular_kd")
    for i, name in enumerate(fields):
        getattr(model.vbd, name).fill_(1000.0 + i)
    for options in ({}, {"iterations": None}, {"iterations": 3, **dict.fromkeys(fields, 300.0)}):
        solver = SolverNeDO(model, **options)
        test.assertEqual(solver.iterations, options.get("iterations") or 7)
        for i, name in enumerate(fields):
            test.assertEqual(getattr(solver, name), options.get(name, 1000.0 + i))
    model.vbd.max_solver_iterations.fill_(-1)
    test.assertEqual(SolverNeDO(model).iterations, 10)
    model.vbd.max_solver_iterations.fill_(0)
    with test.assertRaises(ValueError):
        SolverNeDO(model)


def test_zero_iterations(test: TestSolverNeDO, device: torch.device) -> None:
    """An explicit zero skips the optimizer lifecycle and leaves the output positions alone."""
    model = _box_model(device, cloth=True)
    body = _FixedUpdate(torch.zeros((1, 6), device=device))
    cloth = _FixedUpdate(torch.zeros((model.particle_count, 3), device=device))
    solver = SolverNeDO(model, iterations=0, rigid_optimizer=body, particle_optimizer=cloth)
    out = model.state()
    out.particle_q.fill_(wp.vec3(5.0))
    solver.step(model.state(), out, None, None, 1.0 / 240.0)
    for optimizer in (body, cloth):
        test.assertFalse(optimizer.starts or optimizer.proposals or optimizer.commits)
    np.testing.assert_array_equal(out.particle_q.numpy(), 5.0)


def test_attachment_penalties(test: TestSolverNeDO, device: torch.device) -> None:
    """A displaced anchor loads both sides every round without accumulating a multiplier."""
    dt = 1.0 / 240.0
    for stiffness in (100.0, math.inf):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        particle = builder.add_particle(wp.vec3(0.1, 0.02, 0.0), wp.vec3(0.0, 0.24, 0.0), 0.1)
        builder.add_attachment_particle_body(
            particle, body, body_point=wp.vec3(0.1, 0.0, 0.0), stiffness=stiffness, damping=2.0
        )
        builder.color()
        model = builder.finalize(device=str(device))
        model.gravity.zero_()
        with test.assertRaisesRegex(ValueError, "attachments"):
            SolverNeDO(model, integrate_with_external_rigid_solver=True)
        rigid = _FixedUpdate(torch.zeros((1, 6), device=device))
        soft = _FixedUpdate(torch.zeros((1, 3), device=device))
        solver = SolverNeDO(model, iterations=3, rigid_optimizer=rigid, particle_optimizer=soft)
        with patch.object(
            solver, "_initialize_particle_body_attachments", wraps=solver._initialize_particle_body_attachments
        ) as initialize:
            solver.step(model.state(), model.state(), None, None, dt)
            initialize.assert_called_once()
        rho = float(solver._attachment_particle_body_rho.numpy()[0])
        test.assertGreater(rho, 0.0)
        load = rho * 0.021 if math.isinf(stiffness) else stiffness * 0.021 + 2.0 * 0.24
        np.testing.assert_allclose(solver.particle_forces.numpy()[0], [0, -load, 0], rtol=1e-5)
        np.testing.assert_allclose(solver.body_forces.numpy()[0], [0, load, 0], rtol=1e-5)
        np.testing.assert_allclose(solver.body_torques.numpy()[0], [0, 0, 0.1 * load], rtol=1e-5)
        np.testing.assert_array_equal(solver._attachment_particle_body_lambda.numpy(), 0.0)
        test.assertEqual(len(rigid.commits), 3)
        test.assertEqual(len(soft.commits), 3)


def test_step_contacts(test: TestSolverNeDO, device: torch.device) -> None:
    """The schedule controls detection only. The solver validates contacts before changing the iterate."""
    model = _cloth_on_box(device)
    slot, frequency = SolverNeDO.CollisionSlot, SolverNeDO.CollisionFrequencyType
    options = {"collision_frequency": {slot.RIGID: 2}, "collision_frequency_type": {slot.RIGID: frequency.ITERATIONS}}
    with test.assertRaisesRegex(ValueError, "contact matching"):
        SolverNeDO(model, collision_pipeline=newton.CollisionPipeline(model), **options)
    pipeline = newton.CollisionPipeline(model, contact_matching="latest", soft_contact_gap=0.01)
    solver = SolverNeDO(model, iterations=4, collision_pipeline=pipeline, compile=False, **options)
    other = SolverNeDO(model, iterations=1, compile=False)
    contacts = pipeline.contacts()
    s0, s1 = model.state(), model.state()
    dt = 1.0 / 240.0
    with test.assertRaisesRegex(ValueError, "must be None"):
        solver.step(s0, s1, None, contacts, dt)
    obs = solver.observables([SolverNeDO.ObservableKind.CONTACT_F])
    with test.assertRaisesRegex(ValueError, "solver instance"):
        other.step(s0, s1, None, contacts, dt, observables=obs)
    # A model with no rigid pairs produces unstamped buffers even with reduction configured.
    rigid = _box_model(device)
    reduced = newton.CollisionPipeline(
        rigid, body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig()
    ).contacts()
    test.assertTrue(reduced.rigid_contact_body_pair_reduced)
    with test.assertRaisesRegex(ValueError, "body_pair_reduction"):
        SolverNeDO(rigid).step(rigid.state(), rigid.state(), None, reduced, dt)
    pipeline.collide(s0, contacts)
    external = other.observables([SolverNeDO.ObservableKind.CONTACT_F], contacts=contacts)
    other.step(s0, s1, None, contacts, dt, observables=external)
    test.assertGreater(float(np.linalg.norm(external.contact_f.numpy()[contacts.rigid_contact_max :])), 0.0)
    with (
        patch.object(solver, "_run_rigid_collision", wraps=solver._run_rigid_collision) as detection,
        patch.object(solver, "_evaluate_forces", wraps=solver._evaluate_forces) as forces,
    ):
        solver.step(s1, s0, None, None, dt, observables=obs)
        test.assertEqual(detection.call_count, 3)
        test.assertEqual(forces.call_count, 4)
    with test.assertRaisesRegex(ValueError, "external rigid solver"):
        SolverNeDO(
            model, collision_pipeline=pipeline, rigid_soft_enable_dat=True, integrate_with_external_rigid_solver=True
        )
    with test.assertRaisesRegex(ValueError, "equivalent"):
        inconsistent = SolverNeDO(
            model,
            collision_pipeline=newton.CollisionPipeline(model),
            rigid_soft_enable_dat=True,
            particle_enable_self_contact=True,
            particle_self_contact_margin=0.004,
            collision_frequency_type={slot.RIGID: frequency.PRE_INIT},
        )
        inconsistent.step(s0, s1, None, None, dt)


def test_world_and_solver_isolation(test: TestSolverNeDO, device: torch.device) -> None:
    """Reset only the selected world and keep other solvers' views and histories independent."""
    builder = newton.ModelBuilder()
    builder.add_shape_box(builder.add_body(), hx=0.1, hy=0.1, hz=0.1)
    _add_cloth(builder, 2, fix_left=True)
    scene = newton.ModelBuilder()
    scene.replicate(builder, copy_count=2)
    scene.color()
    model = scene.finalize(device=str(device))
    solver, other = (SolverNeDO(model, iterations=2, compile=False, precision="fp32") for _ in range(2))
    state, out = model.state(), model.state()
    solver.step(state, out, None, None, 1.0 / 240.0)
    other_state = _run(other, model, 2, 1.0 / 240.0)
    solver.step(out, state, None, None, 1.0 / 240.0)
    for field in ("body_q", "particle_q"):
        torch.testing.assert_close(wp.to_torch(getattr(state, field)), wp.to_torch(getattr(other_state, field)))
    for optimizer in (solver.rigid_optimizer, solver.particle_optimizer):
        optimizer.last_update.fill_(1.0)
        optimizer.log_scale.fill_(2.0)
    solver._particle_adaptive_scale.fill_(0.25)
    solver._body_adaptive_scale.fill_(0.25)
    mask = wp.array([True, False, False], dtype=wp.bool, device=model.device)
    solver.reset(state, world_mask=mask, flags=0)
    for optimizer in (solver.rigid_optimizer, solver.particle_optimizer):
        selected = optimizer.node_world == 0
        test.assertTrue(bool((optimizer.last_update[selected] == 0).all()))
        test.assertTrue(bool((optimizer.last_update[~selected] == 1).all()))
        groups = optimizer.graph.group
        test.assertTrue(
            torch.equal(optimizer.log_scale[groups[selected]], optimizer.initial_log_scale[groups[selected]])
        )
        test.assertTrue(bool((optimizer.log_scale[groups[~selected]] == 2).all()))
    np.testing.assert_array_equal(solver._body_adaptive_scale.numpy(), [1.0, 0.25])
    np.testing.assert_array_equal(
        solver._particle_adaptive_scale.numpy(), np.where(model.particle_world.numpy() == 0, 0.0, 0.25)
    )
    for field in ("body_q", "particle_q"):
        torch.testing.assert_close(wp.to_torch(getattr(state, field)), wp.to_torch(getattr(other_state, field)))


def test_default_solver_steps(test: TestSolverNeDO, device: torch.device) -> None:
    """``SolverNeDO(model)`` steps a model with bodies only, with particles only and with both; a side that the
    model does not have gets no optimizer."""
    for bodies, particles in ((True, False), (False, True), (True, True)):
        if bodies:
            model = _box_model(device, height=0.3, cloth=particles)
        else:
            model = _cloth_model(device)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the construction warns of nothing
            solver = SolverNeDO(model)
        test.assertEqual(solver.rigid_optimizer is not None, bodies)
        test.assertEqual(solver.particle_optimizer is not None, particles)
        test.assertEqual(
            (solver.iterations, solver.initialization, solver.contact_penalty), (10, "inertia-adaptive", "cubic")
        )
        cuda_with_triton = device.type == "cuda" and importlib.util.find_spec("triton") is not None
        rigid_precision = Precision.TF32 if cuda_with_triton else Precision.FP32
        particle_precision = Precision.FP16 if cuda_with_triton else Precision.FP32
        test.assertEqual(solver.precision, particle_precision if particles else rigid_precision)
        if particles:
            test.assertEqual(solver.particle_optimizer.precision, particle_precision)
        if bodies:
            test.assertEqual(solver.rigid_optimizer.precision, rigid_precision)
            test.assertEqual(solver.rigid_precision, rigid_precision)
        if particles and bodies:
            for precision in (Precision.FP16, Precision.FP32):
                explicit = SolverNeDO(model, precision=precision, compile=False)
                test.assertEqual(explicit.particle_optimizer.precision, precision)
                test.assertEqual(explicit.rigid_optimizer.precision, precision)
        test.assertEqual(solver.compiled, cuda_with_triton)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        s0, s1, control = model.state(), model.state(), model.control()
        for _ in range(5):
            pipeline.collide(s0, contacts)
            solver.step(s0, s1, control, contacts, 1.0 / 60.0)
            s0, s1 = s1, s0
        if bodies:
            test.assertTrue(np.isfinite(s0.body_q.numpy()).all())
            test.assertLess(float(s0.body_q.numpy()[0, 2]), 0.3)  # it fell
        if particles:
            test.assertTrue(np.isfinite(s0.particle_q.numpy()).all())
            test.assertLess(float(s0.particle_q.numpy()[:, 2].max()), model.particle_q.numpy()[:, 2].max())


def test_independent_precisions(test: TestSolverNeDO, device: torch.device) -> None:
    """A network override takes precedence over the shared setting and leaves the other side alone."""
    model = _box_model(device, height=0.3, cloth=True)
    default = SolverNeDO(model, compile=False)
    for options, particle, rigid in (
        ({"rigid_precision": "fp32"}, default.particle_precision, Precision.FP32),
        ({"particle_precision": "fp32"}, Precision.FP32, default.rigid_precision),
        ({"precision": "fp16", "rigid_precision": Precision.FP32}, Precision.FP16, Precision.FP32),
        ({"precision": "fp32", "particle_precision": "fp16"}, Precision.FP16, Precision.FP32),
        ({"rigid_precision": "fp16", "particle_precision": "fp32"}, Precision.FP32, Precision.FP16),
    ):
        with test.subTest(options=options):
            solver = SolverNeDO(model, compile=False, **options)
            test.assertEqual(solver.precision, particle)
            test.assertEqual(solver.particle_precision, particle)
            test.assertEqual(solver.particle_optimizer.precision, particle)
            test.assertEqual(solver.rigid_precision, rigid)
            test.assertEqual(solver.rigid_optimizer.precision, rigid)
            if particle is Precision.FP32:
                test.assertEqual(solver.particle_inference_backend, "torch")
            else:
                test.assertEqual(solver.particle_inference_backend, default.particle_inference_backend)

    tf32 = Precision.TF32 if device.type == "cuda" else Precision.FP32
    rigid_only = SolverNeDO(_box_model(device), rigid_precision="tf32", particle_precision="fp16")
    test.assertEqual(rigid_only.precision, tf32)
    test.assertEqual(rigid_only.rigid_optimizer.precision, tf32)
    for key in ("particle_precision", "rigid_precision"):
        with test.assertRaisesRegex(ValueError, "precision|Precision"):
            SolverNeDO(model, **{key: "fp8"})


def test_eager_without_triton(test: TestSolverNeDO, device: torch.device) -> None:
    """The default CUDA solver can step without Inductor's Triton backend."""
    model = _cloth_model(device, 3)
    with patch.dict(sys.modules, {"triton": None}):
        solver = SolverNeDO(model, iterations=1)
        test.assertFalse(solver.compiled)
        test.assertEqual(solver.precision, Precision.FP32)
        test.assertEqual(SolverNeDO(model, precision="tf32").precision, Precision.TF32)
        out = model.state()
        solver.step(model.state(), out, None, None, 1.0 / 300.0)
        test.assertTrue(np.isfinite(out.particle_q.numpy()).all())


def test_constructor_checks(test: TestSolverNeDO, device: torch.device) -> None:
    """Wrong option values, a wrong optimizer type and a model with tendons raise."""
    model = _chain_model(device, 2)
    with test.assertRaisesRegex(ValueError, "initialization"):
        SolverNeDO(model, initialization="somewhere")
    with test.assertRaisesRegex(ValueError, "contact_penalty"):
        SolverNeDO(model, contact_penalty="linear")
    for invalid in ("newton", "nedo"):
        with test.assertRaisesRegex(ValueError, "particle_self_contact_detector.*bvh.*hash_grid"):
            SolverNeDO(model, particle_self_contact_detector=invalid)
    if device.type == "cpu":
        with test.assertRaisesRegex(ValueError, "requires CUDA"):
            SolverNeDO(
                layered_cloth_model(device, 0.003),
                particle_enable_self_contact=True,
                particle_self_contact_detector="hash_grid",
            )
    else:
        builder = newton.ModelBuilder()
        builder.add_particle(wp.vec3(0.0), wp.vec3(0.0), 1.0)
        with test.assertRaisesRegex(ValueError, "particle triangle mesh"):
            SolverNeDO(
                builder.finalize(device=str(device)),
                particle_enable_self_contact=True,
                particle_self_contact_detector="hash_grid",
            )
    with test.assertRaisesRegex(TypeError, "NeuralDynamicsOptimizer"):
        SolverNeDO(model, rigid_optimizer="nedo_rigid")
    with test.assertRaisesRegex(ValueError, "precision|Precision"):
        SolverNeDO(model, precision="fp8")
    with test.assertRaisesRegex(ValueError, "particle_inference_backend"):
        SolverNeDO(model, particle_inference_backend="unknown")
    optimizer = NeDORigidMaximal()
    owner = SolverNeDO(model, rigid_optimizer=optimizer)
    with test.assertRaisesRegex(ValueError, "already bound"):
        SolverNeDO(_chain_model(device, 3), rigid_optimizer=optimizer)
    test.assertIs(optimizer.solver, owner)
    model.tendon_count = 1
    with test.assertRaisesRegex(NotImplementedError, "tendon"):
        SolverNeDO(model)
    model.tendon_count = 0
    solver = SolverNeDO(model, particle_optimizer=NeDODeformable())  # the model has no particle
    test.assertIsNone(solver.particle_optimizer)
    test.assertEqual(solver.particle_self_contact_detector, "bvh")
    with test.assertRaises(AttributeError):
        solver.particle_self_contact_detector = "hash_grid"
    test.assertIn("NeDORigidMaximal(checkpoint='nedo_rigid.pt'", repr(solver))


def test_missing_private_name_names_the_version(test: TestSolverNeDO, device: torch.device) -> None:
    """A member of ``SolverVBD`` that a Newton release dropped raises an error with the Newton version."""
    vbd_access.require_solver_methods()
    with (
        patch.object(newton.solvers.SolverVBD, "_mid_step_detection", None),
        test.assertRaisesRegex(RuntimeError, f"Newton {newton.__version__} has no method _mid_step_detection"),
    ):
        SolverNeDO(_box_model(device))
    with test.assertRaisesRegex(RuntimeError, f"Newton {newton.__version__} has no attribute body_q_prev"):
        vbd_access.require_solver_attributes(object(), ("body_q_prev",))


def test_kinematic_particle_target(test: TestSolverNeDO, device: torch.device) -> None:
    """Newton 1.9 prescribes a target before collision detection and keeps the original position for velocity."""
    model = _cloth_model(device, 3)
    flags = model.particle_flags.numpy().copy()
    flags[0] |= int(newton.ParticleFlags.KINEMATIC)
    model.particle_flags.assign(flags)
    control = model.control()
    wp.to_torch(control.particle_target_q)[0, 0] += 0.01
    for start in ("inertia-adaptive", "inertia-full", "inertia-velocity-only"):
        solver = SolverNeDO(model, initialization=start, iterations=1, precision="fp32", compile=False)
        state, out = model.state(), model.state()
        solver.step(state, out, control, None, 0.01)
        np.testing.assert_array_equal(out.particle_q.numpy()[0], control.particle_target_q.numpy()[0])
        np.testing.assert_allclose(out.particle_qd.numpy()[0], [1.0, 0.0, 0.0], atol=1e-6)


def test_fixed_joint_penalty(test: TestSolverNeDO, device: torch.device) -> None:
    """A slider feels structural damping, a clamped drive and a limit that replaces the drive."""
    builder = newton.ModelBuilder()
    link = builder.add_link()
    builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
    joint = builder.add_joint_prismatic(
        -1,
        link,
        axis=newton.Axis.X,
        target_q=0.3,
        target_qd=0.2,
        target_ke=100.0,
        target_kd=2.0,
        limit_lower=-0.1,
        limit_upper=0.1,
        limit_ke=500.0,
        limit_kd=3.0,
    )
    builder.add_articulation([joint])
    builder.color()
    model = builder.finalize(device=str(device))
    solver = SolverNeDO(model, rigid_joint_linear_ke=200.0, rigid_joint_linear_kd=4.0)
    state, out, control = model.state(), model.state(), model.control()
    dt = 0.01
    control.joint_target_q.fill_(0.3)
    for x, expected in ((0.05, 5.0 - 1.6), (0.12, -10.0 - 3.0), (-0.12, 10.0 - 3.0)):
        state.body_q.fill_(wp.transform(wp.vec3(x, 0.02, 0.0), wp.quat_identity()))
        solver.body_inertia_q.assign(state.body_q)
        solver.body_q_prev.fill_(wp.transform(wp.vec3(x - dt, 0.01, 0.0), wp.quat_identity()))
        solver._evaluate_forces(state, out, control, None, dt)
        np.testing.assert_allclose(solver.body_forces.numpy()[0], [expected, -8.0, 0.0], atol=2e-5)


def test_rigid_chain_follows_the_vbd_reference(test: TestSolverNeDO, device: torch.device) -> None:
    """With more iterations a swinging chain ends closer to the converged VBD reference."""
    dt, steps = 1.0 / 240.0, 120
    model = _chain_model(device, 4)
    reference = _run(_vbd_reference(model, 200), model, steps, dt)
    for initialization in ("inertia-adaptive", "inertia-full"):
        error = {}
        for iterations in (10, 100):
            model = _chain_model(device, 4)
            state = _run(SolverNeDO(model, iterations=iterations, initialization=initialization), model, steps, dt)
            distance = np.linalg.norm(state.body_q.numpy()[:, :3] - reference.body_q.numpy()[:, :3], axis=-1)
            error[iterations] = float(distance.max())
        test.assertLess(error[100], 2.0e-3, initialization)  # loose: metres after half a second of swing
        test.assertLess(error[100], 0.2 * error[10], initialization)


def test_hanging_cloth_follows_the_vbd_reference(test: TestSolverNeDO, device: torch.device) -> None:
    """A hanging cloth follows ``SolverVBD``, and its pinned particles do not move."""
    dt, steps = 1.0 / 300.0, 150
    model = _cloth_model(device, 12, fix_left=True)
    reference = _run(newton.solvers.SolverVBD(model, iterations=100), model, steps, dt)
    model = _cloth_model(device, 12, fix_left=True)
    solver = SolverNeDO(model, iterations=30)
    state = _run(solver, model, steps, dt)
    error = np.linalg.norm(state.particle_q.numpy() - reference.particle_q.numpy(), axis=-1)
    test.assertLess(float(error.mean()), 2.0e-3)
    pinned = solver.particle_optimizer.kinematic.cpu().numpy()
    test.assertTrue(pinned.any())
    np.testing.assert_array_equal(state.particle_q.numpy()[pinned], model.particle_q.numpy()[pinned])


def test_resting_box_stays_at_rest(test: TestSolverNeDO, device: torch.device) -> None:
    """A free box on the ground rests where the quadratic law balances its weight, for 300 steps, with every start
    of the iterate."""
    for initialization in ("inertia-adaptive", "inertia-full", "inertia-velocity-only"):
        model = _box_model(device)
        solver = SolverNeDO(model, initialization=initialization, collision_pipeline=newton.CollisionPipeline(model))
        state = _run(solver, model, 300, 1.0 / 240.0)
        z = float(state.body_q.numpy()[0, 2])
        mass = float(model.body_mass.numpy()[0])
        # four corner contacts: 4 k p = m g; rest height = half height + 2 margins - p
        p = mass * 9.81 / (4 * 3.0e4)
        test.assertAlmostEqual(z, 0.05 + 2 * MARGIN - p, delta=3.0e-4, msg=initialization)


def test_force_pass_is_consistent_at_rest(test: TestSolverNeDO, device: torch.device) -> None:
    """The matrix d(gradient) / d(body step) of a resting box, by finite differences, is positive definite."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=_shape_cfg(mu=0.0))
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0542), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.06, hy=0.06, hz=0.05, cfg=_shape_cfg(mu=0.0))
    builder.color()
    model = builder.finalize(device=str(device))
    solver = SolverNeDO(model, iterations=1, collision_pipeline=newton.CollisionPipeline(model))
    s0, s1, control = model.state(), model.state(), model.control()
    solver.rigid_optimizer.iterate = lambda data, clear: torch.zeros(1, 6, device=device)
    solver.rigid_optimizer.commit = lambda applied: None
    dt = 1.0 / 240.0
    solver.step(s0, s1, control, None, dt)
    contacts = solver.contacts
    q0 = s0.body_q.numpy().copy()

    def gradient(step: list[float]) -> np.ndarray:
        s0.body_q.assign(q0)
        rotation = wp.to_torch(s0.body_q)[:, 3:7]
        u = torch.tensor([step], dtype=torch.float32, device=device)
        world = torch.cat((_quat_rotate(rotation, u[:, :3]), _quat_rotate(rotation, u[:, 3:])), -1).contiguous()
        wp.launch(
            K.apply_body_update,
            dim=1,
            inputs=[wp.from_torch(world), model.body_com],
            outputs=[s0.body_q],
            device=model.device,
        )
        solver._evaluate_forces(s0, s1, control, contacts, dt)
        rotation = wp.to_torch(s0.body_q)[:, 3:7]
        g = -torch.cat(
            (
                _quat_rotate(rotation, wp.to_torch(solver.body_forces), inverse=True),
                _quat_rotate(rotation, wp.to_torch(solver.body_torques), inverse=True),
            ),
            -1,
        )
        return g[0].double().cpu().numpy()

    hessian = np.zeros((6, 6))
    for j in range(6):
        eps = 2.0e-5 if j < 3 else 2.0e-4
        plus, minus = [0.0] * 6, [0.0] * 6
        plus[j], minus[j] = eps, -eps
        hessian[:, j] = (gradient(plus) - gradient(minus)) / (2 * eps)
    mass = float(model.body_mass.numpy()[0])
    # pure inertia along x without friction
    test.assertAlmostEqual(hessian[0, 0], mass / dt**2, delta=0.02 * mass / dt**2)
    test.assertGreater(float(np.linalg.eigvalsh(0.5 * (hessian + hessian.T)).min()), 0.0)


def _cloth_on_box(device: torch.device) -> newton.Model:
    """A free box with a cloth inside its contact band, without gravity and without friction."""
    builder = newton.ModelBuilder()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.07, 0.07, 0.9), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=_shape_cfg(ke=1.0e3, mu=0.0))
    _add_cloth(builder, 7, pos=(0.0, 0.0, 0.952))
    builder.color()
    model = builder.finalize(device=str(device))
    model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = 1.0e3, 0.0, 0.0
    model.gravity.zero_()
    return model


def test_body_particle_contact_is_equal_and_opposite(test: TestSolverNeDO, device: torch.device) -> None:
    """Without gravity, the contact force on the particles and the reaction on the free body cancel, and the
    contact force observable holds the same reaction."""
    model = _cloth_on_box(device)
    solver = SolverNeDO(model, iterations=1, collision_pipeline=newton.CollisionPipeline(model, soft_contact_gap=0.01))
    s0, s1, control = model.state(), model.state(), model.control()
    dt = 1.0 / 300.0
    solver.step(s0, s1, control, None, dt)
    # forces at the step-start positions: zero the iterate's motion by evaluating at the start copies
    wp.copy(s0.particle_q, solver.particle_q_prev)
    s0.body_q.assign(model.body_q.numpy())
    wp.copy(solver.inertia, solver.particle_q_prev)
    wp.copy(solver.body_inertia_q, s0.body_q)
    solver._evaluate_forces(s0, s1, control, solver.contacts, dt)
    particle = wp.to_torch(solver.particle_forces).sum(0)
    body = wp.to_torch(solver.body_forces)[0].clone()
    test.assertGreater(float(body.norm()), 1.0e-4)  # the cloth is inside the band: there is a contact force
    test.assertLess(float((particle + body).norm()), 1.0e-3 * float(body.norm()) + 1.0e-6)
    # Compare moments about the box center of mass. Its local center is the body origin.
    arms = wp.to_torch(s0.particle_q) - wp.to_torch(s0.body_q)[0, :3]
    moment = torch.linalg.cross(arms, wp.to_torch(solver.particle_forces)).sum(0)
    torque = wp.to_torch(solver.body_torques)[0]
    test.assertLess(float((moment + torque).norm()), 1.0e-5 * float(body.norm()) + 1.0e-6)
    observables = solver.observables([SolverNeDO.ObservableKind.CONTACT_F])
    solver._export_contact_forces(s0, s1, solver.contacts, dt, observables.contact_f)
    wrench = wp.to_torch(observables.contact_f)
    test.assertEqual(wrench.shape[0], solver.contacts.rigid_contact_max + solver.contacts.soft_contact_max)
    test.assertLess(float((wrench[:, :3].sum(0) - body).norm()), 1.0e-3 * float(body.norm()) + 1.0e-6)


def test_contact_force_observable_of_a_resting_box(test: TestSolverNeDO, device: torch.device) -> None:
    """With ``CONTACT_F`` a step writes one wrench per contact record; for a box at rest they carry its weight."""
    model = _box_model(device)
    solver = SolverNeDO(model, collision_pipeline=newton.CollisionPipeline(model))
    observables = solver.observables([SolverNeDO.ObservableKind.CONTACT_F])
    s0, s1, control = model.state(), model.state(), model.control()
    for step in range(200):
        if step == 199:
            previous = wp.clone(solver.body_q_prev)
        solver.step(s0, s1, control, None, 1.0 / 240.0, observables=observables)
        s0, s1 = s1, s0
    contacts = solver.contacts
    count = int(contacts.rigid_contact_count.numpy()[0])
    wrench = observables.contact_f.numpy()
    test.assertGreater(count, 0)
    test.assertEqual(float(np.abs(wrench[count:]).max()), 0.0)  # rows without a record are zero
    weight = float(model.body_mass.numpy()[0]) * 9.81
    box_is_first = model.shape_body.numpy()[contacts.rigid_contact_shape0.numpy()[:count]] >= 0
    sign = np.where(box_is_first, 1.0, -1.0)  # a row holds the force on body 0 of its record
    test.assertAlmostEqual(float((sign * wrench[:count, 2]).sum()), weight, delta=0.05 * weight)

    b0, b1, p0, p1, forces, n = solver.collect_rigid_contact_forces(s0.body_q, previous, contacts, 1.0 / 240.0)
    test.assertEqual(n.numpy()[0], count)
    np.testing.assert_array_equal(b0.numpy()[:count] >= 0, box_is_first)
    np.testing.assert_array_equal(b1.numpy()[:count] >= 0, ~box_is_first)
    np.testing.assert_allclose(forces.numpy(), -wrench[:, :3], atol=1e-6)
    for ids, points in ((b0, p0), (b1, p1)):
        np.testing.assert_array_equal(ids.numpy()[count:], -1)
        np.testing.assert_array_equal(points.numpy()[count:], 0)
    *_, empty = solver.collect_rigid_contact_forces(s0.body_q, previous, None, 1.0 / 240.0)
    test.assertEqual(empty.numpy()[0], 0)
    np.testing.assert_array_equal(b0.numpy(), -1)


def test_rigid_surface_velocity(test: TestSolverNeDO, device: torch.device) -> None:
    """Only tangential surface motion contributes to friction, even when both poses are stationary."""
    model = _box_model(device, height=0.049)
    solver = SolverNeDO(model, collision_pipeline=newton.CollisionPipeline(model), iterations=1)
    state = model.state()
    dt = 1.0 / 240.0
    contacts = solver.contacts
    solver.collision_pipeline.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0)
    solver.body_q_prev.assign(state.body_q)
    wrench = solver.observables([SolverNeDO.ObservableKind.CONTACT_F]).contact_f
    contacts.rigid_contact_surface_velocity = wp.zeros(contacts.rigid_contact_max, dtype=wp.vec3, device=model.device)
    for speed in (0.0, 1.0, -1.0):
        contacts.rigid_contact_surface_velocity.fill_(wp.vec3(speed, 0.0, 2.0))
        solver.body_forces.zero_()
        solver.body_torques.zero_()
        solver._evaluate_contact_forces(state, state, contacts, dt)
        solver._export_contact_forces(state, state, contacts, dt, wrench)
        b0, _, _, _, forces, _ = solver.collect_rigid_contact_forces(state.body_q, state.body_q, contacts, dt)
        rows = forces.numpy()[:count]
        np.testing.assert_allclose(rows, -wrench.numpy()[:count, :3], atol=1e-6)
        np.testing.assert_allclose(rows[:, 0], -speed * 0.6 * np.abs(rows[:, 2]), atol=1e-4)
        np.testing.assert_allclose(np.abs(rows[:, 2]), 3.0e4 * (0.001 + 2 * MARGIN), atol=1e-3)
        sign = np.where(b0.numpy()[:count] < 0, 1.0, -1.0)
        np.testing.assert_allclose(solver.body_forces.numpy()[0], (sign[:, None] * rows).sum(0), atol=1e-4)


def test_rigid_groups(test: TestSolverNeDO, device: torch.device) -> None:
    """Bodies share a pair of step scales per world, or per articulation with a free body as a group of its own.
    The gradient RMS is per articulation in both."""
    model = _chain_model(device, 3, free_boxes=2)
    objects = body_objects(model)
    test.assertEqual(len(set(objects[:3].tolist())), 1)  # the three links of the chain
    test.assertEqual(len(set(objects.tolist())), 3)  # one articulation and two free bodies
    solver = SolverNeDO(model, iterations=1, rigid_optimizer=NeDORigidMaximal(scale_by="world"))
    optimizer = solver.rigid_optimizer
    test.assertEqual(optimizer.graph.group_count, 1)
    test.assertEqual(optimizer.log_scale.shape, (1, 2))  # translation [m], rotation [rad]
    test.assertEqual(optimizer.body_object.cpu().tolist(), objects.tolist())
    test.assertEqual(optimizer.object_free_count.cpu().tolist(), [3.0, 1.0, 1.0])
    solver = SolverNeDO(model, iterations=1, rigid_optimizer=NeDORigidMaximal(scale_by="articulation"))
    test.assertEqual(solver.rigid_optimizer.graph.group_count, 3)
    test.assertEqual(solver.rigid_optimizer.graph.group.cpu().tolist(), objects.tolist())


def test_rigid_gradient_rms_is_per_object_and_part(test: TestSolverNeDO, device: torch.device) -> None:
    """The force and the torque of a gradient have one RMS each over the free bodies of an object; a kinematic
    body does not count, and an object with a zero gradient gives no division by zero."""
    gradient = torch.tensor(
        [
            [3.0, 0.0, 4.0, 0.0, 0.0, 0.2],
            [0.0, 12.0, 0.0, 0.1, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # kinematic: zero row
            [1.0e30, 0.0, 0.0, 0.0, 2.0, 0.0],  # its own object; the square of the force is above float32
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # its own object, at rest
        ],
        device=device,
    )
    body_object = torch.tensor([0, 0, 0, 1, 2], device=device)
    kinematic = torch.tensor([False, False, True, False, False], device=device)
    empty = torch.zeros(5, 6, device=device)
    # the first six inputs of a body are its gradient over the RMS, soft-clipped
    inputs = _rigid_features(gradient, empty, empty, torch.zeros(5, 0, device=device), kinematic, body_object)[:, :6]
    force = math.sqrt((9.0 + 16.0 + 144.0) / 6.0)
    torque = math.sqrt((0.04 + 0.01) / 6.0)
    rms = np.array(
        [[force] * 3 + [torque] * 3] * 3 + [[1.0e30 / math.sqrt(3.0)] * 3 + [2.0 / math.sqrt(3.0)] * 3] + [[1.0] * 6]
    )
    expected = SOFT_CLIP * np.tanh(gradient.double().cpu().numpy() / rms / SOFT_CLIP)
    np.testing.assert_allclose(inputs.cpu().numpy(), expected, rtol=2.0e-6, atol=1.0e-12)


def test_particle_scales_are_per_vertex(test: TestSolverNeDO, device: torch.device) -> None:
    """G12 stores a scale per vertex for cloths, tets and loose particles."""
    builder = newton.ModelBuilder()
    _add_cloth(builder, 4, pos=(0.0, 0.0, 1.0))
    _add_cloth(builder, 4, pos=(1.0, 0.0, 1.0))
    # one mesh with two unconnected triangles: one object, two connected pieces
    vertices = [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (1.0, 0.0, 0.0), (1.1, 0.0, 0.0), (1.0, 0.1, 0.0)]
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 2.0, 1.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        vertices=[wp.vec3(*v) for v in vertices],
        indices=[0, 1, 2, 3, 4, 5],
        density=0.2,
        tri_ke=10.0,
        tri_ka=20.0,
        tri_kd=0.0,
        edge_ke=1.0e-3,
        edge_kd=0.0,
    )
    builder.add_soft_grid(
        pos=wp.vec3(0.0, 4.0, 1.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=2,
        dim_y=1,
        dim_z=1,
        cell_x=0.1,
        cell_y=0.1,
        cell_z=0.1,
        density=100.0,
        k_mu=1.0e4,
        k_lambda=1.0e4,
        k_damp=0.0,
    )
    for i in range(3):  # particles that no object holds
        builder.add_particle(pos=wp.vec3(0.1 * i, 6.0, 1.0), vel=wp.vec3(0.0), mass=1.0e-3)
    builder.color()
    model = builder.finalize(device=str(device))
    solver = SolverNeDO(model, iterations=1)
    optimizer = solver.particle_optimizer
    test.assertEqual(optimizer.graph.group_count, model.particle_count)
    test.assertEqual(optimizer.log_scale.shape, (model.particle_count, 1))
    torch.testing.assert_close(optimizer.graph.group, torch.arange(model.particle_count, device=device))


def test_history_option(test: TestSolverNeDO, device: torch.device) -> None:
    """``history_at_step_start`` keeps or clears the stored vectors and the step scale at the start of a step."""
    model = _cloth_model(device, 6, fix_left=True)
    for value, scale_kept, vectors_kept in (
        ("carry", True, True),
        ("clear", False, False),
        ("keep_scale", True, False),
        ("reset_scale", False, True),
    ):
        solver = SolverNeDO(model, iterations=3, particle_optimizer=NeDODeformable(history_at_step_start=value))
        _run(solver, model, 2, 1.0 / 300.0)
        optimizer = solver.particle_optimizer
        before = optimizer.log_scale.clone()
        optimizer._apply_history_option()
        test.assertEqual(bool(torch.equal(optimizer.log_scale, before)), scale_kept, value)
        test.assertEqual(bool(optimizer.last_update.abs().max() > 0), vectors_kept, value)
        if not scale_kept:
            test.assertAlmostEqual(float(optimizer.log_scale[0, 0]), START_LOG_SCALE, places=5)


def test_rigid_history_at_step_start(test: TestSolverNeDO, device: torch.device) -> None:
    """NeDO rigid carries its history into the next step, as its network trained; a carried step scale outside
    the carry ratio moves to the nearer bound; the other three options clear what they name."""
    model = _chain_model(device, 3)
    for value, scale_kept, vectors_kept in (
        (None, True, True),  # the default: "carry"
        ("clear", False, False),
        ("keep_scale", True, False),
        ("reset_scale", False, True),
    ):
        solver = SolverNeDO(model, iterations=3, rigid_optimizer=NeDORigidMaximal(history_at_step_start=value))
        _run(solver, model, 2, 1.0 / 240.0)
        optimizer = solver.rigid_optimizer
        test.assertEqual(optimizer.history_at_step_start, value or "carry")
        before = optimizer.log_scale.clone()
        optimizer._start_step()
        test.assertEqual(bool(torch.equal(optimizer.log_scale, before)), scale_kept, value)
        test.assertEqual(bool(optimizer.last_update.abs().max() > 0), vectors_kept, value)
        test.assertEqual(bool(optimizer.older.abs().max() > 0), vectors_kept, value)
        if not scale_kept:
            test.assertTrue(torch.equal(optimizer.log_scale, optimizer.initial_log_scale))
    # The local checkpoint uses unbounded raw scale feedback across physics steps.
    local = SolverNeDO(model).rigid_optimizer
    local.log_scale.fill_(-32.0)
    local._start_step()
    test.assertTrue(bool((local.log_scale == -32.0).all()))
    # The shared checkpoint still enforces the carry ratio.
    solver = SolverNeDO(model, iterations=3, rigid_optimizer=NeDORigidMaximal(scale_by="world"))
    optimizer = solver.rigid_optimizer
    radius = math.log(optimizer.network.scale_carry_ratio)
    with torch.inference_mode(False):
        optimizer.log_scale.copy_(
            torch.tensor([[START_LOG_SCALE - radius - 3.0, START_LOG_SCALE + radius + 3.0]], device=device)
        )
    optimizer._start_step()
    np.testing.assert_allclose(
        optimizer.log_scale.cpu().numpy(), [[START_LOG_SCALE - radius, START_LOG_SCALE + radius]], rtol=1.0e-6
    )


def test_rigid_history_stores_the_direction(test: TestSolverNeDO, device: torch.device) -> None:
    """The history stores the dimensionless direction before multiplication by the step scales."""
    model = _chain_model(device, 2, free_boxes=1)
    solver = SolverNeDO(model, iterations=4)
    optimizer = solver.rigid_optimizer
    _run(solver, model, 2, 1.0 / 240.0)
    test.assertLess(float(optimizer.log_scale.exp().max()), 1.0e-2)  # the steps are far below 1
    largest = float(optimizer.last_update.abs().max())
    test.assertGreater(largest, 1.0e-3)
    torch.testing.assert_close(optimizer.last_update, wp.to_torch(optimizer._direction))
    test.assertEqual(tuple(optimizer.older.shape), (3, 24))


def test_non_finite_update_is_zeroed_and_its_group_restarts(test: TestSolverNeDO, device: torch.device) -> None:
    """A row of an update that is not finite is not applied, and the history of its group starts again."""
    model = _chain_model(device, 2, free_boxes=1)
    solver = SolverNeDO(model, iterations=2, rigid_optimizer=NeDORigidMaximal(scale_by="articulation"))
    optimizer = solver.rigid_optimizer
    original = optimizer.iterate

    def poisoned(data: NeDOStateData, clear_history: bool) -> torch.Tensor:
        update = original(data, clear_history)
        update[2, 0] = float("nan")  # the free box
        return update

    optimizer.iterate = poisoned
    state = _run(solver, model, 2, 1.0 / 240.0)
    test.assertTrue(np.isfinite(state.body_q.numpy()).all())
    group = int(optimizer.graph.group[2])
    test.assertAlmostEqual(float(optimizer.log_scale[group, 0]), START_LOG_SCALE, places=5)  # start history
    test.assertEqual(float(optimizer.last_update[2].abs().max()), 0.0)
    other = int(optimizer.graph.group[0])
    test.assertNotAlmostEqual(
        float(optimizer.log_scale[other, 0]), START_LOG_SCALE, places=3
    )  # the chain keeps its own


def test_reset_restarts_the_history_and_the_adaptive_scale(test: TestSolverNeDO, device: torch.device) -> None:
    """``reset`` gives the optimizers their start history and the adaptive scale of a body its start value 1."""
    model = _chain_model(device, 3)
    solver = SolverNeDO(model, iterations=5)
    state = _run(solver, model, 3, 1.0 / 240.0)
    test.assertGreater(float(solver.rigid_optimizer.last_update.abs().max()), 0.0)
    solver._body_adaptive_scale.fill_(0.25)
    # a model built without worlds has its bodies in Newton's global world, the last entry of the mask
    mask = wp.array([True, False], dtype=wp.bool, device=model.device)
    solver.reset(state, mask, flags=0)
    np.testing.assert_array_equal(solver._body_adaptive_scale.numpy(), 0.25)  # no body is in the masked world
    test.assertGreater(float(solver.rigid_optimizer.last_update.abs().max()), 0.0)
    mask = wp.array([False, True], dtype=wp.bool, device=model.device)
    solver.reset(state, mask, flags=0)
    np.testing.assert_array_equal(solver._body_adaptive_scale.numpy(), 1.0)
    solver._body_adaptive_scale.fill_(0.25)
    solver.reset(state)
    test.assertEqual(float(solver.rigid_optimizer.last_update.abs().max()), 0.0)
    test.assertTrue(torch.equal(solver.rigid_optimizer.log_scale, solver.rigid_optimizer.initial_log_scale))
    np.testing.assert_array_equal(solver._body_adaptive_scale.numpy(), 1.0)
    # particles keep their start value 0
    model = _cloth_model(device, 4)
    solver = SolverNeDO(model, iterations=2)
    state = _run(solver, model, 3, 1.0 / 300.0)
    test.assertGreater(float(solver._particle_adaptive_scale.numpy().max()), 0.0)
    solver.reset(state)
    test.assertEqual(float(solver._particle_adaptive_scale.numpy().max()), 0.0)


def test_adaptive_scale(test: TestSolverNeDO, device: torch.device) -> None:
    """The adaptive scale is 1 for a node in free fall and 0 for a node at rest on a support, and the next step
    starts at ``x + dt v + dt^2 s g``."""
    dt = 1.0 / 240.0
    # free fall: a box and a cloth with nothing below them
    model = _box_model(device, height=1.0, cloth=True, ground=False)
    solver = SolverNeDO(model, iterations=30)
    s0, s1, control = model.state(), model.state(), model.control()
    for _ in range(3):
        solver.step(s0, s1, control, None, dt)
        s0, s1 = s1, s0
    test.assertGreater(float(solver._body_adaptive_scale.numpy()[0]), 0.95)
    test.assertGreater(float(solver._particle_adaptive_scale.numpy().min()), 0.9)
    # the start of the next step, read back with zero iterations
    solver.iterations = 0
    x, v = s0.particle_q.numpy().copy(), s0.particle_qd.numpy().copy()
    com, body_v = s0.body_q.numpy()[0, :3].copy(), s0.body_qd.numpy()[0, :3].copy()
    scale = solver._particle_adaptive_scale.numpy().copy()
    body_scale = float(solver._body_adaptive_scale.numpy()[0])
    solver.step(s0, s1, control, None, dt)
    gravity = model.gravity.numpy()[0]
    expected = x + dt * v + dt * dt * scale[:, None] * gravity
    test.assertLess(float(np.abs(s0.particle_q.numpy() - expected).max()), 1.0e-6)  # state_in holds the iterate
    expected = com + dt * body_v + dt * dt * body_scale * gravity
    test.assertLess(float(np.abs(s1.body_q.numpy()[0, :3] - expected).max()), 1.0e-6)
    # at rest: the box of the resting test
    model = _box_model(device)
    solver = SolverNeDO(model, collision_pipeline=newton.CollisionPipeline(model))
    _run(solver, model, 300, dt)
    test.assertLess(float(solver._body_adaptive_scale.numpy()[0]), 0.05)
    # a body with no last step has the scale 1, the full gravity, as in the training of NeDO rigid
    test.assertEqual(float(SolverNeDO(model)._body_adaptive_scale.numpy().min()), 1.0)
    # a particle with no last step has the scale 0: it starts at x + dt v
    model = _cloth_model(device, 4)
    test.assertEqual(float(SolverNeDO(model)._particle_adaptive_scale.numpy().max()), 0.0)


def test_adaptive_body_start_parity(test: TestSolverNeDO, device: torch.device) -> None:
    """The start pose of a free body equals the start pose of the training code: the free motion with the
    angular velocity, the gyroscopic torque, an external force and torque, and gravity times the adaptive scale."""
    ref = torch.load(REFERENCE / "nedo_rigid_parity.pt", weights_only=True)["start"]
    count = len(ref["mass"])
    builder = newton.ModelBuilder()
    for b in range(count):
        builder.add_body(
            xform=wp.transform(wp.vec3(*ref["com"][b].tolist()), wp.quat(*ref["q"][b].tolist())),
            mass=float(ref["mass"][b]),
            inertia=wp.mat33(*ref["inertia"][b].flatten().tolist()),
        )
    builder.color()
    model = builder.finalize(device=str(device))
    np.testing.assert_allclose(model.gravity.numpy()[0], ref["gravity"].numpy(), rtol=1.0e-6)
    np.testing.assert_allclose(model.body_inertia.numpy(), ref["inertia"].numpy(), rtol=1.0e-5)
    solver = SolverNeDO(model, iterations=0)
    s0, s1, control = model.state(), model.state(), model.control()
    omega_world = _quat_rotate(ref["q"].float(), ref["omega_body"].float())
    s0.body_qd.assign(torch.cat((ref["velocity"].float(), omega_world), -1).numpy())
    s0.body_f.assign(ref["wrench"].float().numpy())  # force, then torque about the centre of mass; world frame
    solver._body_adaptive_scale.assign(ref["gravity_weight"].float().numpy())
    solver.step(s0, s1, control, None, ref["dt"])
    start = s1.body_q.numpy()
    np.testing.assert_allclose(start[:, :3], ref["start_com"].numpy(), atol=2.0e-6)
    sign = np.sign((start[:, 3:] * ref["start_q"].numpy()).sum(-1, keepdims=True))
    np.testing.assert_allclose(sign * start[:, 3:], ref["start_q"].numpy(), atol=2.0e-6)


def _launch_distance_joint_force(
    ref: dict, device: torch.device, linear_kd: float, limit_upper: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Force and torque [N, N m] of the distance joints of a recorded model on each body, world frame."""
    name = str(device)

    def array(key: str, dtype: Any) -> wp.array:
        kind = np.int32 if dtype is int else np.float32
        return wp.array(ref[key].numpy().astype(kind), dtype=dtype, device=name)

    body_count, joint_count = len(ref["body_q"]), len(ref["joint_type"])
    joints = np.flatnonzero(ref["joint_type"].numpy() == int(newton.JointType.DISTANCE))
    upper = ref["joint_limit_upper"].numpy() if limit_upper is None else limit_upper
    forces = wp.zeros(body_count, dtype=wp.vec3, device=name)
    torques = wp.zeros(body_count, dtype=wp.vec3, device=name)
    wp.launch(
        K.accumulate_distance_joint_force,
        dim=len(joints),
        inputs=[
            ref["dt"],
            array("body_q", wp.transform),
            array("body_q_start", wp.transform),
            array("body_com", wp.vec3),
            wp.array(joints, dtype=wp.int32, device=name),
            wp.ones(joint_count, dtype=bool, device=name),
            array("joint_parent", int),
            array("joint_child", int),
            array("joint_X_p", wp.transform),
            array("joint_X_c", wp.transform),
            array("joint_qd_start", int),
            array("joint_limit_lower", float),
            wp.array(upper.astype(np.float32), dtype=float, device=name),
            ref["linear_ke"],
            linear_kd,
        ],
        outputs=[forces, torques],
        device=name,
    )
    return forces.numpy(), torques.numpy()


def test_distance_joint_force_parity(test: TestSolverNeDO, device: torch.device) -> None:
    """The force of a distance joint equals the gradient of the training objective: joints to the world and
    between bodies, beyond the upper limit, below the lower limit and inside the range, with and without damper."""
    ref = torch.load(REFERENCE / "nedo_distance_joint_parity.pt", weights_only=True)
    test.assertGreater(float(ref["force"][5].norm()), 1.0e3)
    test.assertEqual(float(ref["force"][2].norm()), 0.0)  # the joint of body 2 is inside its range
    for linear_kd, suffix in ((ref["linear_kd"], ""), (0.0, "_undamped")):
        force, torque = _launch_distance_joint_force(ref, device, linear_kd)
        np.testing.assert_allclose(force, ref["force" + suffix].numpy(), atol=2.0e-2)  # of about 7e3 N
        np.testing.assert_allclose(torque, ref["torque" + suffix].numpy(), atol=5.0e-3)  # of about 1.4e3 N m
    # A negative upper limit is no upper limit, as Newton defines it: the joint of body 5 (beyond its upper
    # limit, above its lower limit) then gives no force. The training code has no joint with such a limit.
    upper = ref["joint_limit_upper"].numpy().copy()
    upper[int(ref["joint_qd_start"][5])] = -1.0
    force, torque = _launch_distance_joint_force(ref, device, 0.0, limit_upper=upper)
    np.testing.assert_array_equal(force[5], 0.0)
    np.testing.assert_array_equal(torque[5], 0.0)
    np.testing.assert_allclose(force[4], ref["force_undamped"][4].numpy(), atol=2.0e-2)


def test_distance_joint_holds_a_body(test: TestSolverNeDO, device: torch.device) -> None:
    """A model with distance joints builds, the joints are edges of the body graph, and they hold the bodies.
    ``SolverVBD`` has no distance joint; NeDO evaluates it with the term of its training objective."""
    builder = newton.ModelBuilder()
    length, top = 0.3, 1.5
    upper = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, top - length), wp.quat_identity()))
    lower = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, top - 2.0 * length), wp.quat_identity()))
    free = builder.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, top - length), wp.quat_identity()))
    for body in (upper, lower, free):
        builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=_shape_cfg())
    joints = [
        builder.add_joint_distance(
            -1, upper, parent_xform=wp.transform(wp.vec3(0.0, 0.0, top), wp.quat_identity()), max_distance=length
        ),
        builder.add_joint_distance(upper, lower, min_distance=0.5 * length, max_distance=length),
    ]
    builder.add_articulation(joints)
    builder.color()
    model = builder.finalize(device=str(device))
    solver = SolverNeDO(model)
    test.assertEqual(solver._distance_joints.numpy().tolist(), joints)
    graph = solver.rigid_optimizer.graph
    test.assertEqual(int(graph.source.shape[0]), model.body_count + 2)  # one body pair in both directions
    test.assertEqual(len(set(body_objects(model)[:2].tolist())), 1)  # the two joined bodies are one object
    # The two boxes hang at rest at the upper limit of their joints. No forward kinematics: the default joint
    # coordinates would put both boxes on their anchors.
    state, other, control = model.state(), model.state(), model.control()
    anchor = np.array([0.0, 0.0, top])
    for _ in range(60):
        state.clear_forces()
        solver.step(state, other, control, None, 1.0 / 240.0)
        state, other = other, state
        position = state.body_q.numpy()[:, :3]
        test.assertTrue(np.isfinite(position).all())
        # the weight stretches the joints by 0.2 mm and 0.1 mm
        test.assertLess(abs(np.linalg.norm(position[upper] - anchor) - length), 1.0e-3)
        test.assertLess(abs(np.linalg.norm(position[lower] - position[upper]) - length), 1.0e-3)
    test.assertGreater(top - length - position[free, 2], 0.25)  # the free body falls 0.31 m in this time


def test_attachment_holds_a_particle(test: TestSolverNeDO, device: torch.device) -> None:
    """A particle attached to a fixed body hangs where the spring carries its weight; a hard attachment holds it
    at the body point."""
    dt, mass, stiffness = 1.0 / 240.0, 0.01, 50.0
    for hard in (False, True):
        builder = newton.ModelBuilder()
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), is_kinematic=True)
        builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=_shape_cfg())
        _add_cloth(builder, 2, pos=(1.0, 0.0, 1.0))  # a second object, so that the model is a usual one
        particle = builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.8), vel=wp.vec3(0.0), mass=mass)
        builder.add_attachment_particle_body(
            particle, body, body_point=wp.vec3(0.0, 0.0, -0.2), stiffness=math.inf if hard else stiffness, damping=0.2
        )
        builder.color()
        model = builder.finalize(device=str(device))
        solver = SolverNeDO(model, iterations=30)
        state = _run(solver, model, 240, dt)
        z = float(state.particle_q.numpy()[particle, 2])
        if hard:
            test.assertAlmostEqual(z, 0.8, delta=2.0e-3)
        else:
            test.assertAlmostEqual(z, 0.8 - mass * 9.81 / stiffness, delta=2.0e-3)


def test_external_rigid_solver_moves_the_bodies(test: TestSolverNeDO, device: torch.device) -> None:
    """The cloth responds to the external solver's new pose and NeDO preserves that pose."""
    model = _box_model(device, height=0.3, cloth=True, ground=False)
    model.gravity.zero_()
    # Isolate state selection from reduced-precision network evaluation at the contact boundary.
    solver = SolverNeDO(model, integrate_with_external_rigid_solver=True, compile=False, precision="fp32")
    test.assertIsNone(solver.rigid_optimizer)
    s0, s1 = model.state(), model.state()
    # The cloth is at z=0.6. Raise the top face to touch it only in the output state.
    wp.to_torch(s1.body_q)[0, 2] = 0.55
    pose = s1.body_q.numpy().copy()
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=0.01)
    contacts = pipeline.contacts()
    pipeline.collide(s1, contacts)
    solver.step(s0, s1, model.control(), contacts, 1.0 / 240.0)
    np.testing.assert_array_equal(s1.body_q.numpy(), pose)
    center = model.particle_count // 2
    test.assertGreater(s1.particle_q.numpy()[center, 2], model.particle_q.numpy()[center, 2] + 1.0e-3)


def test_cloth_self_contact(test: TestSolverNeDO, device: torch.device, detector: str = "bvh") -> None:
    """Two layers of one cloth that fall onto each other stay apart: self-contact carries the upper layer."""
    model = layered_cloth_model(device, 0.02)
    lower = model.particle_count // 2
    margin = 0.005
    solver = SolverNeDO(
        model,
        iterations=20,
        particle_enable_self_contact=True,
        particle_self_contact_detector=detector,
        particle_self_contact_margin=margin,
        particle_self_contact_gap=0.005,
    )
    state = _run(solver, model, 200, 1.0 / 300.0)
    position = state.particle_q.numpy()
    test.assertTrue(np.isfinite(position).all())
    np.testing.assert_array_equal(position[:lower], model.particle_q.numpy()[:lower])
    gap = position[lower:, 2] - 0.5
    test.assertLess(float(gap.max()), 0.02)  # the upper sheet fell
    test.assertGreater(float(gap.min()), 0.2 * margin)  # and rests on the lower sheet, inside the contact band
    test.assertLess(float(np.abs(state.particle_qd.numpy()[lower:, 2]).max()), 0.05)


def _contact_pairs(buffer: wp.array, counts: wp.array) -> list[tuple[int, int]]:
    """Read the populated slots in the interleaved Newton rows, independent of traversal order."""
    rows = buffer.numpy().reshape(counts.shape[0], -1, 2)
    return sorted((a, b) for row, count in zip(rows, counts.numpy(), strict=True) for a, b in row[:count])


def test_self_contact_detectors(test: TestSolverNeDO, device: torch.device) -> None:
    """Compare contacts and their response through step, with and without a solver-owned pipeline."""
    for owned, copies in ((False, 1), (True, 2)):
        model = layered_cloth_model(device, 0.003, copies)
        results = []
        for detector in ("bvh", "hash_grid"):
            solver = SolverNeDO(
                model,
                iterations=1,
                compile=False,
                precision="fp32",
                particle_enable_self_contact=True,
                particle_self_contact_detector=detector,
                particle_self_contact_margin=0.005,
                particle_self_contact_gap=0.005,
                collision_pipeline=newton.CollisionPipeline(model) if owned else None,
            )
            test.assertEqual(solver.particle_self_contact_detector, detector)
            if detector == "hash_grid":
                query = solver._hash_grid_detector.kernels.query_contacts
                with patch.object(query, "run", wraps=query.run) as launch:
                    state = _run(solver, model, 1, 1.0 / 300.0)
                    test.assertEqual(launch.call_count, 4)  # VT and EE before and after initialization.
            else:
                test.assertIsNone(solver._hash_grid_detector)
                state = _run(solver, model, 1, 1.0 / 300.0)
            info = solver.trimesh_collision_info
            vt = _contact_pairs(info.vertex_colliding_triangles, info.vertex_colliding_triangles_count)
            ee = _contact_pairs(info.edge_colliding_edges, info.edge_colliding_edges_count)
            # Standalone NeDO (7fdfb8c), grid backend, two rings and 10 mm reach on this mesh.
            # Its 839 undirected edge pairs each produce two rows in Newton.
            test.assertEqual((len(vt), len(ee)), (288 * copies, 2 * 839 * copies))
            test.assertEqual(ee, sorted((b, a) for a, b in ee))
            test.assertGreater(solver.particle_forces.numpy()[:, 2].max(), 0.1)
            results.append(
                (vt, ee, solver.particle_forces.numpy(), state.particle_q.numpy(), state.particle_qd.numpy())
            )
        reference, grid = results
        test.assertEqual(reference[:2], grid[:2])
        for expected, actual in zip(reference[2:], grid[2:], strict=True):
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


def test_grid_capture(test: TestSolverNeDO, device: torch.device) -> None:
    """A captured step must find new contacts and clear old rows when the layers separate."""
    model = layered_cloth_model(device, 0.02)
    solver = SolverNeDO(
        model,
        iterations=1,
        compile=False,
        particle_enable_self_contact=True,
        particle_self_contact_detector="hash_grid",
        particle_self_contact_margin=0.005,
        particle_self_contact_gap=0.005,
        collision_pipeline=newton.CollisionPipeline(model),
    )
    s0, s1, control = model.state(), model.state(), model.control()
    solver.step(s0, s1, control, None, 1.0 / 300.0)
    with wp.ScopedCapture(device=model.device) as capture:
        solver.step(s0, s1, control, None, 1.0 / 300.0)
    near = model.particle_q.numpy().copy()
    near[model.particle_count // 2 :, 2] -= 0.017
    info = solver.trimesh_collision_info
    for positions, touching in ((near, True), (model.particle_q, False)):
        s0.particle_q.assign(positions)
        s0.particle_qd.zero_()
        wp.capture_launch(capture.graph)
        test.assertEqual(bool(info.vertex_colliding_triangles_count.numpy().any()), touching)
        test.assertEqual(bool(info.edge_colliding_edges_count.numpy().any()), touching)
        test.assertTrue(np.isfinite(s1.particle_q.numpy()).all())


def test_grid_filters_and_capacity(test: TestSolverNeDO, device: torch.device, filters: bool = True) -> None:
    """Check the raw counts and distances even when the per-primitive rows overflow."""
    model = layered_cloth_model(device, 0.003)
    results = []
    for detector in ("bvh", "hash_grid"):
        solver = SolverNeDO(
            model,
            iterations=1,
            compile=False,
            particle_enable_self_contact=True,
            particle_self_contact_detector=detector,
            particle_self_contact_margin=0.005,
            particle_self_contact_gap=0.005,
            particle_rest_shape_contact_exclusion_radius=0.004,
            particle_vertex_contact_buffer_size=1,
            particle_edge_contact_buffer_size=1,
            particle_topological_contact_filter_threshold=2 if filters else 1,
            particle_external_vertex_contact_filtering_map={0: set(range(model.tri_count))} if filters else None,
            particle_external_edge_contact_filtering_map={0: set(range(model.edge_count))} if filters else None,
        )
        _run(solver, model, 1, 1.0 / 300.0)
        info = solver.trimesh_collision_info
        results.append(
            (
                info.vertex_colliding_triangles_count.numpy(),
                info.edge_colliding_edges_count.numpy(),
                info.vertex_colliding_triangles_min_dist.numpy(),
                info.edge_colliding_edges_min_dist.numpy(),
            )
        )
        for counts, distances in zip(results[-1][:2], results[-1][2:], strict=True):
            if filters:
                test.assertEqual(counts[0], 0)
            test.assertGreater(counts.max(), 1)
            test.assertGreaterEqual(distances.min(), 0.004)
    for expected, actual in zip(*results, strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-7)


def test_frame_equivariance_of_the_deformable_update(test: TestSolverNeDO, device: torch.device) -> None:
    """A rotated state gives the rotated update: the inputs of the network are frame coordinates."""
    model = _cloth_model(device, 8)
    solver = SolverNeDO(model, iterations=1, precision="fp32")
    optimizer = solver.particle_optimizer
    generator = torch.Generator().manual_seed(3)
    rest = wp.to_torch(model.particle_q).clone()
    positions = rest + 0.002 * torch.randn(rest.shape, generator=generator).to(device)
    forces = torch.randn(rest.shape, generator=generator).to(device)
    angle = 0.9
    axis = torch.tensor([0.3, -0.5, 0.8], device=device)
    axis = axis / axis.norm()
    skew = torch.tensor([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], device=device)
    rotation = torch.eye(3, device=device) + math.sin(angle) * skew + (1 - math.cos(angle)) * skew @ skew

    def update(q: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        optimizer.reset(None)
        data = NeDOStateData(dt=1.0 / 300.0, particle_q=q.contiguous(), particle_forces=f.contiguous())
        optimizer.initialize(data)
        with torch.inference_mode():
            return optimizer.iterate(data, False).clone()

    plain = update(positions, forces)
    turned = update(positions @ rotation.T, forces @ rotation.T)
    test.assertLess(float((turned - plain @ rotation.T).abs().max() / plain.abs().max()), 2.0e-3)


def test_contact_laws(test: TestSolverNeDO, device: torch.device) -> None:
    """Body-body contact has Newton's quadratic penalty at the margins of the scene, here margin 0, for both values
    of ``contact_penalty``. That option selects the law of the particle contacts."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()  # margin 0
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)  # margin 0, the bottom face touches the ground
    builder.color()
    model = builder.finalize(device=str(device))
    test.assertEqual(float(model.shape_margin.numpy().max()), 0.0)
    weight = float(model.body_mass.numpy()[0]) * 9.81
    ke = float(model.shape_material_ke.numpy()[1])
    for contact_penalty in ("cubic", "quadratic"):
        solver = SolverNeDO(
            model, iterations=30, collision_pipeline=newton.CollisionPipeline(model), contact_penalty=contact_penalty
        )
        state = _run(solver, model, 120, 1.0 / 240.0)
        sink = 0.05 - float(state.body_q.numpy()[0, 2])
        test.assertLess(abs(sink - weight / (4.0 * ke)), 5.0e-4, contact_penalty)  # four corners: 4 k p = m g

    # particle contact at one state: inside the band, N = k p is larger than N = k p^2 / r
    force = {}
    dt = 1.0 / 300.0
    for contact_penalty in ("cubic", "quadratic"):
        model = _cloth_on_box(device)
        solver = SolverNeDO(
            model,
            iterations=1,
            collision_pipeline=newton.CollisionPipeline(model, soft_contact_gap=0.01),
            contact_penalty=contact_penalty,
        )
        s0, s1, control = model.state(), model.state(), model.control()
        solver.step(s0, s1, control, None, dt)
        wp.copy(s0.particle_q, solver.particle_q_prev)
        s0.body_q.assign(model.body_q.numpy())
        wp.copy(solver.inertia, solver.particle_q_prev)
        wp.copy(solver.body_inertia_q, s0.body_q)
        solver._evaluate_forces(s0, s1, control, solver.contacts, dt)
        force[contact_penalty] = float(wp.to_torch(solver.body_forces)[0].norm())
    test.assertGreater(force["cubic"], 1.0e-4)
    test.assertGreater(force["quadratic"], 1.2 * force["cubic"])


@torch.inference_mode()
def test_g12_parity(test: TestNeDONetwork, device: torch.device) -> None:
    """Compare four G12 iterations to the v2 training network with the same force and history at each call."""
    recorded = torch.load(REFERENCE / "nedo_g12_parity.pt", weights_only=True, map_location=device)
    model = layered_cloth_model(device, 0.02, cells=4)
    solver = SolverNeDO(model, iterations=1, precision="fp32", compile=False)
    optimizer = solver.particle_optimizer
    solver.step(model.state(), model.state(), model.control(), None, 1.0 / 300.0)
    test.assertEqual(optimizer.metadata["source"], "deformable_v2_h3_g12_1m")
    test.assertEqual(optimizer.metadata["training_step"], 1_000_000)
    test.assertEqual(optimizer.log_scale.shape, (model.particle_count, 1))
    with solver._work.scope():
        optimizer.reset(None)
        for sample in recorded:
            solver._data.particle_forces.copy_(sample["forces"])
            proposal = optimizer.iterate(solver._data, False)
            torch.testing.assert_close(proposal, sample["proposal"], rtol=2e-5, atol=3e-8)
            torch.testing.assert_close(optimizer._new_log_scale, sample["logs"], rtol=2e-6, atol=5e-6)
            optimizer.commit(sample["proposal"])


def test_g12_capture(test: TestSolverNeDO, device: torch.device) -> None:
    """Check G12 with local messages, per-vertex scales, three history entries and a masked reset."""
    model = layered_cloth_model(device, 0.006, copies=2)
    solver = SolverNeDO(
        model,
        iterations=3,
        compile=False,
        particle_enable_self_contact=True,
        particle_self_contact_margin=0.005,
        particle_self_contact_gap=0.005,
    )
    if solver.particle_inference_backend != "fused":
        test.skipTest("Fused NeDO needs Triton on CUDA SM80+")
    x, y, control = model.state(), model.state(), model.control()
    solver.step(x, y, control, None, 1.0 / 300.0)
    with wp.ScopedCapture(device=model.device) as capture:
        solver.step(x, y, control, None, 1.0 / 300.0)
    for _ in range(5):
        wp.capture_launch(capture.graph)
        x.assign(y)
    test.assertTrue(np.isfinite(y.particle_q.numpy()).all())
    optimizer = solver.particle_optimizer
    g = optimizer.graph
    test.assertEqual(g.group_count, model.particle_count)
    with solver._work.scope():
        features = optimizer._features.clone()
        # A perturbation to one encoded input may reach only its closed one-ring in one graph block.
        reference = tuple(value.clone() for value in optimizer._fused_network(features))
        vertex = model.particle_count - 1
        features[vertex, :3] += 0.2
        expected = optimizer.network(
            features, g.source, g.target, g.inv_degree, g.group, g.inv_group_size, optimizer.log_scale
        )
        actual = optimizer._fused_network(features)
        distant = torch.ones(model.particle_count, device=device, dtype=torch.bool)
        distant[g.target[g.source == vertex]] = False
        for result, eager, previous in zip(actual, expected, reference, strict=True):
            torch.testing.assert_close(result, eager, rtol=0.02, atol=0.015)
            torch.testing.assert_close(result[distant], previous[distant], rtol=0, atol=0)
            test.assertFalse(torch.equal(result[vertex], previous[vertex]))
        saved = optimizer.log_scale.clone()
        optimizer.reset(wp.array([True, False, False], dtype=wp.bool, device=model.device))
        mask = optimizer.node_world == 0
        test.assertTrue(bool(mask.any() and (~mask).any()))
        torch.testing.assert_close(optimizer.log_scale[mask], optimizer.initial_log_scale[mask])
        torch.testing.assert_close(optimizer.log_scale[~mask], saved[~mask])


def test_ring_gradient_statistics(test: TestSolverNeDO, device: torch.device) -> None:
    """Check pinning and finite local RMS values for forces whose squares overflow FP32."""
    model = _cloth_model(device, 8, fix_left=True)
    solver = SolverNeDO(model, iterations=1, compile=False)
    solver.step(model.state(), model.state(), model.control(), None, 1.0 / 300.0)
    optimizer = solver.particle_optimizer
    graph = optimizer.graph
    with torch.inference_mode(), solver._work.scope():
        forces = solver._data.particle_forces
        with wp.ScopedCapture(device=model.device) as capture:
            optimizer.iterate(solver._data, False)
        for scale in (1.0e20, 1.0e-20, 0.0):
            forces.copy_(torch.linspace(-scale, scale, forces.numel(), device=device).reshape_as(forces))
            forces[~graph.free] = 1.0e25
            wp.capture_launch(capture.graph)
            expected = torch.where(graph.free[:, None], -forces, 0.0)
            torch.testing.assert_close(wp.to_torch(optimizer._gradient), expected, rtol=0, atol=0)
            total = torch.zeros(model.particle_count, dtype=torch.float64, device=device)
            count = torch.zeros_like(total)
            total.index_add_(0, graph.target, expected[graph.source].double().square().sum(1))
            count.index_add_(0, graph.target, graph.free[graph.source].double())
            rms = (total / (3 * count.clamp_min(1)) + 1.0e-6).sqrt()
            clipped = 10 * torch.tanh(rms.log10() / 10)
            torch.testing.assert_close(optimizer._features[:, 21], clipped.float(), rtol=2e-6, atol=1e-7)


def test_g12_torch_precisions(test: TestSolverNeDO, device: torch.device) -> None:
    """Check the non-fused path against the solver's FP32 reference for each reduced precision."""
    model = layered_cloth_model(device, 0.02, copies=2)
    for precision in ("tf32", "fp16", "bf16"):
        solver = SolverNeDO(model, precision=precision, particle_inference_backend="torch", iterations=3, compile=False)
        solver.step(model.state(), model.state(), model.control(), None, 1.0 / 300.0)
        test.assertTrue(solver.particle_optimizer._checked)
        test.assertTrue(bool(solver.particle_optimizer.log_scale.isfinite().all()))


def test_rigid_backend_options(test: TestSolverNeDO, device: torch.device) -> None:
    """Rigid fallback and strict selection are independent of particle inference."""
    model = _box_model(device, cloth=True)
    with test.assertRaisesRegex(ValueError, "rigid_inference_backend"):
        SolverNeDO(model, rigid_inference_backend="unknown")
    with test.assertRaisesRegex(ValueError, "Fused NeDO rigid"):
        SolverNeDO(model, rigid_precision="fp32", rigid_inference_backend="fused")
    for mode in ("fp32", "bf16"):
        solver = SolverNeDO(model, rigid_precision=mode)
        test.assertEqual(solver.rigid_inference_backend, "torch")
    legacy = NeDORigidMaximal(scale_by="world")
    solver = SolverNeDO(model, rigid_optimizer=legacy)
    test.assertEqual(solver.rigid_inference_backend, "torch")
    test.assertEqual(
        solver.particle_inference_backend, SolverNeDO(model, rigid_inference_backend="torch").particle_inference_backend
    )
    solver = SolverNeDO(model, particle_inference_backend="torch")
    test.assertEqual(solver.particle_inference_backend, "torch")
    supported = (
        device.type == "cuda"
        and importlib.util.find_spec("triton")
        and torch.cuda.get_device_capability(device)[0] >= 8
    )
    test.assertEqual(solver.rigid_inference_backend, "fused" if supported else "torch")


def test_rigid_backends(test: TestSolverNeDO, device: torch.device) -> None:
    """Compare local directions, both scales and a captured trajectory on an incomplete tile."""
    if importlib.util.find_spec("triton") is None or torch.cuda.get_device_capability(device)[0] < 8:
        test.skipTest("Fused NeDO needs Triton on CUDA SM80+")
    model = _chain_model(device, 7, free_boxes=2)
    for precision, backend in (("fp32", "torch"), ("tf32", "fused"), ("fp16", "fused")):
        solver = SolverNeDO(
            model, rigid_precision=precision, rigid_inference_backend=backend, iterations=4, compile=False
        )
        test.assertEqual(solver.rigid_inference_backend, backend)
        opt = solver.rigid_optimizer
        src, dst, control = model.state(), model.state(), model.control()
        dt = 1.0 / 300.0
        solver.step(src, dst, control, None, dt)
        test.assertTrue(opt._checked)
        if backend == "fused":
            with solver._work.scope():
                # Exercise a nonzero history and distinct inputs to the two triplets.
                f = torch.linspace(-1.0, 1.0, opt._features.numel(), device=device).view_as(opt._features)
                g = opt.graph
                args = (f, g.source, g.target, g.inv_degree, g.group, g.inv_group_size, opt.log_scale)
                opt._check(args, opt._fused_network(f))
        with wp.ScopedCapture(device=model.device) as capture:
            solver.step(src, dst, control, None, dt)
            src.assign(dst)
        solver.reset(src)
        src.assign(model.state())
        for _ in range(10):
            wp.capture_launch(capture.graph)
        q = dst.body_q.numpy().copy()
        if backend == "torch":
            reference = q
        else:
            np.testing.assert_allclose(q, reference, rtol=0, atol=1e-3)
            test.assertTrue(torch.isfinite(opt.older).all().item())
            test.assertTrue(torch.isfinite(opt.log_scale).all().item())


def test_deformable_backends(test: TestSolverNeDO, device: torch.device) -> None:
    """Compare two worlds and a partial final tile, with changing inputs through the same graph."""
    model = layered_cloth_model(device, 0.02, copies=2)
    test.assertEqual(SolverNeDO(model, precision="fp32").particle_inference_backend, "torch")
    with test.assertRaisesRegex(ValueError, "Fused NeDO"):
        SolverNeDO(model, precision="fp32", particle_inference_backend="fused")
    if importlib.util.find_spec("triton") is None or torch.cuda.get_device_capability(device)[0] < 8:
        test.skipTest("Fused NeDO needs Triton on CUDA SM80+")
    default = SolverNeDO(model)
    test.assertEqual(default.particle_inference_backend, "fused")
    test.assertEqual(default.particle_optimizer.precision, Precision.FP16)
    trajectories = []
    scales = []
    inputs = []
    for backend in ("torch", "fused"):
        solver = SolverNeDO(model, compile=False, iterations=3, particle_inference_backend=backend)
        test.assertEqual(solver.particle_optimizer.precision, Precision.FP16)
        test.assertEqual(solver.particle_inference_backend, backend)
        optimizer = solver.particle_optimizer
        test.assertGreater(optimizer.network.history_window, 1)
        test.assertEqual(optimizer.graph.group_count, model.particle_count)
        s0, s1, control = model.state(), model.state(), model.control()
        solver.step(s0, s1, control, None, 1.0 / 300.0)
        with wp.ScopedCapture(device=model.device) as capture:
            solver.step(s0, s1, control, None, 1.0 / 300.0)
        path = []
        logs = []
        for step in range(5):
            wp.capture_launch(capture.graph)
            s0.assign(s1)
            path.append(s1.particle_q.numpy().copy())
            # Compare the scale heads on identical features. Each replay feeds back
            # its own displacement and history, so later inputs can differ.
            with solver._work.scope():
                if backend == "torch":
                    inputs.append(optimizer._features.clone())
                optimizer._network(inputs[step])
                logs.append(optimizer._new_log_scale.cpu().numpy().copy())
        trajectories.append(path)
        scales.append(logs)
    np.testing.assert_allclose(trajectories[1], trajectories[0], rtol=2e-3, atol=1e-5)
    np.testing.assert_allclose(scales[1], scales[0], rtol=2e-3, atol=1e-5)


def test_precisions(test: TestSolverNeDO, device: torch.device) -> None:
    """Every precision steps the same scene close to IEEE float32, and the first step passes its check."""
    results = {}
    for precision in ("fp32", "tf32", "fp16", "bf16"):
        model = _cloth_model(device, 8, fix_left=True)
        solver = SolverNeDO(model, precision=precision, compile=False)
        test.assertEqual(solver.precision, Precision(precision))
        results[precision] = _run(solver, model, 20, 1.0 / 300.0).particle_q.numpy()
    for precision in ("tf32", "fp16", "bf16"):
        test.assertLess(float(np.abs(results[precision] - results["fp32"]).max()), 2.0e-3, precision)


def test_tf32_is_fp32_on_the_cpu(test: TestSolverNeDO, device: torch.device) -> None:
    """``tf32`` resolves to ``fp32`` on the CPU, and the networks are not compiled there by default."""
    solver = SolverNeDO(_cloth_model(device, 4), precision="tf32")
    test.assertEqual((solver.precision, solver.compiled), (Precision.FP32, False))
    test.assertEqual(solver.particle_optimizer.precision, Precision.FP32)


def test_capture_on_the_cpu_raises(test: TestSolverNeDO, device: torch.device) -> None:
    """A capture on the CPU would record the Warp launches only, so a step inside it raises."""
    model = _cloth_model(device, 4)
    solver = SolverNeDO(model, iterations=1)
    s0, s1, control = model.state(), model.state(), model.control()
    solver.step(s0, s1, control, None, 1.0 / 300.0)
    with (
        test.assertRaisesRegex(RuntimeError, "capture"),
        wp.ScopedCapture(device=model.device, force_module_load=False),
    ):
        solver.step(s0, s1, control, None, 1.0 / 300.0)


def test_local_rigid_graph(test: TestSolverNeDO, device: torch.device) -> None:
    """Replay the same step after reset with two loads and compare the entire per-body history."""
    model = _chain_model(device, 5, free_boxes=1)
    solver = SolverNeDO(model, iterations=4, precision="fp32", compile=False)
    optimizer = solver.rigid_optimizer
    src, dst, control = model.state(), model.state(), model.control()
    dt = 1.0 / 300.0
    solver.step(src, dst, control, None, dt)
    with wp.ScopedCapture(device=model.device) as capture:
        solver.step(src, dst, control, None, dt)
    for load in (0.0, 100.0):
        start = model.state()
        wp.to_torch(start.body_f)[0, 2] = load
        outputs = []
        for replay in (False, True):
            solver.reset(src)
            src.assign(start)
            if replay:
                wp.capture_launch(capture.graph)
            else:
                solver.step(src, dst, control, None, dt)
            values = (
                wp.to_torch(dst.body_q),
                wp.to_torch(dst.body_qd),
                optimizer.log_scale,
                optimizer.last_gradient,
                optimizer.last_update,
                optimizer.older,
            )
            outputs.append([v.clone() for v in values])
        for eager, recorded in zip(*outputs, strict=True):
            torch.testing.assert_close(recorded, eager, rtol=2.0e-4, atol=2.0e-5)


def test_step_is_capturable(test: TestSolverNeDO, device: torch.device, compile: bool) -> None:
    """The caller captures ``step`` with ``wp.ScopedCapture`` after one step outside the capture, and the replay
    follows the eager run (loosely: atomic adds make both runs differ in the last bits)."""
    dt = 1.0 / 300.0

    def make() -> tuple:
        model = _cloth_model(device, 10, fix_left=True)
        solver = SolverNeDO(model, iterations=5, compile=compile)
        return model, solver, model.state(), model.state(), model.control()

    model, solver, s0, s1, control = make()
    with (
        test.assertRaisesRegex(RuntimeError, "Take one step before the capture"),
        wp.ScopedCapture(device=model.device),
    ):
        solver.step(s0, s1, control, None, dt)
    for _ in range(2):
        solver.step(s0, s1, control, None, dt)
        s0, s1 = s1, s0
    torch.cuda.synchronize()
    with wp.ScopedCapture(device=model.device) as capture:
        solver.step(s0, s1, control, None, dt)
        solver.step(s1, s0, control, None, dt)
    for _ in range(9):  # a capture records and does not execute: 2 eager steps + 9 x 2 replayed steps
        wp.capture_launch(capture.graph)
    replayed = s0.particle_q.numpy()

    _model, solver, s0, s1, control = make()
    for _ in range(20):
        solver.step(s0, s1, control, None, dt)
        s0, s1 = s1, s0
    eager = s0.particle_q.numpy()
    test.assertTrue(np.isfinite(replayed).all())
    test.assertLess(float(np.abs(replayed - eager).max()), 2.0e-3)


def test_model_change_binds_the_optimizers_again(test: TestSolverNeDO, device: torch.device) -> None:
    """After ``notify_model_changed`` the optimizers see the new model: a body made kinematic gets no update."""
    model = _chain_model(device, 2, free_boxes=1)
    # IEEE float32: the model change deploys the network again, and with it the first-call check. On this scene
    # the tf32 result of the rigid network is at the tolerance of that check.
    solver = SolverNeDO(model, iterations=2, precision="fp32")
    _run(solver, model, 2, 1.0 / 240.0)
    test.assertFalse(bool(solver.rigid_optimizer.kinematic[2]))
    flags = model.body_flags.numpy()
    flags[2] = int(newton.BodyFlags.KINEMATIC)
    model.body_flags.assign(flags)
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    test.assertTrue(bool(solver.rigid_optimizer.kinematic[2]))
    test.assertEqual(float(solver.body_inv_mass_effective.numpy()[2]), 0.0)
    test.assertEqual(float(solver.rigid_optimizer.last_update.abs().max()), 0.0)  # a fresh history
    state = _run(solver, model, 2, 1.0 / 240.0)
    np.testing.assert_array_equal(state.body_q.numpy()[2], model.body_q.numpy()[2])


for _name, _function in (
    ("test_packaged_checkpoints_load", test_packaged_checkpoints_load),
    ("test_optimizer_options", test_optimizer_options),
    ("test_unsupported_setting_raises", test_unsupported_setting_raises),
):
    add_function_test(TestNeDOCheckpoints, _name, _function, devices=[torch.device("cpu")])

for _name, _function in (
    ("test_rigid_local_parity", test_rigid_local_parity),
    ("test_rigid_network_parity", test_rigid_network_parity),
    ("test_rigid_history_transport_parity", test_rigid_history_transport_parity),
    ("test_g12_parity", test_g12_parity),
    ("test_history_store", test_history_store),
    ("test_applied_direction", test_applied_direction),
    ("test_update_filters", test_update_filters),
    ("test_frame_fit_parity", test_frame_fit_parity),
    ("test_network_with_two_step_scales", test_network_with_two_step_scales),
    ("test_scale_response", test_scale_response),
):
    add_function_test(TestNeDONetwork, _name, _function)

for _name, _function in (
    ("test_rotational_inertia_gradient", test_rotational_inertia_gradient),
    ("test_rotational_inertia_at_target", test_rotational_inertia_at_target),
    ("test_projected_translation", test_projected_translation),
    ("test_mimic_truncation", test_mimic_truncation),
    ("test_mimic_sliders", test_mimic_sliders),
    ("test_nonfinite_deployment", test_nonfinite_deployment),
    ("test_shared_iteration", test_shared_iteration),
    ("test_example_frame", test_example_frame),
    ("test_update_shapes", test_update_shapes),
    ("test_scene_options", test_scene_options),
    ("test_zero_iterations", test_zero_iterations),
    ("test_attachment_penalties", test_attachment_penalties),
    ("test_step_contacts", test_step_contacts),
    ("test_world_and_solver_isolation", test_world_and_solver_isolation),
    ("test_default_solver_steps", test_default_solver_steps),
    ("test_rigid_backend_options", test_rigid_backend_options),
    ("test_independent_precisions", test_independent_precisions),
    ("test_constructor_checks", test_constructor_checks),
    ("test_fixed_joint_penalty", test_fixed_joint_penalty),
    ("test_rigid_chain_follows_the_vbd_reference", test_rigid_chain_follows_the_vbd_reference),
    ("test_hanging_cloth_follows_the_vbd_reference", test_hanging_cloth_follows_the_vbd_reference),
    ("test_resting_box_stays_at_rest", test_resting_box_stays_at_rest),
    ("test_force_pass_is_consistent_at_rest", test_force_pass_is_consistent_at_rest),
    ("test_body_particle_contact_is_equal_and_opposite", test_body_particle_contact_is_equal_and_opposite),
    ("test_rigid_surface_velocity", test_rigid_surface_velocity),
    ("test_contact_force_observable_of_a_resting_box", test_contact_force_observable_of_a_resting_box),
    ("test_local_impact", test_local_impact),
    ("test_rigid_groups", test_rigid_groups),
    ("test_rigid_gradient_rms_is_per_object_and_part", test_rigid_gradient_rms_is_per_object_and_part),
    ("test_particle_scales_are_per_vertex", test_particle_scales_are_per_vertex),
    ("test_history_option", test_history_option),
    ("test_rigid_history_at_step_start", test_rigid_history_at_step_start),
    ("test_rigid_history_stores_the_direction", test_rigid_history_stores_the_direction),
    (
        "test_non_finite_update_is_zeroed_and_its_group_restarts",
        test_non_finite_update_is_zeroed_and_its_group_restarts,
    ),
    (
        "test_reset_restarts_the_history_and_the_adaptive_scale",
        test_reset_restarts_the_history_and_the_adaptive_scale,
    ),
    ("test_adaptive_scale", test_adaptive_scale),
    ("test_adaptive_body_start_parity", test_adaptive_body_start_parity),
    ("test_distance_joint_force_parity", test_distance_joint_force_parity),
    ("test_distance_joint_holds_a_body", test_distance_joint_holds_a_body),
    ("test_attachment_holds_a_particle", test_attachment_holds_a_particle),
    ("test_external_rigid_solver_moves_the_bodies", test_external_rigid_solver_moves_the_bodies),
    ("test_cloth_self_contact", test_cloth_self_contact),
    ("test_frame_equivariance_of_the_deformable_update", test_frame_equivariance_of_the_deformable_update),
    ("test_contact_laws", test_contact_laws),
    ("test_model_change_binds_the_optimizers_again", test_model_change_binds_the_optimizers_again),
):
    add_function_test(TestSolverNeDO, _name, _function)

if hasattr(newton.ParticleFlags, "KINEMATIC"):
    add_function_test(TestSolverNeDO, "test_kinematic_particle_target", test_kinematic_particle_target)

add_function_test(
    TestSolverNeDO,
    "test_missing_private_name_names_the_version",
    test_missing_private_name_names_the_version,
    devices=[torch.device("cpu")],
)
add_function_test(
    TestSolverNeDO, "test_tf32_is_fp32_on_the_cpu", test_tf32_is_fp32_on_the_cpu, devices=[torch.device("cpu")]
)
add_function_test(
    TestSolverNeDO, "test_capture_on_the_cpu_raises", test_capture_on_the_cpu_raises, devices=[torch.device("cpu")]
)
add_function_test(
    TestSolverNeDO, "test_eager_without_triton", test_eager_without_triton, devices=get_cuda_test_devices()
)
add_function_test(
    TestSolverNeDO,
    "test_cloth_self_contact_grid",
    test_cloth_self_contact,
    devices=get_cuda_test_devices(),
    detector="hash_grid",
)
add_function_test(
    TestSolverNeDO, "test_self_contact_detectors", test_self_contact_detectors, devices=get_cuda_test_devices()
)
add_function_test(
    TestSolverNeDO, "test_grid_filters_and_capacity", test_grid_filters_and_capacity, devices=get_cuda_test_devices()
)
add_function_test(
    TestSolverNeDO,
    "test_grid_unfiltered_capacity",
    test_grid_filters_and_capacity,
    devices=get_cuda_test_devices(),
    filters=False,
)
add_function_test(TestSolverNeDO, "test_grid_capture", test_grid_capture, devices=get_cuda_test_devices())
add_function_test(
    TestSolverNeDO, "test_ring_gradient_statistics", test_ring_gradient_statistics, devices=get_cuda_test_devices()
)
add_function_test(
    TestSolverNeDO, "test_g12_torch_precisions", test_g12_torch_precisions, devices=get_cuda_test_devices()
)
add_function_test(TestSolverNeDO, "test_g12_capture", test_g12_capture, devices=get_cuda_test_devices())
add_function_test(TestSolverNeDO, "test_deformable_backends", test_deformable_backends, devices=get_cuda_test_devices())
add_function_test(TestSolverNeDO, "test_rigid_backends", test_rigid_backends, devices=get_cuda_test_devices())
add_function_test(TestSolverNeDO, "test_local_rigid_graph", test_local_rigid_graph, devices=get_cuda_test_devices())
add_function_test(TestSolverNeDO, "test_precisions", test_precisions, devices=get_cuda_test_devices())
add_function_test(
    TestSolverNeDO,
    "test_step_is_capturable_eager",
    test_step_is_capturable,
    devices=get_cuda_test_devices(),
    compile=False,
)
add_function_test(
    TestSolverNeDO,
    "test_step_is_capturable_compiled",
    test_step_is_capturable,
    devices=get_cuda_test_devices(),
    compile=True,
)


if __name__ == "__main__":
    unittest.main()
