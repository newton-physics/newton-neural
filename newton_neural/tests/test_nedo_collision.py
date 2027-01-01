# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check SolverNeDO self-contact rows against exhaustive double-precision geometry through solver steps."""

from __future__ import annotations

import importlib.util
import sys
import unittest
import warnings
from unittest.mock import patch

import newton
import numpy as np
import torch
import warp as wp

from newton_neural._src.nedo import hash_kernels
from newton_neural._src.nedo.vbd_access import TriMeshCollisionInfo
from newton_neural.nedo import SolverNeDO
from newton_neural.tests.fixtures import layered_cloth_model
from newton_neural.tests.unittest_utils import add_function_test, get_cuda_test_devices


class TestNeDOCollision(unittest.TestCase):
    def test_import_without_triton(self):
        """Package discovery also imports the optional grid kernels on hosts without Triton."""
        spec = importlib.util.find_spec("newton_neural._src.nedo.hash_kernels")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"triton": None}):
            spec.loader.exec_module(module)
        self.assertIsNone(module.query_contacts)


def _distance_to_origin(corners: list[np.ndarray]) -> np.ndarray:
    """Find the distance to each triangle or parallelogram, including its boundary."""
    origin = corners[0]
    basis = np.stack((corners[1] - origin, corners[-1] - origin), axis=-1)
    # Project onto the plane. For parallel edges the parallelogram collapses to a segment
    # and its boundary alone already gives the minimum.
    weights = (np.linalg.pinv(basis) @ -origin[..., None])[..., 0]
    inside = ((weights >= 0) & (weights <= 1)).all(axis=-1)
    if len(corners) == 3:
        inside &= weights.sum(axis=-1) <= 1
    projection = origin + (basis @ weights[..., None])[..., 0]
    distance = np.where(inside, np.linalg.norm(projection, axis=-1), np.inf)
    for i, start in enumerate(corners):
        direction = corners[i - 1] - start
        t = -(start * direction).sum(axis=-1) / (direction * direction).sum(axis=-1)
        nearest = start + np.clip(t, 0, 1)[..., None] * direction
        distance = np.minimum(distance, np.linalg.norm(nearest, axis=-1))
    return distance


def _all_pairs(model: newton.Model, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate all nonincident pairs without a spatial index or either detector's distance routines."""
    x = positions.astype(np.float64)
    faces = model.tri_indices.numpy()
    edges = model.edge_indices.numpy()[:, 2:]
    vt = _distance_to_origin([x[vertex] - x[:, None] for vertex in faces.T])
    vt[faces.T, np.arange(len(faces))] = np.inf

    # All differences of two points on the two segments form a parallelogram.
    a, b = x[edges].transpose(1, 0, 2)
    ee = _distance_to_origin([a[:, None] - a, b[:, None] - a, b[:, None] - b, a[:, None] - b])
    for vertex in edges.T:
        ee[(vertex[:, None, None] == edges).any(axis=-1)] = np.inf
    return vt, ee


def _check_rows(
    test: TestNeDOCollision, info: TriMeshCollisionInfo, distances: tuple[np.ndarray, np.ndarray], radius: float
) -> None:
    """Expect every pair exactly once unless the row overflows. Overflow can keep any valid subset."""
    for name, distance in zip(("vertex_colliding_triangles", "edge_colliding_edges"), distances, strict=True):
        counts = getattr(info, name + "_count").numpy()
        nearest = getattr(info, name + "_min_dist").numpy()
        rows = getattr(info, name).numpy().reshape(len(counts), -1, 2)
        hits = distance < radius
        np.testing.assert_array_equal(counts, hits.sum(axis=1), err_msg=name)
        np.testing.assert_allclose(nearest, distance.min(axis=1, initial=radius), atol=2e-7, err_msg=name)
        for source, row in enumerate(rows):
            stored = row[: counts[source]]
            targets = set(stored[:, 1])
            expected = set(np.flatnonzero(hits[source]))
            test.assertTrue(np.all(stored[:, 0] == source), (name, source))
            test.assertEqual(len(targets), len(stored), (name, source))
            if len(expected) <= len(row):
                test.assertSetEqual(targets, expected, (name, source))
            else:
                test.assertFalse(targets - expected, (name, source))


def _solver(model: newton.Model, detector: str, radius: float, *, rings: int = 1, **options) -> SolverNeDO:
    # Query the exact supplied positions, before the solver predicts a new iterate.
    return SolverNeDO(
        model,
        iterations=1,
        precision="fp32",
        compile=False,
        particle_enable_self_contact=True,
        particle_self_contact_detector=detector,
        particle_self_contact_margin=radius / 2,
        particle_self_contact_gap=radius / 2,
        particle_topological_contact_filter_threshold=rings,
        collision_frequency_type={
            SolverNeDO.CollisionSlot.SOFT_SELF_CONTACT: SolverNeDO.CollisionFrequencyType.PRE_INIT
        },
        **options,
    )


def test_all_pairs(test: TestNeDOCollision, device: torch.device, detector: str) -> None:
    """Check all rows across negative cells, tilted edges, dense queries and overflow."""
    model = layered_cloth_model(device, 0.004, cells=5)
    x = model.particle_q.numpy().copy()
    x -= (0.055, 0.045, 0.502)
    x += np.random.default_rng(42).normal(scale=0.0015, size=x.shape)
    distances = _all_pairs(model, x)
    for radius, capacity in ((0.011, 32), (0.066, 256), (0.066, 3)):
        with test.subTest(radius=radius, capacity=capacity):
            if radius == 0.066:
                for distance in distances:
                    test.assertGreater((distance < radius).sum(axis=1).max(), 64)
            solver = _solver(
                model,
                detector,
                radius,
                particle_vertex_contact_buffer_size=capacity,
                particle_edge_contact_buffer_size=capacity,
            )
            state = model.state()
            state.particle_q.assign(x)
            solver.step(state, model.state(), model.control(), None, 1.0 / 300.0)
            _check_rows(test, solver.trimesh_collision_info, distances, radius)


def test_triangle_only(test: TestNeDOCollision, device: torch.device, detector: str) -> None:
    """Probe a face, an edge and a corner of one triangle, with no bending edges in the model."""
    builder = newton.ModelBuilder()
    # Coordinates in mm. The three nearby probes are 3, 5 and 7 mm from the triangle.
    for point in ((0, 0, 0), (40, 0, 0), (0, 40, 0), (10, 10, 3), (10, -4, 3), (-2, -3, 6), (0, 0, 11)):
        builder.add_particle(wp.vec3(*point) * 0.001, wp.vec3(0.0), 1.0)
    builder.add_triangle(0, 1, 2)
    builder.color()
    model = builder.finalize(device=str(device))
    test.assertEqual(model.edge_count, 0)
    solver = _solver(model, detector, 0.01)
    solver.step(model.state(), model.state(), model.control(), None, 1.0 / 300.0)
    info = solver.trimesh_collision_info
    np.testing.assert_array_equal(info.vertex_colliding_triangles_count.numpy(), [0, 0, 0, 1, 1, 1, 0])
    np.testing.assert_allclose(
        info.vertex_colliding_triangles_min_dist.numpy(),
        [0.01, 0.01, 0.01, 0.003, 0.005, 0.007, 0.01],
        atol=1e-8,
    )


def test_contact_band(test: TestNeDOCollision, device: torch.device, detector: str) -> None:
    """Pairs in the gap have no normal force. The outer boundary is excluded."""
    radius = 1.0 / 128.0
    model = layered_cloth_model(device, 0.003, cells=2)
    model.gravity.zero_()
    solver = _solver(model, detector, radius)
    upper = model.particle_count // 2
    x = model.particle_q.numpy().copy()
    x[:upper, 2] = 0
    for height in (radius / 4, radius / 2, radius * 0.75, radius, radius * 1.25, radius / 4):
        with test.subTest(height=height):
            x[upper:, 2] = height
            state = model.state()
            state.particle_q.assign(x)
            solver.step(state, model.state(), model.control(), None, 1.0 / 300.0)
            info = solver.trimesh_collision_info
            for counts in (info.vertex_colliding_triangles_count, info.edge_colliding_edges_count):
                test.assertEqual(bool(counts.numpy().any()), height < radius)
            normal_force = solver.particle_forces.numpy()[upper:, 2]
            if height < radius / 2:
                test.assertGreater(normal_force.sum(), 0.1)
            else:
                np.testing.assert_allclose(normal_force, 0, atol=1e-6)


def test_exclusions(test: TestNeDOCollision, device: torch.device, detector: str) -> None:
    """Combine two-ring topology, rest distance and one-way exclusions on a moved sheet."""
    radius, exclusion = 0.026, 0.006
    model = layered_cloth_model(device, 0.003, cells=3)
    rest = model.particle_q.numpy()
    x = rest.copy()
    x[len(x) // 2 :] += (0.012, -0.005, 0.001)
    vt, ee = _all_pairs(model, x)
    # A two-ring filter also excludes primitives with adjacent vertices.
    edges = model.edge_indices.numpy()[:, 2:]
    adjacent = np.zeros((len(x), len(x)), dtype=bool)
    a, b = edges.T
    adjacent[a, b] = adjacent[b, a] = True
    vt[adjacent[:, model.tri_indices.numpy()].any(axis=2)] = np.inf
    ee[(adjacent[a] | adjacent[b])[:, edges].any(axis=2)] = np.inf

    filters = []
    for current, original in zip((vt, ee), _all_pairs(model, rest), strict=True):
        test.assertTrue(((original < exclusion) & (current < radius)).any())
        current[original < exclusion] = np.inf
        # Remove one hit from a populated row. In the edge case the reverse must survive.
        source = int((current < radius).sum(axis=1).argmax())
        target = int(current[source].argmin())
        test.assertGreater((current[source] < radius).sum(), 1)
        filters.append({source: {target}})
        current[source, target] = np.inf

    solver = _solver(
        model,
        detector,
        radius,
        rings=2,
        particle_rest_shape_contact_exclusion_radius=exclusion,
        particle_external_vertex_contact_filtering_map=filters[0],
        particle_external_edge_contact_filtering_map=filters[1],
        collision_pipeline=newton.CollisionPipeline(model),
    )
    state = model.state()
    state.particle_q.assign(x)
    solver.step(state, model.state(), model.control(), None, 1.0 / 300.0)
    _check_rows(test, solver.trimesh_collision_info, (vt, ee), radius)


def test_self_contact_defaults(test: TestNeDOCollision, device: torch.device) -> None:
    """Check the default force and detection ranges, including the solver-owned pipeline."""
    model = layered_cloth_model(device, 0.003, cells=2)
    model.gravity.zero_()
    upper = model.particle_count // 2
    for pipeline in (None, newton.CollisionPipeline(model)):
        solver = SolverNeDO(model, iterations=1, particle_enable_self_contact=True, collision_pipeline=pipeline)
        test.assertEqual(solver.particle_self_contact_margin, 0.002)
        test.assertEqual(solver.particle_self_contact_gap, 0.003)
        test.assertEqual(solver._self_contact_query_radius, 0.005)
        if pipeline is not None:
            test.assertEqual(pipeline.soft_self_contact_margin, 0.002)
            test.assertEqual(pipeline.soft_self_contact_gap, 0.003)
        positions = model.particle_q.numpy().copy()
        for height in (0.001, 0.003, 0.006):
            with test.subTest(height=height, pipeline=pipeline is not None):
                positions[upper:, 2] = 0.5 + height
                state = model.state()
                state.particle_q.assign(positions)
                solver.step(state, model.state(), model.control(), None, 1.0 / 300.0)
                info = solver.trimesh_collision_info
                for counts in (info.vertex_colliding_triangles_count, info.edge_colliding_edges_count):
                    test.assertEqual(bool(counts.numpy().any()), height < 0.005)
                normal = solver.particle_forces.numpy()[upper:, 2]
                if height < 0.002:
                    test.assertGreater(normal.sum(), 0.1)
                else:
                    np.testing.assert_allclose(normal, 0.0, atol=1e-6)

    for options, margin, gap in (
        ({"particle_self_contact_margin": 0.004}, 0.004, 0.003),
        ({"particle_self_contact_gap": 0.0}, 0.002, 0.0),
        ({"particle_self_contact_margin": None, "particle_self_contact_gap": None}, 0.002, 0.003),
    ):
        solver = SolverNeDO(model, particle_enable_self_contact=True, **options)
        test.assertEqual(solver.particle_self_contact_margin, margin)
        test.assertEqual(solver.particle_self_contact_gap, gap)
        test.assertEqual(solver._self_contact_query_radius, margin + gap)


def test_detector_selection(test: TestNeDOCollision, device: torch.device) -> None:
    """Default CUDA queries use the grid. A missing Triton warns at construction and still steps."""
    model = layered_cloth_model(device, 0.003)
    options = {
        "particle_enable_self_contact": True,
        "particle_self_contact_margin": 0.005,
        "particle_self_contact_gap": 0.005,
        "iterations": 1,
    }
    if device.type == "cuda" and hash_kernels.triton is not None:
        solver = SolverNeDO(model, **options)
        test.assertEqual(solver.particle_self_contact_detector, "hash_grid")
        test.assertIsNotNone(solver._hash_grid_detector)
    with patch.object(hash_kernels, "triton", None), patch.dict(sys.modules, {"triton": None}):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            reference = SolverNeDO(model, particle_self_contact_detector="bvh", **options)
            if device.type == "cpu":
                test.assertEqual(SolverNeDO(model, **options).particle_self_contact_detector, "bvh")
                return
        expected = model.state()
        reference.step(model.state(), expected, None, None, 1.0 / 300.0)
        for requested in ("auto", "hash_grid"):
            with test.assertWarnsRegex(RuntimeWarning, "Triton.*BVH") as caught:
                solver = SolverNeDO(model, particle_self_contact_detector=requested, **options)
                actual = model.state()
                solver.step(model.state(), actual, None, None, 1.0 / 300.0)
            test.assertEqual(sum("Triton" in str(w.message) for w in caught.warnings), 1)
            test.assertEqual(solver.particle_self_contact_detector, "bvh")
            test.assertIsNone(solver._hash_grid_detector)
            test.assertFalse(solver.compiled)
            test.assertEqual(solver.precision.value, "fp32")
            np.testing.assert_allclose(actual.particle_q.numpy(), expected.particle_q.numpy(), atol=1e-6)


def test_grid_worlds(test: TestNeDOCollision, device: torch.device) -> None:
    """Two overlapping worlds cannot see each other, but both see the global sheet and vice versa."""
    radius = 0.01
    model = layered_cloth_model(device, 0.003, copies=2, cells=2)
    solver = _solver(model, "hash_grid", radius)
    worlds = model.particle_world.numpy().copy()
    worlds[: model.particle_count // 4] = -1
    model.particle_world.assign(worlds)
    vt, ee = _all_pairs(model, model.particle_q.numpy())
    triangles = worlds[model.tri_indices.numpy()[:, 0]]
    edges = worlds[model.edge_indices.numpy()[:, 2]]
    for distances, source, target in ((vt, worlds, triangles), (ee, edges, edges)):
        different = source[:, None] != target
        distances[different & (source[:, None] >= 0) & (target >= 0)] = np.inf
    solver.step(model.state(), model.state(), model.control(), None, 1.0 / 300.0)
    _check_rows(test, solver.trimesh_collision_info, (vt, ee), radius)


def test_grid_replay_rows(test: TestNeDOCollision, device: torch.device) -> None:
    """Replay one graph across contact, distant hash collisions, stretching and contact again."""
    radius = 0.01
    model = layered_cloth_model(device, 0.003, cells=3)
    solver = _solver(model, "hash_grid", radius, collision_pipeline=newton.CollisionPipeline(model))
    s0, s1, control = model.state(), model.state(), model.control()
    solver.step(s0, s1, control, None, 1.0 / 300.0)
    with wp.ScopedCapture(device=model.device) as capture:
        solver.step(s0, s1, control, None, 1.0 / 300.0)
    near = model.particle_q.numpy().copy()
    near -= (0.033, 0.031, 0.501)
    far = near.copy()
    # Separate the layers beyond the hash period. A shared bucket does not imply contact.
    far[len(far) // 2 :, 0] += 3.844
    stretched = near.copy()
    stretched[:, 0] *= 2.5
    mixed = near.copy()
    mixed[0, 0] -= 0.10
    for frame, positions in enumerate((near, far, stretched, mixed, near)):
        with test.subTest(frame=frame):
            s0.particle_q.assign(positions)
            s0.particle_qd.zero_()
            wp.capture_launch(capture.graph)
            _check_rows(test, solver.trimesh_collision_info, _all_pairs(model, positions), radius)
            if positions is mixed:
                large = solver._hash_grid_detector.engine.scalars[6:8].cpu().numpy()
                test.assertTrue(0 < large[0] < model.tri_count)
                test.assertTrue(0 < large[1] < model.edge_count)
            test.assertTrue(np.isfinite(s1.particle_q.numpy()).all())


def test_counting_overflow(test: TestNeDOCollision, device: torch.device) -> None:
    """Force the bounded candidate scratch to overflow during replay. Preserve Newton's counts and minima."""
    model = layered_cloth_model(device, 0.003, cells=3)
    radius = 0.01
    solver = _solver(model, "hash_grid", radius)
    engine = solver._hash_grid_detector.engine
    engine.cand_cap = 1
    state = model.state()
    with solver._work.scope():
        solver._collision_detection_penetration_free(state)
    with wp.ScopedCapture(device=model.device) as capture:
        with solver._work.scope():
            solver._collision_detection_penetration_free(state)
    wp.capture_launch(capture.graph)
    test.assertGreater(int(engine.scalars[2]), 1)
    test.assertGreater(int(engine.scalars[3]), 1)
    _check_rows(test, solver.trimesh_collision_info, _all_pairs(model, state.particle_q.numpy()), radius)


def test_incremental_dat(test: TestNeDOCollision, device: torch.device) -> None:
    """The second update can advance past the first plane without changing the detection reference."""
    model = layered_cloth_model(device, 0.003, cells=6)
    detector = "hash_grid" if device.type == "cuda" else "bvh"
    solver = _solver(model, detector, 0.01, rings=2)
    state = model.state()
    # Warm up one complete step. Freeze its collision set and drive the same update repeatedly.
    solver.step(state, model.state(), model.control(), None, 1.0 / 300.0)
    state = model.state()
    with solver._work.scope():
        solver._collision_detection_penetration_free(state)
    reference = state.particle_q.numpy().copy()
    top = reference[:, 2] > 0.501
    update = np.zeros_like(reference)
    update[top, 2] = -0.003
    solver._particle_update.assign(update)

    def advance():
        solver._apply_updates(state, None, 1.0 / 300.0)

    if device.type == "cuda":
        with wp.ScopedCapture(device=model.device) as capture:
            advance()

    for i in range(4):
        before = state.particle_q.numpy().copy()
        if device.type == "cuda":
            wp.capture_launch(capture.graph)
        else:
            advance()
        current = state.particle_q.numpy().copy()
        np.testing.assert_array_equal(solver.pos_prev_collision_detection.numpy(), reference)
        np.testing.assert_allclose(solver._particle_applied.numpy(), current - before, atol=1e-7)
        np.testing.assert_allclose(solver.particle_displacements.numpy(), current - reference, atol=1e-7)
        travel = reference[top, 2] - current[top, 2]
        if i == 0:
            test.assertLess(float(travel.max()), 0.0026)
        if i == 1:
            test.assertGreater(float(travel.min()), 0.0028)
        test.assertTrue(np.all(current[top, 2] > 0.5))

    # Isolate Dmax from oblique contact planes. Start another interval with separated layers.
    state = model.state()
    reference[top, 2] += 0.05
    state.particle_q.assign(reference)
    with solver._work.scope():
        solver._collision_detection_penetration_free(state)
    update[top] = (0.0, 0.0, -0.002)
    solver._particle_update.assign(update)
    advance()
    # A tangential step hits the original sphere while preserving the previous normal advance.
    update[top] = (0.02, 0.0, 0.0)
    solver._particle_update.assign(update)
    advance()
    delta = state.particle_q.numpy() - reference
    np.testing.assert_allclose(np.linalg.norm(delta[top], axis=1), 0.00425, atol=2e-7)
    np.testing.assert_allclose(-delta[top, 2], 0.002, atol=1e-7)


add_function_test(TestNeDOCollision, "test_incremental_dat", test_incremental_dat)
add_function_test(TestNeDOCollision, "test_counting_overflow", test_counting_overflow, devices=get_cuda_test_devices())
add_function_test(TestNeDOCollision, "test_self_contact_defaults", test_self_contact_defaults)
add_function_test(TestNeDOCollision, "test_detector_selection", test_detector_selection)
add_function_test(TestNeDOCollision, "test_grid_worlds", test_grid_worlds, devices=get_cuda_test_devices())
add_function_test(TestNeDOCollision, "test_grid_replay_rows", test_grid_replay_rows, devices=get_cuda_test_devices())
for name, function in (
    ("all_pairs", test_all_pairs),
    ("triangle_only", test_triangle_only),
    ("contact_band", test_contact_band),
    ("exclusions", test_exclusions),
):
    add_function_test(TestNeDOCollision, f"test_{name}_bvh", function, detector="bvh")
    add_function_test(
        TestNeDOCollision,
        f"test_{name}_hash_grid",
        function,
        detector="hash_grid",
        devices=get_cuda_test_devices(),
    )
