# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bind the two-level NeDO counting grid to SolverNeDO self-contact buffers.

Use Warp for the counting grid and Triton for the distance tests and grouped
writes. All operations in a detection run on the caller's CUDA stream.
"""

from __future__ import annotations

import warnings

import newton
import torch
import warp as wp

from .vbd_access import TriMeshCollisionInfo


def resolve_detector(model: newton.Model, enabled: bool, requested: str) -> str:
    """Resolve the backend once, without importing Triton for CPU or explicit BVH runs."""
    if requested not in ("auto", "bvh", "hash_grid"):
        raise ValueError(f"particle_self_contact_detector must be 'auto', 'bvh' or 'hash_grid', got {requested!r}")
    if not enabled or not model.particle_count or requested == "bvh":
        return "bvh"
    if requested == "auto" and not (model.device.is_cuda and model.tri_count):
        return "bvh"
    if not model.device.is_cuda:
        raise ValueError('particle_self_contact_detector="hash_grid" requires CUDA. Use "bvh" on CPU.')
    if not model.tri_count:
        raise ValueError('particle_self_contact_detector="hash_grid" requires a particle triangle mesh.')

    from . import hash_kernels  # noqa: PLC0415 - Only the CUDA grid needs Triton.

    if hash_kernels.triton is None:
        warnings.warn(
            "Triton is unavailable. Falling back to Newton's BVH for particle self-contact.",
            RuntimeWarning,
            stacklevel=3,
        )
        return "bvh"
    return "hash_grid"


class _Query:
    """Bind the primitive indices, exclusions and uniform Newton rows for one query kind."""

    def __init__(self, primitives, filters, pairs, counts, nearest):
        self.primitives = primitives
        self.n, self.width = primitives.shape
        self.rows = counts.shape[0]
        self.capacity = pairs.shape[0] // (2 * self.rows)
        self.pairs = wp.to_torch(pairs)
        self.counts = wp.to_torch(counts)
        self.nearest = wp.to_torch(nearest)
        values, offsets = filters
        self.filters = wp.to_torch(values) if values is not None and values.size else None
        self.filter_offsets = wp.to_torch(offsets) if self.filters is not None else None

    def filter_keys(self):
        if self.filters is None:
            return self.primitives.new_empty(0, dtype=torch.long)
        rows = torch.arange(self.rows, device=self.filters.device)
        return torch.repeat_interleave(rows, self.filter_offsets.diff()) * self.n + self.filters.long()


class HashGridDetector:
    """Run NeDO's grid on CUDA and write the contact rows consumed by Newton and NeDO."""

    def __init__(self, model: newton.Model, info: TriMeshCollisionInfo, filters: tuple, epsilon: float):
        from . import hash_kernels  # noqa: PLC0415 - Only the CUDA grid needs Triton.

        self.kernels = hash_kernels
        self.epsilon = epsilon
        self.rest = wp.to_torch(model.particle_q)
        self.world = wp.to_torch(model.particle_world) if model.world_count > 1 else None
        self.triangle_min_dist = info.triangle_colliding_vertices_min_dist
        self.queries = []
        with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(model.device))):
            self.queries.append(
                _Query(
                    wp.to_torch(model.tri_indices),
                    filters[0],
                    info.vertex_colliding_triangles,
                    info.vertex_colliding_triangles_count,
                    info.vertex_colliding_triangles_min_dist,
                )
            )
            if model.edge_count:
                # The first two columns are the opposite vertices of bending hinges.
                self.queries.append(
                    _Query(
                        wp.to_torch(model.edge_indices)[:, 2:4].contiguous(),
                        filters[1],
                        info.edge_colliding_edges,
                        info.edge_colliding_edges_count,
                        info.edge_colliding_edges_min_dist,
                    )
                )

            from .counting import CountingEngine  # noqa: PLC0415

            faces = self.queries[0].primitives
            edges = self.queries[1].primitives if len(self.queries) > 1 else faces.new_empty((0, 2))
            vt = self.queries[0].filter_keys()
            ee = self.queries[1].filter_keys() if len(self.queries) > 1 else vt.new_empty(0)
            self.engine = CountingEngine(
                self.rest,
                faces,
                edges,
                vt,
                ee,
                [q.rows * min(q.capacity, 16) for q in self.queries],
                directed=True,
            )

    def detect(self, x: wp.array, radius: float, exclusion: float) -> None:
        """Consume each flat candidate list before its shared scratch is reused."""
        positions = wp.to_torch(x)
        self.triangle_min_dist.fill_(radius)
        engine = self.engine

        def consume(index, meta):
            query = self.queries[index]
            query.counts.zero_()
            query.nearest.fill_(radius)
            self.kernels.query_contacts[(engine.blocks,)](
                positions,
                query.primitives,
                meta,
                engine.cand_src,
                engine.cand_dst,
                engine.scalars[2 + index :],
                query.filters,
                query.filter_offsets,
                query.pairs,
                query.counts,
                query.nearest,
                radius,
                self.epsilon,
                self.world,
                self.rest if exclusion > 0 else None,
                exclusion,
                query.rows,
                query.n,
                engine.cand_cap,
                query.capacity,
                index == 0,
                128,
                num_warps=4,
                enable_fp_fusion=False,
            )

        engine.run(positions, radius, consume)
