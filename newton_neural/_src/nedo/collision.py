# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bind the standalone NeDO Triton hash grid to the self-contact buffers of SolverNeDO.

The launch sequence follows GridQuery in nedo/collision/hash.py at zhojyu/nedo@7fdfb8c.
Warp supplies the scan and stable radix sort over preallocated storage. The caller captures
the whole solver step on one stream, including the queries. No pair counts leave the GPU.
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

    def __init__(self, primitives, filters, pairs, counts, nearest, *, undirected: bool = False):
        self.primitives = primitives
        self.n, self.width = primitives.shape
        self.grid = ((self.n + 255) // 256,)
        self.rows = counts.shape[0]
        self.capacity = pairs.shape[0] // (2 * self.rows)
        self.pairs = wp.to_torch(pairs)
        self.counts = wp.to_torch(counts)
        self.nearest = wp.to_torch(nearest)
        self.undirected = undirected
        values, offsets = filters
        self.filters = wp.to_torch(values) if values is not None and values.size else None
        self.filter_offsets = wp.to_torch(offsets) if self.filters is not None else None


class HashGridDetector:
    """Run NeDO's grid on CUDA and write the contact rows consumed by Newton and NeDO."""

    def __init__(
        self, model: newton.Model, info: TriMeshCollisionInfo, filters: tuple, epsilon: float, *, directed_edges: bool
    ):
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
                        undirected=not directed_edges,
                    )
                )

            # Reuse the same buffers for the two grids. Radix sort needs a second half for scratch.
            n = max(model.tri_count, model.edge_count)
            device = self.rest.device
            self.centers = torch.empty(3 * n, dtype=torch.float32, device=device)
            for query in self.queries:
                query.center_axes = self.centers[: 3 * query.n].view(3, query.n).unbind()
            self.extent = torch.empty(1, dtype=torch.int32, device=device)
            self.cell = torch.empty(1, dtype=torch.float32, device=device)
            self.keys = torch.empty(2 * n, dtype=torch.int32, device=device)
            self.order = torch.empty_like(self.keys)
            self.histogram = torch.empty(64**3 + 1, dtype=torch.int32, device=device)
            self.offsets = torch.empty_like(self.histogram)
            self.sort_buffers = wp.from_torch(self.keys), wp.from_torch(self.order)
            self.scan_buffers = wp.from_torch(self.histogram), wp.from_torch(self.offsets)
            self.vertices = torch.empty(3 * n, dtype=torch.int32, device=device)
            self.coordinates = torch.empty(9 * n, dtype=torch.float32, device=device)

    def detect(self, x: wp.array, radius: float, exclusion: float) -> None:
        """Run on the Warp stream that SolverNeDO makes current for torch and Triton."""
        positions = wp.to_torch(x)
        self.triangle_min_dist.fill_(radius)
        for query in self.queries:
            n, k = query.n, query.width
            self.extent.zero_()
            self.histogram.zero_()
            self.kernels.grid_centers_extent[query.grid](
                positions, query.primitives, self.centers, self.extent, n, k, 256
            )
            self.kernels.grid_keys_histogram[query.grid](
                *query.center_axes,
                self.extent,
                self.keys,
                self.order,
                self.histogram,
                self.cell,
                radius,
                n,
                k == 2,
                256,
            )
            wp.utils.array_scan(*self.scan_buffers, inclusive=False)
            wp.utils.radix_sort_pairs(*self.sort_buffers, n)
            self.kernels.pack_primitives[query.grid](
                positions, query.primitives, self.order, self.vertices, self.coordinates, n, k, 256
            )
            if query.undirected:
                query.counts.zero_()
                query.nearest.fill_(radius)
            self.kernels.query_contacts[(query.rows,)](
                positions,
                self.order,
                self.keys,
                self.offsets,
                self.vertices,
                self.coordinates,
                query.filters,
                query.filter_offsets,
                query.pairs,
                query.counts,
                query.nearest,
                self.cell,
                radius,
                self.epsilon,
                self.world,
                self.rest if exclusion > 0.0 else None,
                exclusion,
                n,
                query.capacity,
                64,
                k == 3,
                query.undirected,
                num_warps=1,
                enable_fp_fusion=False,
            )
