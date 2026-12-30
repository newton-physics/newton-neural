# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``NeDODeformable``: the learned optimizer of particles, cloth and tets.

One node per particle, one edge per mesh edge. The inputs of a particle are the current gradient and the (gradient,
update) pairs of the last ``history_window`` iterations, each a 3-vector in the particle's local frame. A network
with one more input also reads the size of the gradient: the base-10 logarithm of the gradient RMS of the particle's
normalisation group. The frame is the particle's rest frame carried by the best rotation of its rest 1-ring onto the
current one; it is fitted again at every iteration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import newton
import numpy as np
import torch
import warp as wp
from newton import ParticleFlags
from torch import Tensor

from . import optimizer_kernels as OK
from .kernels import KINEMATIC, fit_local_frames
from .learned import LearnedOptimizer
from .optimizer import NeDOStateData
from .rigid import _check_closed_settings

if TYPE_CHECKING:
    from ..solvers.solver_nedo import SolverNeDO

_SETTINGS = {
    "width": (96,),
    "vector_size": (3,),
    "scale_size": (1,),
    "depth": (1,),
    "initial_rotational_scale": (None,),
    "scale_carry_ratio": (None,),
    "scale_response": ("original",),
}
"""Network settings of a deformable checkpoint with the values this optimizer supports. ``history_window`` and
``input_size`` are checked on their own."""


def vector_inputs(history_window: int) -> int:
    """Number of vector inputs of a particle: the gradient and ``history_window`` (gradient, update) pairs."""
    return 3 + 6 * history_window


REFERENCE_TILT = 0.1  # share of the side axis in the reference direction of the rest tangent


def rest_frames(rest: Tensor, faces: Tensor, up_axis: int) -> Tensor:
    """Rest frames ``Q`` [P, 3, 3] with the columns u, v, N: N is the area-weighted rest normal of the particle's
    faces, u the reference direction (up plus a small share of the side axis) projected into the tangent plane,
    v = N x u. A particle without a face gets a fixed axis as its normal."""
    points = rest.double()
    normal = torch.zeros_like(points)
    if faces.numel():
        a, b, c = points[faces].unbind(1)
        face_normal = torch.linalg.cross(b - a, c - a)
        normal = normal.index_add_(0, faces.flatten(), face_normal.repeat_interleave(3, 0))
    axes = torch.eye(3, dtype=points.dtype, device=points.device)
    up, side, other = axes[up_axis], axes[(up_axis + 1) % 3], axes[(up_axis + 2) % 3]
    length = normal.norm(dim=-1, keepdim=True)
    normal = torch.where(length > 0, normal / length.clamp_min(1e-300), other)
    reference = up + REFERENCE_TILT * side
    tangent = reference - (normal @ reference)[:, None] * normal
    fallback = side - (normal @ side)[:, None] * normal
    tangent = torch.where(tangent.norm(dim=-1, keepdim=True) > 1e-3, tangent, fallback)
    u = torch.nn.functional.normalize(tangent, dim=-1)
    return torch.stack((u, torch.linalg.cross(normal, u), normal), -1).to(torch.float32)


def element_edges(model: newton.Model) -> np.ndarray:
    """Unique undirected particle pairs [M, 2] of the triangle and tet edges."""
    pairs = []
    if int(model.tri_count):
        tri = model.tri_indices.numpy()
        pairs += [tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]
    if int(model.tet_count):
        tet = model.tet_indices.numpy()
        pairs += [tet[:, [a, b]] for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))]
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.unique(np.sort(np.concatenate(pairs).astype(np.int64), axis=1), axis=0)


def object_groups(model: newton.Model) -> np.ndarray:
    """Normalisation group of each particle: its deformable object.

    Newton records each cloth as a surface and each tet body as a volume, with a particle range. The particles of
    one object form one group, also when the object has several unconnected parts. Particles in no object, such as
    those added one by one, form one group per world.
    """
    count = int(model.particle_count)
    group = np.full(count, -1, dtype=np.int64)
    objects = 0
    for kind in ("surface", "volume"):
        starts = getattr(model, f"{kind}_particle_start", None)
        ends = getattr(model, f"{kind}_particle_end", None)
        if starts is None or ends is None:
            continue
        for start, end in zip(starts.numpy(), ends.numpy(), strict=True):
            group[int(start) : int(end)] = objects
            objects += 1
    rest = group < 0
    if rest.any():
        world = model.particle_world.numpy() if model.particle_world is not None else np.zeros(count, dtype=np.int64)
        _, compact = np.unique(world[rest], return_inverse=True)
        group[rest] = objects + compact
    _, compact = np.unique(group, return_inverse=True)
    return compact.astype(np.int64)


class NeDODeformable(LearnedOptimizer):
    """NeDO deformable: the optimizer of the particles.

    Args:
        checkpoint: File in the newton-neural checkpoint format. ``None`` loads the deformable file of the package.
        scale_by: The particles that share one gradient RMS and one step scale. ``"object"``: the particles of one
            deformable object of Newton, which is one cloth or one volume as one ``add_cloth_*`` or ``add_soft_*``
            call adds it; an object can have several unconnected parts. ``"world"``: all particles of one world.
        history_at_step_start: History policy at the first iteration. Defaults to ``"carry"`` regardless of
            checkpoint metadata. Pass the policy used in training, for example ``"keep_scale"``, explicitly.
    """

    scale_by_values = ("object", "world")
    history_at_step_start_default = "carry"
    packaged_checkpoint = "nedo_deformable.pt"

    def _check_settings(self, settings: dict[str, Any]) -> None:
        _check_closed_settings(self.checkpoint, settings, _SETTINGS)
        window = settings["history_window"]
        if type(window) is not int or window < 1:
            raise ValueError(f"{self.checkpoint}: history_window = {window!r}; it must be a positive integer")
        size = vector_inputs(window)
        if settings["input_size"] not in (size, size + 1):
            raise ValueError(
                f"{self.checkpoint}: input_size = {settings['input_size']!r}; a deformable network with a history "
                f"window of {window} has {size} inputs, or {size + 1} with the gradient size"
            )

    @property
    def reads_gradient_size(self) -> bool:
        """True for a network that reads the logarithm of the gradient RMS as one more input."""
        return self.network.input_size == vector_inputs(self.network.history_window) + 1

    def bind(self, solver: SolverNeDO) -> None:
        """Attach to ``solver``: the mesh graph, the group of each particle, the rest frames and a fresh
        history."""
        super().bind(solver)
        self._deploy(solver)
        model = solver.model
        device = torch.device(wp.device_to_torch(model.device))
        count = int(model.particle_count)
        pairs = element_edges(model)
        flags = wp.to_torch(model.particle_flags)
        free = ((flags & int(ParticleFlags.ACTIVE)) != 0) & ((flags & KINEMATIC) == 0)
        free &= wp.to_torch(model.particle_mass) > 0.0
        world = (
            wp.to_torch(model.particle_world) if model.particle_world is not None else torch.zeros(count, device=device)
        )
        if self.scale_by == "world":
            _, compact = np.unique(world.cpu().numpy(), return_inverse=True)
            group = torch.as_tensor(compact.astype(np.int64), device=device)
        else:
            group = torch.as_tensor(object_groups(model), device=device)
        self._set_graph(torch.as_tensor(pairs, device=device), count, group, free, world)
        graph = self.graph
        with torch.inference_mode(False):
            rest = wp.to_torch(model.particle_q).clone()
            faces = (
                wp.to_torch(model.tri_indices).long()
                if int(model.tri_count)
                else torch.zeros((0, 3), dtype=torch.long, device=device)
            )
            up_axis = int(model.up_axis)
            self.rest_frame = rest_frames(rest, faces, up_axis).contiguous()
            self.rest_edge = (rest[graph.source] - rest[graph.target]).contiguous()
            self.frames = torch.zeros(count, 3, 3, dtype=torch.float32, device=device)
            self._source = graph.source.to(torch.int32).contiguous()
            self._row_ptr = graph.row_ptr.to(torch.int32).contiguous()
        # Warp views of the frame fit
        self._wp_source = wp.from_torch(self._source, dtype=wp.int32)
        self._wp_row_ptr = wp.from_torch(self._row_ptr, dtype=wp.int32)
        self._wp_rest_edge = wp.from_torch(self.rest_edge, dtype=wp.vec3)
        self._wp_rest_frame = wp.from_torch(self.rest_frame, dtype=wp.mat33)
        self._wp_frames = wp.from_torch(self.frames, dtype=wp.mat33)
        # arrays that only the kernels use
        self._free_count = wp.array(graph.free_count.cpu().numpy(), dtype=float, device=self._device)
        # largest magnitude and sum of the scaled squares of the gradient per group, [G, 1]
        self._peak = wp.zeros((graph.group_count, 1), dtype=float, device=self._device)
        self._scaled_squares = wp.zeros((graph.group_count, 1), dtype=float, device=self._device)
        self._update = wp.zeros((count, 3), dtype=float, device=self._device)  # the update that the history stores

    def fit_frames(self, particle_q: wp.array[wp.vec3]) -> Tensor:
        """Frames ``F`` [P, 3, 3] (columns: two tangents, normal) at the positions ``particle_q``."""
        wp.launch(
            fit_local_frames,
            dim=self.graph.node_count,
            inputs=[particle_q, self._wp_source, self._wp_row_ptr, self._wp_rest_edge, self._wp_rest_frame],
            outputs=[self._wp_frames],
            device=self.solver.model.device,
        )
        return self.frames

    def initialize(self, data: NeDOStateData) -> None:
        """Keep Warp views of the iterate and of the forces of this step."""
        self._wp_particle_q = wp.from_torch(data.particle_q, dtype=wp.vec3, requires_grad=False)
        self._particle_forces = wp.from_torch(data.particle_forces, dtype=wp.vec3, requires_grad=False)

    def iterate(self, data: NeDOStateData, clear_history: bool) -> Tensor:
        """Return the update of the particles [P, 3] [m], world frame. The tensor is a buffer of the optimizer;
        the next call writes it again."""
        if clear_history:
            self._apply_history_option()
        count = self.graph.node_count
        self._peak.zero_()
        self._scaled_squares.zero_()
        self._launch(
            OK.evaluate_particle_gradient,
            count,
            [self._particle_forces, self._free, self._group],
            [self._gradient, self._peak],
        )
        self._launch(
            OK.accumulate_scaled_squares, count, [self._gradient, self._group, self._peak], [self._scaled_squares]
        )
        self.fit_frames(self._wp_particle_q)
        self._launch(
            OK.evaluate_particle_features,
            count,
            [
                self._gradient,
                self._wp_last_gradient,
                self._wp_last_update,
                self._wp_older,
                self._wp_frames,
                self._group,
                self._peak,
                self._scaled_squares,
                self._free_count,
                self._wp_log_scale,
            ],
            [self._wp_features],
        )
        network_direction = self._network(self._features)
        self._launch(
            OK.evaluate_particle_update,
            count,
            [network_direction, self._wp_new_log_scale, self._wp_frames, self._free, self._group],
            [self._wp_proposed],
        )
        return self._proposed

    def commit(self, applied: Tensor) -> None:
        """Store the applied update in the history, in the world frame."""
        self._launch(
            OK.mask_kinematic_update,
            self.graph.node_count,
            [wp.from_torch(applied, requires_grad=False), self._free],
            [self._update],
        )
        self._store_history(self._update)
