# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``NeDORigidMaximal``: the learned optimizer of articulated rigid bodies.

One node per body, one edge per body-body joint. The inputs of a body are the current gradient and the (gradient,
direction) pairs of the last ``history_window`` iterations, each a 6-vector (translation, rotation) in the body
frame. The translation part of a gradient is a force [N], the rotation part a torque [N m]; each part is divided by
its own softened RMS over the dynamic bodies in the closed one-ring of the joint graph. The packaged network
also reads the two log magnitudes and previous log scales. It predicts one direction and two absolute scales
per body, a length [m] and an angle [rad]. The older shared-scale network uses RMS over the articulation.
``iterate`` returns the step in the world frame.
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any

import newton
import numpy as np
import torch
import warp as wp
from newton import JointType
from torch import Tensor

from . import optimizer_kernels as OK
from .learned import WEIGHTS, LearnedOptimizer
from .network import RIGID_WIDTHS, Graph, group_sum
from .optimizer import NeDOStateData

if TYPE_CHECKING:
    from ..solvers.solver_nedo import SolverNeDO

_SETTINGS = {
    "width": RIGID_WIDTHS,
    "vector_size": (6,),
    "scale_size": (2,),
    "depth": (1,),
    "scale_response": ("original", "log_reciprocal", "absolute"),
}
"""Network settings of a rigid checkpoint with the values this optimizer supports. ``input_size``,
``history_window``, the two start scales and the carry ratio are checked on their own."""


def body_objects(model: newton.Model) -> np.ndarray:
    """Object of each body: its articulation in its world; a body in no articulation is an object of its own.

    A body belongs to the articulation of a joint that has it as the parent or as the child; the child joint wins.
    """
    body_count = int(model.body_count)
    label = -1 - np.arange(body_count, dtype=np.int64)
    if int(model.joint_count) and model.joint_articulation is not None:
        parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
        articulation = model.joint_articulation.numpy()
        # A root link can occur only as a parent. Child membership takes precedence.
        for index in (parent, child):
            valid = (index >= 0) & (articulation >= 0)
            label[index[valid]] = articulation[valid]
    world = model.body_world.numpy() if model.body_world is not None else np.zeros(body_count, dtype=np.int64)
    _, compact = np.unique(np.stack((world, label), axis=1), axis=0, return_inverse=True)
    return compact.reshape(-1).astype(np.int64)


def dynamic_ring(graph: Graph, device: wp.Device) -> tuple[wp.array, wp.array]:
    """CSR for RMS. Parallel joints send separate messages but each dynamic neighbour counts once."""
    count = graph.node_count
    keys = (graph.target * count + graph.source)[graph.free[graph.source]]
    keys = torch.unique(keys, sorted=True)
    sizes = torch.bincount(keys // count, minlength=count)
    offsets = torch.cat((sizes.new_zeros(1), sizes.cumsum(0)))
    return (
        wp.array(offsets.cpu().numpy(), dtype=wp.int32, device=device),
        wp.array((keys % count).cpu().numpy(), dtype=wp.int32, device=device),
    )


class NeDORigidMaximal(LearnedOptimizer):
    """NeDO rigid: the optimizer of the bodies.

    .. experimental::
        NeDO rigid is an experiment. It may change drastically at any time, and its performance is not
        guaranteed.

    Args:
        checkpoint: File in the newton-neural checkpoint format. ``None`` loads the rigid file of the package.
        scale_by: The default local network uses ``"body"``. Each body reads its own raw log scales from
            the previous iteration and predicts new ones without pooling. With no checkpoint, ``"world"`` or
            ``"articulation"`` selects the earlier shared-scale weights trained with world pooling. With a custom
            checkpoint the default follows its architecture. Shared-scale weights take RMS per articulation.
        history_at_step_start: History policy at the first iteration. Defaults to ``"carry"`` regardless of
            checkpoint metadata. Pass the policy used in training, for example ``"keep_scale"``, explicitly.
    """

    scale_by_values = ("body", "world", "articulation")
    history_at_step_start_default = "carry"
    packaged_checkpoint = "nedo_rigid.pt"

    def __init__(
        self,
        *,
        checkpoint: str | os.PathLike[str] | None = None,
        scale_by: str | None = None,
        history_at_step_start: str | None = None,
    ) -> None:
        if scale_by is not None and scale_by not in self.scale_by_values:
            raise ValueError(f"scale_by must be one of {self.scale_by_values}, got {scale_by!r}")
        if checkpoint is None and scale_by in ("world", "articulation"):
            checkpoint = WEIGHTS / "nedo_rigid_world.pt"
        super().__init__(checkpoint=checkpoint, history_at_step_start=history_at_step_start)
        self.scale_by = scale_by or ("body" if self.network.fully_local else "world")
        if (self.scale_by == "body") != self.network.fully_local:
            raise ValueError(f"{self.checkpoint} is incompatible with scale_by={self.scale_by!r}")

    def _check_settings(self, settings: dict[str, Any]) -> None:
        _check_closed_settings(self.checkpoint, settings, _SETTINGS)
        window = settings["history_window"]
        if type(window) is not int or window < 1:
            raise ValueError(f"{self.checkpoint}: history_window = {window!r}; it must be a positive integer")
        expected = 6 + 12 * window + (4 if settings["scale_response"] == "absolute" else 0)
        if settings["input_size"] != expected:
            raise ValueError(
                f"{self.checkpoint}: input_size = {settings['input_size']!r}; a rigid network with a history "
                f"window of {window} has {expected} inputs"
            )

    def bind(self, solver: SolverNeDO) -> None:
        """Attach to ``solver``: the joint graph, the object and the normalisation group of each body, and a fresh
        history."""
        super().bind(solver)
        model = solver.model
        device = torch.device(wp.device_to_torch(model.device))
        body_count = int(model.body_count)
        pairs = np.zeros((0, 2), dtype=np.int64)
        if int(model.joint_count):
            parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
            kind = model.joint_type.numpy()
            enabled = model.joint_enabled.numpy().astype(bool)
            keep = (parent >= 0) & (child >= 0) & enabled & (kind != int(JointType.FREE))
            pairs = np.stack((parent[keep], child[keep]), -1).astype(np.int64)
        free = wp.to_torch(solver.body_inv_mass_effective) > 0.0
        world = (
            wp.to_torch(model.body_world) if model.body_world is not None else torch.zeros(body_count, device=device)
        )
        if self.network.fully_local:
            group = torch.arange(body_count, device=device)
        else:
            body_object = torch.as_tensor(body_objects(model), device=device)
            group = body_object
            if self.scale_by == "world":
                _, compact = np.unique(world.cpu().numpy(), return_inverse=True)
                group = torch.as_tensor(compact.astype(np.int64), device=device)
        self._set_graph(torch.as_tensor(pairs, device=device), body_count, group, free, world)
        self._deploy(solver, precision=solver.rigid_precision, backend=solver._rigid_inference_backend)
        if self.network.fully_local:
            self._ring_offsets, self._ring_sources = dynamic_ring(self.graph, self._device)
        else:
            with torch.inference_mode(False):
                self.body_object = body_object.clone()
                object_count = int(body_object.max()) + 1 if body_count else 0
                self.object_free_count = group_sum(free.to(torch.float32), body_object, object_count)
                # bounds of the step scale that a step takes from the last step, [G, 2]
                radius = math.log(self.network.scale_carry_ratio)
                self.min_carry_log_scale = self.initial_log_scale - radius
                self.max_carry_log_scale = self.initial_log_scale + radius
            self._wp_min_carry_log_scale = wp.from_torch(self.min_carry_log_scale, requires_grad=False)
            self._wp_max_carry_log_scale = wp.from_torch(self.max_carry_log_scale, requires_grad=False)
            # arrays that only the kernels use
            self._body_object = wp.array(body_object.cpu().numpy(), dtype=wp.int32, device=self._device)
            self._object_free_count = wp.array(self.object_free_count.cpu().numpy(), dtype=float, device=self._device)
            # largest magnitude and sum of the scaled squares of the force and of the torque per object, [O, 2]
            self._peak = wp.zeros((object_count, 2), dtype=float, device=self._device)
            self._scaled_squares = wp.zeros((object_count, 2), dtype=float, device=self._device)
        # body rotation in whose frame the history vectors are; any value serves an empty history
        identity = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (body_count, 1))
        self._rotation = wp.array(identity, dtype=wp.quat, device=self._device)
        # direction of the network, zero on a kinematic body; the history keeps it exactly, with no round trip
        # through the world frame
        self._direction = wp.zeros((body_count, 6), dtype=float, device=self._device)

    def _start_step(self) -> None:
        """Apply the history policy. Only relative scales use carry bounds."""
        self._apply_history_option()
        if self.network.fully_local:
            return
        self._launch(
            OK.clamp_log_scale,
            self.graph.group_count,
            [self._wp_min_carry_log_scale, self._wp_max_carry_log_scale],
            [self._wp_log_scale],
        )

    def initialize(self, data: NeDOStateData) -> None:
        """Keep Warp views of the iterate and of the forces of this step."""
        self._body_q = wp.from_torch(data.body_q, dtype=wp.transform, requires_grad=False)
        self._body_forces = wp.from_torch(data.body_forces, dtype=wp.vec3, requires_grad=False)
        self._body_torques = wp.from_torch(data.body_torques, dtype=wp.vec3, requires_grad=False)

    def iterate(self, data: NeDOStateData, clear_history: bool) -> Tensor:
        """Return the update of the bodies [B, 6]: translation of the centre of mass [m], rotation vector [rad],
        world frame. The tensor is a buffer of the optimizer; the next call writes it again."""
        if clear_history:
            self._start_step()
        body_count = self.graph.node_count
        history = [self._wp_last_gradient, self._wp_last_update, self._wp_older]
        self._launch(OK.transport_rigid_history, body_count, [self._body_q], [self._rotation, *history])
        if self.network.fully_local:
            self._launch(
                OK.evaluate_rigid_gradient,
                body_count,
                [self._rotation, self._body_forces, self._body_torques, self._free, None],
                [self._gradient, None],
            )
            self._launch(
                OK.evaluate_local_rigid_features,
                body_count,
                [self._gradient, *history, self._free, self._ring_offsets, self._ring_sources, self._wp_log_scale],
                [self._wp_features],
            )
        else:
            self._peak.zero_()
            self._scaled_squares.zero_()
            self._launch(
                OK.evaluate_rigid_gradient,
                body_count,
                [self._rotation, self._body_forces, self._body_torques, self._free, self._body_object],
                [self._gradient, self._peak],
            )
            self._launch(
                OK.accumulate_scaled_squares,
                body_count,
                [self._gradient, self._body_object, self._peak],
                [self._scaled_squares],
            )
            self._launch(
                OK.evaluate_rigid_features,
                body_count,
                [
                    self._gradient,
                    *history,
                    self._free,
                    self._body_object,
                    self._peak,
                    self._scaled_squares,
                    self._object_free_count,
                ],
                [self._wp_features],
            )
        network_direction = self._network(self._features)
        self._launch(
            OK.evaluate_rigid_update,
            body_count,
            [self._rotation, self._free, self._group, network_direction, self._wp_new_log_scale],
            [self._direction, self._wp_proposed],
        )
        return self._proposed

    def commit(self, applied: Tensor) -> None:
        """Store the gradient and the direction of the applied update in the history, in the body frame of this
        iteration."""
        self._launch(
            OK.evaluate_applied_direction,
            self.graph.node_count,
            [
                wp.from_torch(applied, requires_grad=False),
                self._wp_proposed,
                self._rotation,
                self._group,
                self._wp_new_log_scale,
            ],
            [self._direction],
        )
        self._store_history(self._direction)


def _check_closed_settings(path: Any, settings: dict[str, Any], supported: dict[str, tuple]) -> None:
    """Raise ``ValueError`` when ``settings`` lack a constructor argument of the network, hold another key, or hold
    a value outside ``supported``."""
    expected = {
        "input_size",
        "width",
        "vector_size",
        "scale_size",
        "depth",
        "initial_scale",
        "history_window",
        "initial_rotational_scale",
        "scale_carry_ratio",
        "scale_response",
    }
    if set(settings) != expected:
        different = sorted(set(settings) ^ expected)
        raise ValueError(f"{path}: the network settings differ from the arguments of NeDONetwork in {different}")
    for key, values in supported.items():
        value = settings[key]
        if not any(type(value) is type(option) and value == option for option in values):
            raise ValueError(f"{path}: network setting {key} = {value!r}; this optimizer supports {values}")
    _check_scales(path, settings)


def _check_scales(path: Any, settings: dict[str, Any]) -> None:
    """Validate the initial step scales and carry ratio stored in a checkpoint."""
    keys = ("initial_scale", "initial_rotational_scale") if settings["scale_size"] == 2 else ("initial_scale",)
    for key in keys:
        scale = settings[key]
        if not (isinstance(scale, float) and math.isfinite(scale) and scale > 0.0):
            raise ValueError(f"{path}: {key} = {scale!r} must be finite and positive")
    if settings["scale_response"] == "absolute":
        if settings["scale_carry_ratio"] is not None:
            raise ValueError(f"{path}: absolute scales require scale_carry_ratio = None")
    elif settings["scale_size"] == 2:
        ratio = settings["scale_carry_ratio"]
        if not (isinstance(ratio, float) and math.isfinite(ratio) and ratio >= 1.0):
            raise ValueError(f"{path}: scale_carry_ratio = {ratio!r} must be finite and at least 1")
