# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""What NeIO rigid and NeIO deformable share.

Both optimizers load a :class:`~newton_neural._src.neio.network.NeIONetwork` from a checkpoint, run it under the
precision and the compile option of their solver, and keep a history per node: the gradients and the updates of the
last ``history_window`` iterations and the logarithm of the step scale of each normalisation group. This module
holds that shared part, the option for the history at the start of a step, and the history reset of a group with a
value that is not finite.

Only the network runs in PyTorch. The history and the buffers around the network are PyTorch tensors with a Warp
view of the same memory (``_wp_...``); the kernels of :mod:`~newton_neural._src.neio.optimizer_kernels` read and
write them.
"""

from __future__ import annotations

import copy
import os
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import torch
import warp as wp
from torch import Tensor, nn

from ..core import checkpoint as checkpoint_file
from ..core.compilation import with_own_code
from ..core.precision import AUTOCAST_DTYPES, SWITCH_LOCK, TOLERANCES, Float32Products, Precision
from . import optimizer_kernels as OK
from .network import Graph, NeIONetwork
from .optimizer import NeuralIntrinsicOptimizer

if TYPE_CHECKING:
    from ..solvers.solver_neio import SolverNeIO

HISTORY_AT_STEP_START = ("clear", "carry", "keep_scale", "reset_scale")
"""Values of ``history_at_step_start``."""

WEIGHTS = Path(__file__).parent / "weights"
"""Folder of the checkpoints that come with the package."""

FIRST_CALL_TOLERANCES = {**TOLERANCES, Precision.TF32: 5e-2}
"""Largest difference of the first deployed network call from the eager call in IEEE float32 that a learned
optimizer accepts, as a part of the output. The values are the ones of the steppers of the package, except
``tf32``: the check takes the largest difference over all nodes, and a scene has thousands of nodes. On cloth
scenes of 2,500 to 38,000 particles a few nodes differ by up to 0.033 on the first call (0.045 on a later call),
while the root mean square of the difference stays below 0.004."""


class LearnedOptimizer(NeuralIntrinsicOptimizer):
    """Base of :class:`NeIORigid` and :class:`NeIODeformable`.

    Args:
        checkpoint: File in the newton-neural checkpoint format. ``None`` loads the file of the package.
        scale_by: The normalisation group: the nodes that share one step scale and the pooled mean of the scale
            head. NeIO deformable takes the gradient RMS over the same group; NeIO rigid takes it over each object.
            ``None`` selects the first value of the subclass.
        history_at_step_start: What the first iteration of a step sees of the last step. ``"clear"``: no history,
            and the step scale starts at its initial value. ``"carry"``: the history and the step scale of the last
            step. ``"keep_scale"``: no history, but the step scale of the last step. ``"reset_scale"``: the history
            of the last step, and the step scale starts at its initial value. ``None`` selects the value that the
            network of the subclass trained with. This option is temporary: it is removed when the comparison of
            the values is done.
    """

    scale_by_values: ClassVar[tuple[str, ...]] = ()
    """The normalisation groups of the subclass; the first is its default."""

    history_at_step_start_default: ClassVar[str] = "clear"
    """The value of ``history_at_step_start`` that the network of the subclass trained with."""

    packaged_checkpoint: ClassVar[str] = ""
    """Name of the checkpoint of the package for the subclass."""

    def __init__(
        self,
        *,
        checkpoint: str | os.PathLike[str] | None = None,
        scale_by: str | None = None,
        history_at_step_start: str | None = None,
    ) -> None:
        super().__init__()
        scale_by = self.scale_by_values[0] if scale_by is None else scale_by
        if history_at_step_start is None:
            history_at_step_start = self.history_at_step_start_default
        if scale_by not in self.scale_by_values:
            raise ValueError(f"scale_by must be one of {self.scale_by_values}, got {scale_by!r}")
        if history_at_step_start not in HISTORY_AT_STEP_START:
            raise ValueError(
                f"history_at_step_start must be one of {HISTORY_AT_STEP_START}, got {history_at_step_start!r}"
            )
        self.scale_by = scale_by
        self.history_at_step_start = history_at_step_start
        self.checkpoint = Path(WEIGHTS / self.packaged_checkpoint if checkpoint is None else checkpoint)
        manifest, state = checkpoint_file.read(self.checkpoint)
        holder = NeuralIntrinsicOptimizer.registered(str(manifest.get("model")))
        if holder is not type(self):
            raise ValueError(
                f"{self.checkpoint} holds the weights of {holder.__name__}, and {type(self).__name__} was asked "
                "to load it"
            )
        settings = dict(manifest.get("settings", {}))
        self._check_settings(settings)
        self.metadata: dict[str, Any] = dict(manifest.get("metadata", {}))
        self.network = NeIONetwork(**settings)
        self.network.load_state_dict(state, strict=True)
        self.network.eval()
        for parameter in self.network.parameters():
            parameter.requires_grad_(False)
        self.graph: Graph | None = None
        self.precision = Precision.FP32
        self.compiled = False
        self._deployed_call = None  # the network call under the precision and compile option; set by _deploy
        self._checked = False

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(checkpoint={self.checkpoint.name!r}, "
            f"training_step={self.metadata.get('training_step')}, scale_by={self.scale_by!r}, "
            f"history_at_step_start={self.history_at_step_start!r})"
        )

    def _check_settings(self, settings: dict[str, Any]) -> None:
        """Raise ``ValueError`` when ``settings`` of a checkpoint hold a value that this optimizer does not
        support. Every value is checked against a closed list; there is no silent fallback."""
        raise NotImplementedError

    # --------------------------------------------------------------------------------------------- deployment
    def _deploy(self, solver: SolverNeIO) -> None:
        """Move the network to the device of ``solver`` and build its call under the precision and the compile
        option of the solver. The first call after this is checked against eager IEEE float32."""
        device = torch.device(wp.device_to_torch(solver.model.device))
        self.network.to(device)
        self.precision = solver.precision
        self.compiled = solver.compiled
        dtype = AUTOCAST_DTYPES.get(self.precision)
        deployed = self.network if dtype is None else _with_linear_dtype(self.network, dtype)
        device_type = device.type

        def forward(
            features: Tensor,
            source: Tensor,
            target: Tensor,
            inv_degree: Tensor,
            group: Tensor,
            inv_group_size: Tensor,
            log_scale: Tensor,
        ) -> tuple[Tensor, Tensor]:
            with torch.autocast(device_type, dtype=dtype, enabled=dtype is not None):
                return deployed(features, source, target, inv_degree, group, inv_group_size, log_scale)

        if self.compiled:
            forward = torch.compile(with_own_code(forward), fullgraph=True, dynamic=False)
        self._deployed_call = forward
        self._checked = False

    def _network(self) -> wp.array2d[float]:
        """Run the deployed network on the node inputs ``_features``. Return a Warp view of its direction [N, V]
        and keep its new log step scale [G, S] in ``_new_log_scale`` with the view ``_wp_new_log_scale``."""
        graph = self.graph
        features = self._features
        inputs = (
            features,
            graph.source,
            graph.target,
            graph.inv_degree,
            graph.group,
            graph.inv_group_size,
            self.log_scale,
        )
        if features.device.type != "cuda":
            outputs = self._deployed_call(*inputs)
        else:
            with SWITCH_LOCK, Float32Products(tensor_float=self.precision is not Precision.FP32):
                outputs = self._deployed_call(*inputs)
        if not self._checked:
            self._check(inputs, outputs)
            self._checked = True
        direction, self._new_log_scale = outputs
        self._wp_new_log_scale = wp.from_torch(self._new_log_scale, requires_grad=False)
        return wp.from_torch(direction, requires_grad=False)

    def _check(self, inputs: tuple[Tensor, ...], outputs: tuple[Tensor, Tensor]) -> None:
        """Validate the first deployed call against the eager network in IEEE float32. It reads back to the
        host, which the first step of a solver may do."""
        device_type = inputs[0].device.type
        ieee = Float32Products(tensor_float=False) if device_type == "cuda" else nullcontext()
        with SWITCH_LOCK, ieee, torch.autocast(device_type, enabled=False):
            direction, log_scale = self.network(*inputs)
        old_log_scale = inputs[-1]
        error = 0.0
        # the direction is in (-1, 1); the change of the log step scale is of order 1
        for value, expected in ((outputs[0], direction), (outputs[1] - old_log_scale, log_scale - old_log_scale)):
            if value.numel():
                error = max(error, ((value - expected).abs().max() / expected.abs().max().clamp_min(1.0)).item())
        tolerance = FIRST_CALL_TOLERANCES[self.precision]
        if not error <= tolerance:  # fails on NaN as well
            raise RuntimeError(
                f"the deployed network of {type(self).__name__} differs from its eager call in IEEE float32 by "
                f"{error:.3g} of its output, more than {tolerance:.3g}. The inputs are not finite, or the compiler "
                f"or the {self.precision.value} precision is at fault"
            )

    # ------------------------------------------------------------------------------------------------ caches
    def _set_graph(
        self,
        pairs: Tensor,
        node_count: int,
        group: Tensor,
        free: Tensor,
        node_world: Tensor,
    ) -> None:
        """Build the node graph, the groups and fresh history buffers; called by ``bind`` of the subclass.

        Args:
            pairs: Undirected neighbour pairs, shape [M, 2].
            node_count: Number of nodes N.
            group: Normalisation group of each node, shape [N].
            free: True for a node that the solver moves, shape [N].
            node_world: World of each node, shape [N]; -1 is Newton's global world.
        """
        # Allocated outside inference mode, so that a later step may write the buffers in place in any mode.
        with torch.inference_mode(False):
            self.graph = Graph(pairs, node_count, group, free)
            self.kinematic = ~self.graph.free
            self.node_world = node_world.to(torch.long).clone()
            device = self.graph.group.device
            vector = self.network.vector_size
            self.last_gradient = torch.zeros(node_count, vector, dtype=torch.float32, device=device)
            self.last_update = torch.zeros(node_count, vector, dtype=torch.float32, device=device)
            # start log step scale of each group [G, S]: the history takes it at the start and at every reset
            start = torch.tensor(self.network.initial_log_scale, dtype=torch.float32, device=device)
            self.initial_log_scale = start.expand(self.graph.group_count, -1).clone()
            self.log_scale = self.initial_log_scale.clone()
            # the (gradient, update) pairs before the last pair, newest first; only a network with a window > 1
            window = self.network.history_window
            self.older = (
                torch.zeros(node_count, 2 * vector * (window - 1), dtype=torch.float32, device=device)
                if window > 1
                else None
            )
            self._features = torch.zeros(node_count, self.network.input_size, dtype=torch.float32, device=device)
            self._proposed = torch.zeros_like(self.last_gradient)
            self._new_log_scale = self.log_scale.clone()
        # Warp views of the tensors above: the same memory
        self._device = self.solver.model.device
        self._wp_last_gradient = wp.from_torch(self.last_gradient, requires_grad=False)
        self._wp_last_update = wp.from_torch(self.last_update, requires_grad=False)
        self._wp_older = (
            wp.from_torch(self.older, requires_grad=False)
            if self.older is not None
            else wp.zeros((node_count, 0), dtype=float, device=self._device)
        )
        self._wp_log_scale = wp.from_torch(self.log_scale, requires_grad=False)
        self._wp_initial_log_scale = wp.from_torch(self.initial_log_scale, requires_grad=False)
        self._wp_features = wp.from_torch(self._features, requires_grad=False)
        self._wp_proposed = wp.from_torch(self._proposed, requires_grad=False)
        self._wp_new_log_scale = wp.from_torch(self._new_log_scale, requires_grad=False)
        # arrays that only the kernels use
        graph = self.graph
        self._gradient = wp.zeros((node_count, vector), dtype=float, device=self._device)
        self._group = wp.array(graph.group.cpu().numpy(), dtype=wp.int32, device=self._device)
        self._free = wp.array(graph.free.cpu().numpy(), dtype=wp.bool, device=self._device)
        self._node_world = wp.array(self.node_world.cpu().numpy(), dtype=wp.int32, device=self._device)
        self._group_flag = wp.zeros(graph.group_count, dtype=wp.int32, device=self._device)

    def _launch(self, kernel: wp.Kernel, dim: int, inputs: list[Any], outputs: list[Any]) -> None:
        wp.launch(kernel, dim=dim, inputs=inputs, outputs=outputs, device=self._device)

    # ----------------------------------------------------------------------------------------------- history
    def _apply_history_option(self) -> None:
        """Apply ``history_at_step_start``; called at the first iteration of a step."""
        if self.history_at_step_start in ("clear", "keep_scale"):
            self._clear_stored_vectors()
        if self.history_at_step_start in ("clear", "reset_scale"):
            wp.copy(self._wp_log_scale, self._wp_initial_log_scale)

    def _clear_stored_vectors(self) -> None:
        self._wp_last_gradient.zero_()
        self._wp_last_update.zero_()
        self._wp_older.zero_()

    def _store_history(self, update: wp.array2d[float]) -> None:
        """Store the gradient of this iteration and ``update`` [N, V] in the history; a group with a value that is
        not finite gets the start history. No host read."""
        graph = self.graph
        flag = self._group_flag
        self._launch(OK.start_history_check, graph.group_count, [self._wp_new_log_scale], [flag])
        self._launch(
            OK.flag_history_not_finite,
            graph.node_count,
            [self._gradient, update, self._wp_proposed, self._group],
            [flag],
        )
        self._launch(
            OK.store_history,
            graph.node_count,
            [self._gradient, update, self._group, flag],
            [self._wp_last_gradient, self._wp_last_update, self._wp_older],
        )
        self._launch(
            OK.store_log_scale,
            graph.group_count,
            [self._wp_new_log_scale, self._wp_initial_log_scale, flag],
            [self._wp_log_scale],
        )

    def reset(self, world_mask: wp.array[wp.bool] | None) -> None:
        """Give the groups of the masked worlds their start history."""
        if self.graph is None or self.graph.node_count == 0:
            return
        graph = self.graph
        if world_mask is None or int(world_mask.shape[0]) == 0:
            self._clear_stored_vectors()
            wp.copy(self._wp_log_scale, self._wp_initial_log_scale)
            return
        flag = self._group_flag
        flag.zero_()
        self._launch(OK.flag_groups_of_worlds, graph.node_count, [world_mask, self._node_world, self._group], [flag])
        self._launch(
            OK.reset_history,
            graph.node_count,
            [self._group, flag],
            [self._wp_last_gradient, self._wp_last_update, self._wp_older],
        )
        self._launch(OK.reset_log_scale, graph.group_count, [self._wp_initial_log_scale, flag], [self._wp_log_scale])


def _with_linear_dtype(network: NeIONetwork, dtype: torch.dtype) -> NeIONetwork:
    """Copy ``network`` with the parameters of its linear layers stored in ``dtype``, so that a step casts none."""
    deployed = copy.deepcopy(network)
    for module in deployed.modules():
        if isinstance(module, nn.Linear):
            module.to(dtype)
    return deployed
