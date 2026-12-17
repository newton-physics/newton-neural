# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``NeDORigidTraining``: NeDO rigid with weights that train.

The class derives from :class:`newton_neural.nedo.NeDORigid`, the optimizer of the bodies of ``SolverNeDO``:

    NeuralDynamicsOptimizer -> LearnedOptimizer -> NeDORigid -> NeDORigidTraining

It holds the same :class:`~newton_neural.nedo.NeDONetwork` and adds what a training needs: weights that take a
gradient, the proposal of one training iteration (:meth:`NeDORigidTraining.propose`), and the two file layouts of a
training. The proposal calls the forward of the network that ``NeDORigid`` deploys, so a training and a solver run
the same network code. Everything that ``NeDORigid`` does for a solver stays: an instance binds to a ``SolverNeDO``
and steps a Newton model with the weights it has at that moment.

A training configuration is the dictionary that the rigid trainer stores in its files (``config`` of
``weights_*.pt``). ``convert_training_checkpoint`` of newton-neural is the only translation from it to the
settings of ``NeDORigid``; a configuration that ``NeDORigid`` cannot deploy is an error here, before the first
update.
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from newton_neural._src.core import checkpoint as checkpoint_file
from newton_neural._src.nedo import conversion
from newton_neural._src.nedo.learned import WEIGHTS
from newton_neural._src.nedo.network import Graph, NeDONetwork
from newton_neural.nedo import NeDORigid

# name in newton-neural -> (key of the training configuration, value of a file without the key,
# value in newton-neural -> training value)
_TRAINING_NAMES = {
    name: (key, absent, {ours: theirs for theirs, ours in names.items()})
    for name, (key, absent, names) in conversion._RIGID_TRAINING.items()
}
_SCALE_RESPONSE = {ours: theirs for theirs, ours in conversion._RIGID_SCALE_RESPONSE.items()}


class NormalizePackedBackward(torch.autograd.Function):
    """Give every segment of rows a backward signal of unit size, so that the small gradients of late iterations
    do not reduce the training weight of a world. The forward value is unchanged."""

    @staticmethod
    def forward(ctx, value, lengths, row_segment):
        ctx.save_for_backward(lengths, row_segment)
        return value

    @staticmethod
    def backward(ctx, gradient):
        lengths, row_segment = ctx.saved_tensors
        peak = torch.segment_reduce(gradient.abs().amax(-1), "max", lengths=lengths, unsafe=True)
        scaled = gradient / torch.where(peak > 0, peak, 1.0)[row_segment, None]
        norm = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True).sqrt()
        return scaled / torch.where(norm > 0, norm, 1.0)[row_segment, None], None, None


@dataclass
class Topology:
    """What the proposal needs of one batch of training worlds. The worlds are disjoint graphs in one packed list
    of bodies, sorted by world."""

    graph: Graph  # nodes: bodies; groups: the bodies that share one pair of step scales
    lengths: Tensor  # bodies per world [W]
    node_world: Tensor  # world of each body [N]
    groups_per_world: Tensor  # scale groups per world [W]
    group_world: Tensor  # world of each scale group [G]

    @property
    def group(self) -> Tensor:
        """Scale group of each body [N]."""
        return self.graph.group


def training_config(manifest: dict[str, Any]) -> dict[str, Any]:
    """The training configuration of a ``NeDORigid`` checkpoint: the inverse of ``convert_training_checkpoint``."""
    settings, metadata = manifest["settings"], manifest.get("metadata", {})
    config = dict(
        conversion._RIGID_REQUIRED,
        width=settings["width"],
        history_window=settings["history_window"],
        initial_linear_scale=settings["initial_scale"],
        initial_rotational_scale=settings["initial_rotational_scale"],
        scale_carry_ratio=settings["scale_carry_ratio"],
        scale_response=_SCALE_RESPONSE[settings["scale_response"]],
    )
    for name, (key, absent, names) in _TRAINING_NAMES.items():
        config[key] = names[metadata[name]] if name in metadata else absent
    return config


def initial_state(config: dict[str, Any]) -> dict[str, Tensor]:
    """Weights of a new training. The draws follow the order of the original rigid trainer, so one seed gives the
    same start weights in both. The last layer of each head starts at zero: the first proposal is a zero step."""
    network = NeDONetwork(
        6 + 12 * config.get("history_window", 1),
        config["width"],
        6,
        2,
        depth=config["depth"],
        initial_rotational_scale=1.0,
        scale_carry_ratio=1.0,
    )
    nn.init.zeros_(network.direction_head[-1].weight)
    nn.init.zeros_(network.direction_head[-1].bias)
    nn.init.zeros_(network.scale_head[-1].weight)
    log_reciprocal = config.get("scale_response", "original") == "log-reciprocal"
    nn.init.constant_(network.scale_head[-1].bias, 0.0 if log_reciprocal else math.log(3.0))
    return network.state_dict()


class NeDORigidTraining(NeDORigid):
    """NeDO rigid with weights that train.

    Args:
        checkpoint: File in the newton-neural checkpoint format. ``None`` loads the rigid file of the package.
        config: Training configuration of the weights. ``None`` reads it from the manifest of ``checkpoint``.
    """

    def __init__(self, *, checkpoint: str | os.PathLike[str] | None = None, config: dict[str, Any] | None = None):
        path = Path(WEIGHTS / self.packaged_checkpoint if checkpoint is None else checkpoint)
        if config is None:
            config = training_config(checkpoint_file.read(path)[0])
        # the three settings of a training around the network, by their training names
        scope, history, guess = (config.get(key, absent) for key, absent, _ in conversion._RIGID_TRAINING.values())
        deployed = {name: names for name, (_, _, names) in conversion._RIGID_TRAINING.items()}
        super().__init__(
            checkpoint=path,
            scale_by=deployed["scale_by"][scope],
            history_at_step_start=deployed["history_at_step_start"][history],
        )
        self.scale_scope, self.step_history, self.pose_guess = scope, history, guess
        self.training_config = dict(config)
        self.network.train()
        for parameter in self.network.parameters():
            parameter.requires_grad_(True)

    @classmethod
    def from_training(cls, config: dict[str, Any], state: dict[str, Tensor] | None = None) -> NeDORigidTraining:
        """Build from a training configuration and the weights of a training file; ``None`` draws new weights.

        Raises:
            ValueError: If ``NeDORigid`` cannot deploy a network of ``config``.
        """
        if state is None:
            state = initial_state(config)
        # Only new weights draw random numbers: the generator leaves as the original trainer leaves it.
        generator = torch.random.get_rng_state()
        with tempfile.TemporaryDirectory() as folder:
            source, converted = Path(folder) / "training.pt", Path(folder) / "nedo_rigid.pt"
            torch.save({"config": dict(config), "network": state}, source)
            conversion.convert_training_checkpoint(source, converted, "rigid", name="training", training_step=0)
            learned = cls(checkpoint=converted, config=config)
        torch.random.set_rng_state(generator)
        return learned

    # ------------------------------------------------------------------------- what the training solver reads
    @property
    def initial_scale(self) -> float:
        """Start step scale of the translation [m]."""
        return self.network.initial_scale

    @property
    def initial_rotational_scale(self) -> float:
        """Start step scale of the rotation [rad]."""
        return self.network.initial_rotational_scale

    @property
    def scale_carry_ratio(self) -> float:
        return self.network.scale_carry_ratio

    @property
    def history_window(self) -> int:
        return self.network.history_window

    def topology(self, model) -> Topology:
        """Node graph and scale groups of a packed batch of training worlds (a ``RigidModel``)."""
        group = model.world if self.scale_scope == "world" else model.object_ids
        graph = Graph(model.pairs, model.bodies, group, ~model.kinematic)
        if self.scale_scope == "world" and graph.group_count != model.worlds:
            raise ValueError("every training world needs a body")
        group_world = torch.empty(graph.group_count, dtype=torch.long, device=group.device)
        group_world.scatter_(0, graph.group, model.world)
        if bool((group_world[1:] < group_world[:-1]).any()):
            raise ValueError("the scale groups must be sorted by world")
        return Topology(
            graph, model.lengths, model.world, torch.bincount(group_world, minlength=model.worlds), group_world
        )

    def propose(self, features: Tensor, log_scale: Tensor, topology: Topology) -> tuple[Tensor, Tensor]:
        """The proposal of one training iteration: (direction [N, 6] in (-1, 1), new log step scale [G, 2]).

        The values are those of the forward of the deployed network. In the backward pass the direction of each
        world and the scale change of each world have unit size.
        """
        graph = topology.graph
        direction, new_log_scale = self.network(
            features, graph.source, graph.target, graph.inv_degree, graph.group, graph.inv_group_size, log_scale
        )
        direction = NormalizePackedBackward.apply(direction, topology.lengths, topology.node_world)
        new_log_scale = NormalizePackedBackward.apply(new_log_scale, topology.groups_per_world, topology.group_world)
        return direction, new_log_scale

    # ------------------------------------------------------------------------------------------------- files
    def training_state(self) -> dict[str, Any]:
        """``network`` and ``config`` of a training file, in the layout of the original rigid trainer."""
        return {"network": self.network.state_dict(), "config": dict(self.training_config)}

    def export(self, output: str | os.PathLike[str], *, name: str, training_step: int, skipped: int = 0) -> None:
        """Write the weights as a newton-neural checkpoint that ``NeDORigid(checkpoint=output)`` loads."""
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "training.pt"
            torch.save({**self.training_state(), "skipped": int(skipped)}, source)
            conversion.convert_training_checkpoint(source, output, "rigid", name=name, training_step=training_step)
