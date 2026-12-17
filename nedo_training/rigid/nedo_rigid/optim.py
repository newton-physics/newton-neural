# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The weight optimizers and the learning-rate schedule of the rigid training."""

import itertools
import math

import torch


def build_optimizers(network, *, rate: float, weight_decay: float) -> dict[str, torch.optim.Optimizer]:
    """Muon for the hidden matrices of ``network`` (a ``NeDONetwork``), AdamW for the last layer of each head, the
    biases and the norms."""
    output_ids = {id(p) for head in (network.direction_head, network.scale_head) for p in head[-1].parameters()}
    matrix, other = [], []
    for parameter in network.parameters():
        (matrix if parameter.ndim == 2 and id(parameter) not in output_ids else other).append(parameter)
    return {
        "adamw": torch.optim.AdamW(other, lr=rate, weight_decay=weight_decay, fused=True),
        "muon": torch.optim.Muon(matrix, lr=rate, weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw"),
    }


def learning_rate(nodes: list[dict], step: int) -> float:
    """Rate at ``step``: between two nodes ``dict(step, rate, interpolation)`` linear or cosine."""
    for left, right in itertools.pairwise(nodes):
        if step <= right["step"]:
            fraction = max(0.0, (step - left["step"]) / (right["step"] - left["step"]))
            if right["interpolation"] == "cosine":
                fraction = 0.5 * (1 - math.cos(math.pi * fraction))
            return left["rate"] + fraction * (right["rate"] - left["rate"])
    return nodes[-1]["rate"]
