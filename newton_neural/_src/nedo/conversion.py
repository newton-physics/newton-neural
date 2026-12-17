# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Conversion of a NeDO training file into a newton-neural checkpoint.

The NeDO trainings write their own file layout, ``{"config": ..., "network": state_dict, ...}``. The optimizers of
this package read the checkpoint format of the library only, so a trained network enters the package through
:func:`convert_training_checkpoint`. Every value of the training configuration is checked against the closed list
that the network of this package implements; another value is an error, never a silent fallback.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from ..core import checkpoint as checkpoint_file
from .network import RIGID_WIDTHS, NeDONetwork

_DEFORMABLE_REQUIRED = {
    "width": 96,
    "depth": 1,
    "neighbor_projection": True,
    "node_update_input": "combined",
    "aggregation_layer_norm": True,
    "mlp_layer_norm": True,
    "output_layer_norm": True,
    "scale_layer_norm": True,
    "share_message_passing": False,
    "scale_mode": "global",
    "scale_context_rings": 0,
    "direction_mode": "learned",
    "direction_normalization": "none",
    "message_passing": "mean",
    "use_current_gradient": True,
    "use_history_gradient": True,
    "use_history_update": True,
    "use_pin_feature": False,
    "independent_axes": False,
    "gradient_normalization": "global",
    "history_update_normalization": "scale",
    "node_feature_mode": "optimizer",
    "isotropic_scale": True,
    "equivariance": "local",
    "neighbor_vectors": "none",
}
# initial_scale_unit: a file that was written before the key has "meter"
_DEFORMABLE_OPTIONAL = {"initial_scale_unit": "meter"}
# read on their own: the window and the gradient size set the input size
_DEFORMABLE_IGNORED = {
    "initial_scale",
    "attention_heads",
    "feature_material_ranges",
    "gravity_axis",
    "history_window",
    "use_gradient_magnitude",
}
_RIGID_REQUIRED = {
    "depth": 1,
    "use_pin_feature": False,
    "vector_size": 6,
    "rigid_baseline": True,  # force and torque inputs with one RMS each per object, two step scales
    "scale_split": True,
    "scale_mode": "global",
}
# read on their own: the window sets the input size; the two start scales, the carry ratio and the scale response
# become settings
_RIGID_IGNORED = {
    "history_window",
    "initial_linear_scale",
    "initial_rotational_scale",
    "scale_carry_ratio",
    "scale_response",
}
_RIGID_CARRY_RATIO = 1.0e6  # the value of the training network for a file without the key
# training value -> the name in this package; a file that was written before the key has the first
_RIGID_SCALE_RESPONSE = {"original": "original", "log-reciprocal": "log_reciprocal"}
# What the training did around the network: (key of the training file, value of a file without the key, the
# training value -> the name in this package). The checkpoint stores it as metadata.
_RIGID_TRAINING = {
    "scale_by": ("scale_scope", "world", {"world": "world", "articulation": "articulation"}),
    "history_at_step_start": (
        "step_history",
        "carry",
        {"carry": "carry", "clear": "clear", "keep-scale": "keep_scale", "reset-scale": "reset_scale"},
    ),
    # "mixed": the training drew one of the three starts for each world at each time step
    "initialization": (
        "pose_guess",
        "full",
        {
            "full": "inertia-full",
            "velocity": "inertia-velocity-only",
            "adaptive-gravity": "inertia-adaptive",
            "mixed": "mixed",
        },
    ),
}


def _check_config(config: dict, required: dict, ignored: set, path: Path) -> None:
    """Raise ``ValueError`` when ``config`` holds a key that is not known or a value that is not supported."""
    for key, value in config.items():
        if key in ignored:
            continue
        if key not in required:
            raise ValueError(f"{path}: the network config has the key {key!r}, which NeDO does not know")
        if value != required[key]:
            raise ValueError(f"{path}: network config {key} = {value!r}; NeDO supports only {required[key]!r}")


def convert_training_checkpoint(
    source: str | os.PathLike[str],
    output: str | os.PathLike[str],
    kind: str,
    *,
    name: str,
    training_step: int,
) -> None:
    """Write the network of a NeDO training file as a newton-neural checkpoint.

    Args:
        source: Training file.
        output: Checkpoint file to write.
        kind: ``"rigid"`` for a file of NeDO rigid, ``"deformable"`` for a file of NeDO deformable.
        name: Name of the training run; stored as ``metadata["source"]``.
        training_step: Step of the training at which the file was written.

    Raises:
        ValueError: If the training configuration holds a value that the network of this package does not have.
    """
    source = Path(source)
    saved = torch.load(source, map_location="cpu", weights_only=True)
    if kind == "deformable":
        config = dict(saved["config"]["network"])
        _check_config(config, _DEFORMABLE_REQUIRED | _DEFORMABLE_OPTIONAL, _DEFORMABLE_IGNORED, source)
        if float(saved.get("contact_scale", 1.0)) != 1.0:
            raise ValueError(f"{source}: contact_scale = {saved['contact_scale']}; NeDO needs 1.0")
        window = config.get("history_window", 1)
        if type(window) is not int or window < 1:
            raise ValueError(f"{source}: network config history_window = {window!r}; it must be a positive integer")
        gradient_size = config.get("use_gradient_magnitude", False)
        if type(gradient_size) is not bool:
            raise ValueError(f"{source}: network config use_gradient_magnitude = {gradient_size!r}; it must be a bool")
        network = NeDONetwork(
            3 + 6 * window + int(gradient_size),
            96,
            3,
            1,
            depth=1,
            initial_scale=float(config["initial_scale"]),
            history_window=window,
        )
        model = "NeDODeformable"
        metadata = {"initialization": "inertia-velocity-only"}
    elif kind == "rigid":
        config = dict(saved["config"])
        metadata = {}
        for name_here, (key, absent, names) in _RIGID_TRAINING.items():
            value = config.pop(key, absent)
            if value not in names:
                raise ValueError(f"{source}: network config {key} = {value!r}; NeDO supports {tuple(names)}")
            metadata[name_here] = names[value]
        width = config.pop("width", None)
        if type(width) is not int or width not in RIGID_WIDTHS:
            raise ValueError(f"{source}: network config width = {width!r}. NeDO rigid supports {RIGID_WIDTHS}")
        missing = sorted(set(_RIGID_REQUIRED) - set(config))
        if missing:
            raise ValueError(f"{source}: the network config lacks {missing}; it is not a file of NeDO rigid")
        _check_config(config, _RIGID_REQUIRED, _RIGID_IGNORED, source)
        window = config.get("history_window", 1)
        if type(window) is not int or window < 1:
            raise ValueError(f"{source}: network config history_window = {window!r}; it must be a positive integer")
        response = config.get("scale_response", "original")
        if response not in _RIGID_SCALE_RESPONSE:
            raise ValueError(
                f"{source}: network config scale_response = {response!r}; NeDO supports {tuple(_RIGID_SCALE_RESPONSE)}"
            )
        network = NeDONetwork(
            6 + 12 * window,
            width,
            6,
            2,
            depth=1,
            initial_scale=float(config["initial_linear_scale"]),
            history_window=window,
            initial_rotational_scale=float(config["initial_rotational_scale"]),
            scale_carry_ratio=float(config.get("scale_carry_ratio", _RIGID_CARRY_RATIO)),
            scale_response=_RIGID_SCALE_RESPONSE[response],
        )
        model = "NeDORigid"
        if "skipped" in saved:  # training steps that made no weight update
            metadata["skipped_training_steps"] = int(saved["skipped"])
    else:
        raise ValueError(f"kind must be 'rigid' or 'deformable', got {kind!r}")
    network.load_state_dict(saved["network"], strict=True)
    manifest = {
        "model": model,
        "settings": network.settings(),
        "metadata": {"source": name, "training_step": int(training_step), **metadata},
    }
    checkpoint_file.write(output, manifest, network.state_dict())
