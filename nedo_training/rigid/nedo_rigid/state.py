# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""History of the learned optimizer between two iterations of a rigid training world batch."""

from dataclasses import dataclass

import torch


@dataclass
class History:
    """Body-frame vectors of the last iterations and the log step scales of each scale group."""

    last_gradient: torch.Tensor  # [N, 6]
    last_update: torch.Tensor  # [N, 6]: the direction of the network, before the step scale
    log_scale: torch.Tensor  # [G, 2]: translation [m], rotation [rad]
    # Only with history_window K > 1: the K - 1 (gradient, update) pairs before the last pair, newest first,
    # as [N, 12 (K - 1)].
    older: torch.Tensor | None = None

    def shifted(self) -> torch.Tensor | None:
        """`older` of the history that follows this one: the last pair moves in, the oldest pair drops out."""
        if self.older is None:
            return None
        width = self.older.shape[-1]
        return torch.cat((self.last_gradient, self.last_update, self.older), -1)[..., :width]

    def tensors(self, prefix: str = "") -> dict[str, torch.Tensor]:
        """The tensors of the history by name, without `older` when the window is one pair."""
        return {prefix + name: value for name, value in vars(self).items() if value is not None}

    @classmethod
    def from_tensors(cls, tensors: dict[str, torch.Tensor], prefix: str = "") -> "History":
        return cls(*(tensors.get(prefix + name) for name in ("last_gradient", "last_update", "log_scale", "older")))
