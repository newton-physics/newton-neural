# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example NeDO Hanging Cloth: a cloth of 1089 particles held along one edge swings down.

Membrane and bending forces, no contact. `SolverNeDO` runs with the deformable optimizer and the weights of the
package.

Success criteria:
- After 120 frames (2 s) the held particles are where they started.
- The cloth hangs below its held edge and is stretched by less than 10 % of its length.

Runs:
- `python -m newton_neural.examples nedo_cloth_hang`
- `python -m newton_neural.examples nedo_cloth_hang --viewer null --num-frames 120 --test`
"""

import argparse

import newton
import newton.examples
import newton.viewer
import numpy as np
import warp as wp

from newton_neural.examples.nedo_scene import CLOTH, CLOTH_DENSITY, ExampleNeDO, finish, look_at

SIZE = 0.64
"""Edge length of the cloth [m]."""


def build_model() -> newton.Model:
    """A square cloth, horizontal, held along its left edge."""
    builder = newton.ModelBuilder()
    n = 32
    cell = SIZE / n
    builder.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, 1.2),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=n,
        dim_y=n,
        cell_x=cell,
        cell_y=cell,
        mass=CLOTH_DENSITY * cell * cell,
        fix_left=True,
        particle_radius=0.004,
        **CLOTH,
    )
    return finish(builder)


class Example(ExampleNeDO):
    def __init__(self, viewer: newton.viewer.ViewerBase, args: argparse.Namespace) -> None:
        super().__init__(
            viewer,
            args,
            build_model(),
            sim_dt=1.0 / 300.0,
            camera=look_at((1.55, -0.95, 1.2), (0.3, 0.32, 0.85)),
            contact=False,
        )

    def test_final(self) -> None:
        self.require_finite()
        position = self.state_0.particle_q.numpy()
        start = self.model.particle_q.numpy()
        held = self.model.particle_inv_mass.numpy() == 0.0
        moved = float(np.abs(position[held] - start[held]).max())
        # distance from the held edge, the line x = 0 at the start height
        reach = float(np.hypot(position[:, 0], position[:, 2] - 1.2).max())
        lowest = float(position[:, 2].min())
        print(f"After {self.frame} frames the cloth reaches {reach:.3f} m from its held edge, lowest {lowest:.3f} m.")
        self.require(moved == 0.0, f"a held particle moved by {moved} m")
        self.require(lowest < 1.2 - 0.5 * SIZE, f"the lowest particle is at {lowest:.2f} m: the cloth did not swing")
        self.require(reach < 1.1 * SIZE, f"a particle is {reach:.3f} m from the held edge: the cloth is overstretched")


if __name__ == "__main__":
    viewer, args = newton.examples.init(newton.examples.create_parser())
    newton.examples.run(Example(viewer, args), args)
