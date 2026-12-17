# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example NeDO Tet Blocks: two tet blocks of 343 particles each fall on the ground, a soft one and a stiff one.

The soft block has a Young's modulus of 30 kPa, the stiff one 600 kPa. Each block is one deformable object of
Newton and so one normalisation group of the deformable optimizer.

Success criteria:
- After 300 frames (5 s) no particle is below the ground by more than 5 mm.
- Both blocks lie on the ground and move slower than 0.2 m/s. The stiff block tumbles for up to 3 s first, and the
  time at which it lands differs from run to run.

Runs:
- `python -m newton_neural.examples nedo_tet_drop`
- `python -m newton_neural.examples nedo_tet_drop --viewer null --num-frames 300 --test`
"""

import argparse

import newton
import newton.examples
import newton.viewer
import numpy as np
import warp as wp

from newton_neural.examples.nedo_scene import ExampleNeDO, finish, look_at, shape_cfg


def build_model() -> newton.Model:
    """Two tilted tet blocks of different stiffness above the ground."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=shape_cfg(ke=1.0e4))
    n, cell = 6, 0.025
    half = wp.vec3(0.5 * n * cell)
    for k, (x, young) in enumerate(((-0.2, 3.0e4), (0.2, 6.0e5))):
        nu = 0.3
        tilt = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 0.4, 0.0)), 0.5 + 0.3 * k)
        corner = wp.vec3(x, 0.0, 0.3) - wp.quat_rotate(tilt, half)  # the grid turns about its corner
        builder.add_soft_grid(
            pos=corner,
            rot=tilt,
            vel=wp.vec3(0.0),
            dim_x=n,
            dim_y=n,
            dim_z=n,
            cell_x=cell,
            cell_y=cell,
            cell_z=cell,
            density=600.0,
            k_mu=young / (2 * (1 + nu)),
            k_lambda=young * nu / ((1 + nu) * (1 - 2 * nu)),
            k_damp=0.0,
            particle_radius=0.004,
        )
    return finish(builder, soft_ke=1.0e4, soft_mu=0.6)


class Example(ExampleNeDO):
    def __init__(self, viewer: newton.viewer.ViewerBase, args: argparse.Namespace) -> None:
        super().__init__(
            viewer,
            args,
            build_model(),
            sim_dt=1.0 / 300.0,
            camera=look_at((0.0, -1.05, 0.45), (0.0, 0.0, 0.12)),
            pipeline_options={"soft_contact_gap": 0.01},
        )

    def test_final(self) -> None:
        self.require_finite()
        position = self.state_0.particle_q.numpy()
        speed = float(np.linalg.norm(self.state_0.particle_qd.numpy(), axis=1).max())
        lowest, highest = float(position[:, 2].min()), float(position[:, 2].max())
        print(f"After {self.frame} frames the blocks span {lowest:.3f} m to {highest:.3f} m, fastest {speed:.3f} m/s.")
        self.require(lowest > -0.005, f"a particle is at {lowest:.3f} m, below the ground")
        self.require(highest < 0.25, f"a particle is at {highest:.3f} m: a block is not on the ground")
        self.require(speed < 0.2, f"a particle moves at {speed:.2f} m/s, more than 0.2 m/s")


if __name__ == "__main__":
    viewer, args = newton.examples.init(newton.examples.create_parser())
    newton.examples.run(Example(viewer, args), args)
