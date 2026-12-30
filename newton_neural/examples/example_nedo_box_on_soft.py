# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example NeDO Rigid Box on a Soft Block: a rigid box falls flat on a soft tet block and comes to rest on it.

The box has 0.8 kg and sinks into the block. Two-way contact between a body and a soft body with a Young's modulus
of 50 kPa.

Success criteria:
- After 150 frames (2.5 s) the box rests on the block: its centre is between 0.09 m and 0.14 m.
- The box moves slower than 0.1 m/s.

Runs:
- `python -m newton_neural.examples nedo_box_on_soft`
- `python -m newton_neural.examples nedo_box_on_soft --viewer null --num-frames 150 --test`
"""

import argparse

import newton
import newton.examples
import newton.viewer
import numpy as np
import warp as wp

from newton_neural.examples.nedo_scene import ExampleNeDO, finish, look_at, shape_cfg, xform


def build_model() -> newton.Model:
    """A rigid box above a soft tet block that lies on the ground."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=shape_cfg(ke=1.0e4))
    n, cell, young, nu = 10, 0.02, 5.0e4, 0.3
    builder.add_soft_grid(
        pos=wp.vec3(-0.1, -0.1, 0.008),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=n,
        dim_y=n,
        dim_z=4,
        cell_x=cell,
        cell_y=cell,
        cell_z=cell,
        density=400.0,
        k_mu=young / (2 * (1 + nu)),
        k_lambda=young * nu / ((1 + nu) * (1 - 2 * nu)),
        k_damp=0.0,
        particle_radius=0.004,
    )
    # the box lands flat: its bottom face meets the surface particles of the block
    turn = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.4)
    body = builder.add_body(xform=xform(0.015, -0.01, 0.20, turn))
    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.04, cfg=shape_cfg(ke=1.0e4))
    return finish(builder, soft_ke=1.0e4, soft_mu=0.6)


class Example(ExampleNeDO):
    def __init__(self, viewer: newton.viewer.ViewerBase, args: argparse.Namespace) -> None:
        super().__init__(
            viewer,
            args,
            build_model(),
            sim_dt=1.0 / 300.0,
            camera=look_at((0.62, -0.62, 0.4), (0.0, 0.0, 0.1)),
            pipeline_options={"soft_contact_gap": 0.01},
        )

    def test_final(self) -> None:
        self.require_finite()
        height = float(self.state_0.body_q.numpy()[0, 2])
        speed = float(np.abs(self.state_0.body_qd.numpy()[0, :3]).max())
        print(f"After {self.frame} frames the box is at {height:.3f} m and moves at {speed:.3f} m/s.")
        self.require(0.09 < height < 0.14, f"the box is at {height:.3f} m, not on the block (0.09 m to 0.14 m)")
        self.require(speed < 0.1, f"the box moves at {speed:.2f} m/s, more than 0.1 m/s")


if __name__ == "__main__":
    viewer, args = newton.examples.init(newton.examples.create_parser())
    newton.examples.run(Example(viewer, args), args)
