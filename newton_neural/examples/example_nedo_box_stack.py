# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example NeDO Box Stack: five free boxes fall onto each other and come to rest.

Body-body contact with friction. Each box is its own normalisation group of the rigid optimizer.

Success criteria:
- After 180 frames (3 s) the boxes lie in their start order, each above the one below it.
- No box moves faster than 0.1 m/s.

Runs:
- `python -m newton_neural.examples nedo_box_stack`
- `python -m newton_neural.examples nedo_box_stack --viewer null --num-frames 180 --test`
"""

import argparse

import newton
import newton.examples
import newton.viewer
import numpy as np
import warp as wp

from newton_neural.examples.nedo_scene import ExampleNeDO, finish, look_at, shape_cfg, xform


def build_model() -> newton.Model:
    """Five free boxes above each other on the ground, each a little smaller and turned against the one below."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=shape_cfg())
    for i in range(5):
        turn = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.25 * i)
        body = builder.add_body(xform=xform(0.012 * i, -0.008 * i, 0.07 + 0.125 * i, turn))
        builder.add_shape_box(body, hx=0.07 - 0.006 * i, hy=0.07 - 0.006 * i, hz=0.05, cfg=shape_cfg())
    return finish(builder)


class Example(ExampleNeDO):
    def __init__(self, viewer: newton.viewer.ViewerBase, args: argparse.Namespace) -> None:
        super().__init__(
            viewer,
            args,
            build_model(),
            sim_dt=1.0 / 240.0,
            camera=look_at((1.05, -1.05, 0.7), (0.0, 0.0, 0.3)),
        )

    def test_final(self) -> None:
        self.require_finite()
        height = self.state_0.body_q.numpy()[:, 2]
        speed = float(np.abs(self.state_0.body_qd.numpy()[:, :3]).max())
        print(f"After {self.frame} frames the boxes are at {np.round(height, 3)} m, fastest {speed:.3f} m/s.")
        self.require(bool((np.diff(height) > 0.08).all()), f"the boxes are not stacked: heights {height}")
        self.require(height[0] > 0.04, f"the lowest box is at {height[0]:.3f} m, inside the ground")
        self.require(speed < 0.1, f"a box moves at {speed:.2f} m/s, more than 0.1 m/s")


if __name__ == "__main__":
    viewer, args = newton.examples.init(newton.examples.create_parser())
    newton.examples.run(Example(viewer, args), args)
