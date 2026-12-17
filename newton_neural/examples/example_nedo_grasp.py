# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example NeDO Coupled Grasp: a driven gripper lowers, closes on a soft tet cube and lifts it.

The gripper has three driven prismatic joints. Joint drives, friction and two-way contact between bodies and a
soft body act in one step.

Success criteria:
- After 240 frames (4 s) the cube is lifted: its centre is more than 0.1 m above its start height.

Runs:
- `python -m newton_neural.examples nedo_grasp`
- `python -m newton_neural.examples nedo_grasp --viewer null --num-frames 240 --test`
"""

import argparse

import newton
import newton.examples
import newton.viewer
import numpy as np
import warp as wp

from newton_neural.examples.nedo_scene import ExampleNeDO, finish, look_at, shape_cfg, xform


def build_model() -> newton.Model:
    """A soft tet cube on the ground below a gripper: a palm on a vertical drive and two fingers on drives."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=shape_cfg(ke=1.0e4))
    n, cell, young, nu = 5, 0.02, 1.5e5, 0.3
    builder.add_soft_grid(
        pos=wp.vec3(-0.05, -0.05, 0.008),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=n,
        dim_y=n,
        dim_z=n,
        cell_x=cell,
        cell_y=cell,
        cell_z=cell,
        density=300.0,
        k_mu=young / (2 * (1 + nu)),
        k_lambda=young * nu / ((1 + nu) * (1 - 2 * nu)),
        k_damp=0.0,
        particle_radius=0.004,
    )
    palm = builder.add_link(xform=xform(0.0, 0.0, 0.30))
    builder.add_shape_box(palm, hx=0.13, hy=0.03, hz=0.015, cfg=shape_cfg(ke=1.0e4))
    lift = builder.add_joint_prismatic(
        parent=-1,
        child=palm,
        axis=wp.vec3(0.0, 0.0, 1.0),
        parent_xform=xform(0.0, 0.0, 0.30),
        child_xform=xform(0.0, 0.0, 0.0),
        target_pos=0.0,
        target_ke=4.0e3,
        target_kd=40.0,
        limit_lower=-0.3,
        limit_upper=0.5,
    )
    joints = [lift]
    for side in (-1.0, 1.0):
        finger = builder.add_link(xform=xform(side * 0.10, 0.0, 0.20))
        builder.add_shape_box(finger, hx=0.012, hy=0.03, hz=0.085, cfg=shape_cfg(ke=1.0e4, mu=1.0))
        joints.append(
            builder.add_joint_prismatic(
                parent=palm,
                child=finger,
                axis=wp.vec3(1.0, 0.0, 0.0),
                parent_xform=xform(side * 0.10, 0.0, -0.10),
                child_xform=xform(0.0, 0.0, 0.0),
                target_pos=0.0,
                target_ke=3.0e3,
                target_kd=30.0,
                limit_lower=-0.09,
                limit_upper=0.09,
            )
        )
    builder.add_articulation(joints)
    return finish(builder, soft_ke=1.0e4, soft_mu=1.0)


class Example(ExampleNeDO):
    def __init__(self, viewer: newton.viewer.ViewerBase, args: argparse.Namespace) -> None:
        super().__init__(
            viewer,
            args,
            build_model(),
            sim_dt=1.0 / 300.0,
            camera=look_at((0.68, -0.68, 0.45), (0.0, 0.0, 0.17)),
            pipeline_options={"soft_contact_gap": 0.01},
        )

    def drive(self, time: float) -> None:
        # lower, close, lift
        down = -0.135 * min(time / 0.8, 1.0)
        close = 0.042 * min(max((time - 0.9) / 0.7, 0.0), 1.0)
        up = 0.22 * min(max((time - 1.9) / 1.4, 0.0), 1.0)
        self.control.joint_target_q.assign(np.array([down + up, close, -close], dtype=np.float32))

    def test_final(self) -> None:
        self.require_finite()
        lift = float(self.state_0.particle_q.numpy()[:, 2].mean() - self.model.particle_q.numpy()[:, 2].mean())
        print(f"After {self.frame} frames the cube is {lift:.3f} m above its start height.")
        self.require(lift > 0.1, f"the cube is {lift:.3f} m above its start height, less than 0.1 m")


if __name__ == "__main__":
    viewer, args = newton.examples.init(newton.examples.create_parser())
    newton.examples.run(Example(viewer, args), args)
