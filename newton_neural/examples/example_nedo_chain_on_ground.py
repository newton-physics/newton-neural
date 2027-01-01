# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example NeDO Chain on the Ground: a free chain of six capsules on ball joints falls on the ground and settles.

One articulation with joints, contact and friction. The chain starts as a zig-zag in the air.

Success criteria:
- After 180 frames (3 s) the anchors of every joint are less than 5 mm apart.
- Every capsule lies on the ground and none is inside it.

Runs:
- `python -m newton_neural.examples nedo_chain_on_ground`
- `python -m newton_neural.examples nedo_chain_on_ground --viewer null --num-frames 180 --test`
"""

import argparse
import math

import newton
import newton.examples
import newton.viewer
import warp as wp

from newton_neural.examples.nedo_scene import ExampleNeDO, finish, look_at, shape_cfg, xform

RADIUS = 0.03
"""Radius of a capsule [m]."""


def build_model() -> newton.Model:
    """A free chain of six capsules on ball joints, a zig-zag in the air above the ground."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=shape_cfg())
    half = 0.07
    reach = half + RADIUS  # from the centre of a link to its joint
    joints, prev = [], -1
    start = wp.vec3(-0.42, 0.0, 0.34)
    for i in range(6):
        # the links alternate between two pitch angles and a small yaw
        pitch = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.55 if i % 2 == 0 else -0.55)
        yaw = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.25 * (i - 2.5))
        rotation = wp.mul(yaw, pitch)
        along = wp.quat_rotate(rotation, wp.vec3(reach, 0.0, 0.0))
        link = builder.add_link(xform=wp.transform(start + along, rotation))
        # the length of a capsule is its local Z: turn it to the X of the link
        along_x = wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * math.pi))
        builder.add_shape_capsule(link, xform=along_x, radius=RADIUS, half_height=half, cfg=shape_cfg())
        if prev < 0:
            joints.append(builder.add_joint_free(child=link))
        else:
            joints.append(
                builder.add_joint_ball(
                    parent=prev, child=link, parent_xform=xform(reach, 0.0, 0.0), child_xform=xform(-reach, 0.0, 0.0)
                )
            )
        prev = link
        start = start + along * 2.0
    builder.add_articulation(joints)
    return finish(builder)


class Example(ExampleNeDO):
    def __init__(self, viewer: newton.viewer.ViewerBase, args: argparse.Namespace) -> None:
        super().__init__(
            viewer,
            args,
            build_model(),
            sim_dt=1.0 / 240.0,
            camera=look_at((0.25, -1.25, 0.6), (0.0, 0.05, 0.1)),
        )

    def test_final(self) -> None:
        self.require_finite()
        gap = float(self.joint_gaps().max())
        height = self.state_0.body_q.numpy()[:, 2]
        print(f"After {self.frame} frames the joint anchors are {1000 * gap:.2f} mm apart at most.")
        self.require(gap < 5.0e-3, f"a joint is open by {1000 * gap:.1f} mm, more than 5 mm")
        self.require(float(height.min()) > RADIUS - 0.01, f"a capsule is at {height.min():.3f} m, inside the ground")
        self.require(float(height.max()) < 0.15, f"a capsule is at {height.max():.3f} m, not on the ground")


if __name__ == "__main__":
    viewer, args = newton.examples.init(newton.examples.create_parser())
    newton.examples.run(Example(viewer, args), args)
