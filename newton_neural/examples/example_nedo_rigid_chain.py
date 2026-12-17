# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example NeDO Rigid Chain: six links on revolute joints swing down from the horizontal.

The joints have alternating axes, so the chain leaves its start plane. There is no contact. `SolverNeDO` runs
with its defaults: the rigid optimizer with the weights of the package and 10 iterations per step.

Success criteria:
- After 120 frames (2 s) the anchors of every joint are less than 5 mm apart.
- The last link hangs below the pivot of the chain.

Runs:
- `python -m newton_neural.examples nedo_rigid_chain`
- `python -m newton_neural.examples nedo_rigid_chain --viewer null --num-frames 120 --test`
"""

import argparse

import newton
import newton.examples
import newton.viewer
import warp as wp

from newton_neural.examples.nedo_scene import ExampleNeDO, finish, look_at, shape_cfg, xform


def build_model() -> newton.Model:
    """Six links on revolute joints with alternating axes, held at one end, released from the horizontal."""
    builder = newton.ModelBuilder()
    hx, hy = 0.10, 0.025
    joints, prev = [], -1
    for i in range(6):
        link = builder.add_link(xform=xform(hx + 2 * hx * i, 0.0, 1.6))
        builder.add_shape_box(link, hx=hx, hy=hy, hz=hy, cfg=shape_cfg())
        axis = wp.vec3(0.0, 1.0, 0.0) if i % 2 == 0 else wp.vec3(0.0, 0.7071, 0.7071)
        parent_xform = xform(0.0, 0.0, 1.6) if prev < 0 else xform(hx, 0.0, 0.0)
        joints.append(
            builder.add_joint_revolute(
                parent=prev, child=link, axis=axis, parent_xform=parent_xform, child_xform=xform(-hx, 0.0, 0.0)
            )
        )
        prev = link
    builder.add_articulation(joints)
    return finish(builder)


class Example(ExampleNeDO):
    def __init__(self, viewer: newton.viewer.ViewerBase, args: argparse.Namespace) -> None:
        super().__init__(
            viewer,
            args,
            build_model(),
            sim_dt=1.0 / 240.0,
            camera=look_at((1.1, -2.9, 1.25), (0.3, 0.0, 1.0)),
            contact=False,
        )

    def test_final(self) -> None:
        self.require_finite()
        gap = float(self.joint_gaps().max())
        height = float(self.state_0.body_q.numpy()[-1, 2])
        print(f"After {self.frame} frames the joint anchors are {1000 * gap:.2f} mm apart at most.")
        self.require(gap < 5.0e-3, f"a joint is open by {1000 * gap:.1f} mm, more than 5 mm")
        self.require(height < 1.6, f"the last link is at {height:.2f} m, not below the pivot at 1.6 m")


if __name__ == "__main__":
    viewer, args = newton.examples.init(newton.examples.create_parser())
    newton.examples.run(Example(viewer, args), args)
