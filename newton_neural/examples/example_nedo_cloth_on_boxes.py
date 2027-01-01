# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example NeDO Cloth over Free Bodies: a cloth falls over two free boxes and a free ball.

Bodies and particles are solved in the same step, and the contact acts on both sides: the bodies feel the cloth.

Success criteria:
- After 180 frames (3 s) no particle is below the ground by more than 5 mm.
- The two boxes stand on the ground, and the cloth lies over them.

Runs:
- `python -m newton_neural.examples nedo_cloth_on_boxes`
- `python -m newton_neural.examples nedo_cloth_on_boxes --viewer null --num-frames 180 --test`
"""

import argparse

import newton
import newton.examples
import newton.viewer
import warp as wp

from newton_neural.examples.nedo_scene import CLOTH, CLOTH_DENSITY, ExampleNeDO, finish, look_at, shape_cfg, xform


def build_model() -> newton.Model:
    """A square cloth above two free boxes and a free ball on the ground."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=shape_cfg(ke=1.0e4))
    for x, y, h in ((-0.12, -0.05, 0.06), (0.12, 0.06, 0.09)):
        body = builder.add_body(xform=xform(x, y, h + 0.005))
        builder.add_shape_box(body, hx=0.07, hy=0.07, hz=h, cfg=shape_cfg(ke=1.0e4))
    ball = builder.add_body(xform=xform(0.0, 0.0, 0.26))
    builder.add_shape_sphere(ball, radius=0.05, cfg=shape_cfg(ke=1.0e4))
    n, cell = 44, 0.0125
    half = 0.5 * n * cell
    builder.add_cloth_grid(
        pos=wp.vec3(-half, -half, 0.42),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=n,
        dim_y=n,
        cell_x=cell,
        cell_y=cell,
        mass=CLOTH_DENSITY * cell * cell,
        particle_radius=0.003,
        **CLOTH,
    )
    return finish(builder, soft_ke=1.0e3, soft_mu=0.5)


class Example(ExampleNeDO):
    def __init__(self, viewer: newton.viewer.ViewerBase, args: argparse.Namespace) -> None:
        super().__init__(
            viewer,
            args,
            build_model(),
            sim_dt=1.0 / 300.0,
            camera=look_at((0.8, -0.8, 0.55), (0.0, 0.0, 0.12)),
            solver_options={
                "particle_inference_backend": args.particle_inference_backend,
                "particle_enable_self_contact": True,
                "particle_self_contact_detector": args.self_contact_detector,
            },
            pipeline_options={"soft_contact_gap": 0.01},
        )

    def test_final(self) -> None:
        self.require_finite()
        position = self.state_0.particle_q.numpy()
        height = self.state_0.body_q.numpy()[:, 2]
        lowest, highest = float(position[:, 2].min()), float(position[:, 2].max())
        print(f"After {self.frame} frames the cloth spans {lowest:.3f} m to {highest:.3f} m.")
        self.require(lowest > -0.005, f"a particle is at {lowest:.3f} m, below the ground")
        on_ground = abs(height[0] - 0.06) < 0.01 and abs(height[1] - 0.09) < 0.01
        self.require(on_ground, f"a box left the ground: heights {height[:2]}")
        self.require(highest > 0.12, f"the highest particle is at {highest:.3f} m: the cloth is not over the boxes")


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    parser.add_argument("--self-contact-detector", choices=("auto", "bvh", "hash_grid"), default="auto")
    parser.add_argument(
        "--particle-inference-backend",
        choices=("auto", "fused", "torch"),
        default="auto",
        help="Particle inference. Auto uses fusion when supported. Select torch to disable fusion.",
    )
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
