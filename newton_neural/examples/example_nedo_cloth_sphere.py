# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example NeDO Cloth on a Sphere: a cloth of 2401 particles falls on a fixed sphere and drapes over it.

Body-particle contact and self-contact of the cloth.

Success criteria:
- After 180 frames (3 s) no particle is inside the sphere or below the ground by more than 5 mm.
- The middle of the cloth lies on top of the sphere.

Runs:
- `python -m newton_neural.examples nedo_cloth_sphere`
- `python -m newton_neural.examples nedo_cloth_sphere --viewer null --num-frames 180 --test`
"""

import argparse

import newton
import newton.examples
import newton.viewer
import numpy as np
import warp as wp

from newton_neural.examples.nedo_scene import CLOTH, CLOTH_DENSITY, ExampleNeDO, finish, look_at, shape_cfg, xform

SPHERE = (0.0, 0.0, 0.22)
"""Centre of the sphere [m]."""

RADIUS = 0.18
"""Radius of the sphere [m]."""


def build_model() -> newton.Model:
    """A square cloth above a fixed sphere on the ground."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=shape_cfg(ke=1.0e3))
    builder.add_shape_sphere(-1, xform=xform(*SPHERE), radius=RADIUS, cfg=shape_cfg(ke=1.0e3))
    n, cell = 48, 0.0125
    half = 0.5 * n * cell
    builder.add_cloth_grid(
        pos=wp.vec3(-half, -half, 0.50),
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
            camera=look_at((0.66, -0.66, 0.52), (0.0, 0.0, 0.17)),
            solver_options={
                "particle_enable_self_contact": True,
                "particle_self_contact_margin": 0.005,
                "particle_self_contact_gap": 0.005,
            },
            pipeline_options={"soft_contact_gap": 0.01},
        )

    def test_final(self) -> None:
        self.require_finite()
        position = self.state_0.particle_q.numpy()
        distance = float(np.linalg.norm(position - np.array(SPHERE), axis=1).min())
        lowest = float(position[:, 2].min())
        middle = float(position[len(position) // 2, 2])
        print(f"After {self.frame} frames the cloth is {distance:.3f} m from the centre of the sphere at least.")
        self.require(distance > RADIUS - 0.005, f"a particle is {distance:.3f} m from the sphere centre, inside it")
        self.require(lowest > -0.005, f"a particle is at {lowest:.3f} m, below the ground")
        top = SPHERE[2] + RADIUS
        self.require(middle > top - 0.005, f"the middle of the cloth is at {middle:.3f} m, not on the sphere")


if __name__ == "__main__":
    viewer, args = newton.examples.init(newton.examples.create_parser())
    newton.examples.run(Example(viewer, args), args)
