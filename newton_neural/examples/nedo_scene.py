# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""What the NeDO examples share: the materials of their scenes and the loop that steps a scene with ``SolverNeDO``.

Each example builds one Newton model and derives its ``Example`` from :class:`ExampleNeDO`. The base class owns the
solver, the two states and the frame loop. On a CUDA device it records one frame into a CUDA graph and replays it,
which is how a caller captures a NeDO step. The shapes of these scenes have a margin of 2.5 mm; that is geometry of
the scenes, not a requirement of the solver.
"""

import argparse
import math
from typing import Any

import newton
import newton.viewer
import numpy as np
import warp as wp

from newton_neural.nedo import SolverNeDO

MARGIN = 0.0025
"""Shape margin [m] of the NeDO example scenes."""

CLOTH = {"tri_ke": 10.0, "tri_ka": 20.0, "tri_kd": 0.0, "edge_ke": 1.0e-3, "edge_kd": 0.0}
"""Cloth material of the NeDO example scenes, the material of the training."""

CLOTH_DENSITY = 0.2
"""Area density of the cloth [kg/m^2]."""

FRAME_DT = 1.0 / 60.0
"""Duration of one rendered frame [s]."""


def shape_cfg(ke: float = 3.0e4, kd: float = 0.0, mu: float = 0.6) -> newton.ModelBuilder.ShapeConfig:
    """Shape material with contact stiffness ``ke`` [N/m], damping ``kd`` [N s/m] and friction ``mu``."""
    cfg = newton.ModelBuilder.ShapeConfig()
    cfg.ke, cfg.kd, cfg.mu, cfg.margin = ke, kd, mu, MARGIN
    return cfg


def xform(x: float, y: float, z: float, rotation: wp.quat | None = None) -> wp.transform:
    """Transform at ``(x, y, z)`` [m] with ``rotation`` (identity if ``None``)."""
    return wp.transform(wp.vec3(x, y, z), wp.quat_identity() if rotation is None else rotation)


def finish(builder: newton.ModelBuilder, soft_ke: float = 1.0e3, soft_mu: float = 0.6) -> newton.Model:
    """Colour and finalize ``builder``; set the particle contact stiffness [N/m] and friction of the model."""
    builder.color()
    model = builder.finalize()
    model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = soft_ke, 0.0, soft_mu
    return model


def look_at(position: tuple[float, float, float], target: tuple[float, float, float]) -> tuple[wp.vec3, float, float]:
    """Camera position, pitch [deg] and yaw [deg] that look from ``position`` at ``target``."""
    d = np.asarray(target, dtype=float) - np.asarray(position, dtype=float)
    yaw = math.degrees(math.atan2(d[1], d[0]))
    pitch = math.degrees(math.asin(d[2] / np.linalg.norm(d)))
    return wp.vec3(*position), pitch, yaw


class ExampleNeDO:
    """Steps one model with :class:`~newton_neural.nedo.SolverNeDO` at 60 frames per second.

    Args:
        viewer: Viewer of the example.
        args: Parsed arguments of the example.
        model: The coloured model of the scene.
        sim_dt: Time step of the solver [s]; a frame takes a whole number of steps.
        camera: Camera position, pitch [deg] and yaw [deg].
        contact: False for a scene without contact: the solver then gets no collision pipeline.
        solver_options: Further arguments of ``SolverNeDO``.
        pipeline_options: Arguments of ``newton.CollisionPipeline``.
    """

    def __init__(
        self,
        viewer: newton.viewer.ViewerBase,
        args: argparse.Namespace,
        model: newton.Model,
        *,
        sim_dt: float,
        camera: tuple[wp.vec3, float, float],
        contact: bool = True,
        solver_options: dict[str, Any] | None = None,
        pipeline_options: dict[str, Any] | None = None,
    ) -> None:
        self.viewer = viewer
        self.model = model
        self.substeps = max(round(FRAME_DT / sim_dt), 1)
        self.sim_dt = FRAME_DT / self.substeps
        self.sim_time = 0.0
        self.frame = 0

        # The solver owns the collision pipeline, so a step detects its contacts itself.
        pipeline = newton.CollisionPipeline(model, **(pipeline_options or {})) if contact else None
        self.solver = SolverNeDO(model, collision_pipeline=pipeline, **(solver_options or {}))
        self.state_0 = model.state()
        self.state_1 = model.state()
        # The states hold the body poses as the scene authored them; no forward kinematics, which would replace a
        # start pose that the scene gave its links by the pose of the default joint coordinates.
        self.control = model.control()

        self.viewer.set_model(model)
        position, pitch, yaw = camera
        self.viewer.set_camera(pos=position, pitch=pitch, yaw=yaw)

        # The caller captures: one frame outside the capture, because the first step compiles and allocates, then
        # one recorded frame that every later frame replays.
        self.graph = None
        if model.device.is_cuda:
            self.drive(self.sim_time)
            self.simulate()
            self.sim_time += FRAME_DT
            self.frame += 1
            with wp.ScopedCapture(device=model.device) as capture:
                self.simulate()
            self.graph = capture.graph

    def drive(self, time: float) -> None:
        """Write the joint targets of ``time`` [s] into ``self.control``; a scene with drives overrides this."""

    def simulate(self) -> None:
        """Advance the scene by one frame. The result is in ``self.state_0``."""
        for _ in range(self.substeps):
            self.state_0.clear_forces()
            self.solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0
        if self.substeps % 2:
            # An odd number of swaps: copy the result back, so that a recorded frame ends in the arrays it began in.
            self.state_1.assign(self.state_0)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self) -> None:
        self.drive(self.sim_time)
        if self.graph is None:
            self.simulate()
        else:
            wp.capture_launch(self.graph)
        self.sim_time += FRAME_DT
        self.frame += 1

    def render(self) -> None:
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    # ---------------------------------------------------------------------------------- checks for test_final
    def require_finite(self) -> None:
        """Raise ``ValueError`` when a pose, a position or a velocity of the final state is not finite."""
        for name in ("body_q", "body_qd", "particle_q", "particle_qd"):
            value = getattr(self.state_0, name)
            if value is not None and value.shape[0] and not np.isfinite(value.numpy()).all():
                raise ValueError(f"{name} holds a value that is not finite after {self.frame} frames")

    def require(self, condition: bool, message: str) -> None:
        """Raise ``ValueError`` with ``message`` when ``condition`` does not hold."""
        if not condition:
            raise ValueError(f"after {self.frame} frames {message}")

    def joint_gaps(self) -> np.ndarray:
        """Distance [m] between the parent anchor and the child anchor of each joint between two bodies."""
        model = self.model
        body_q = self.state_0.body_q.numpy()
        parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
        X_p, X_c = model.joint_X_p.numpy(), model.joint_X_c.numpy()
        gaps = []
        for joint in range(model.joint_count):
            if parent[joint] < 0 or child[joint] < 0:
                continue
            anchors = []
            for body, local in ((parent[joint], X_p[joint]), (child[joint], X_c[joint])):
                pose = wp.transform(*body_q[body])
                anchors.append(np.array(wp.transform_point(pose, wp.vec3(*local[:3]))))
            gaps.append(np.linalg.norm(anchors[0] - anchors[1]))
        return np.array(gaps)
