# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``SolverNeDO``: the Newton solver of the Neural Dynamics Optimizer.

The step is the step of ``SolverVBD``: detection, ``_initialize_rigid_bodies``, ``_initialize_particles``,
``iterations`` times the two solve methods, the contact force export, ``_finalize_rigid_bodies``,
``_finalize_particles``. The schedule, truncation, forward step and velocity update come from
``SolverVBD``. The caller can select spatial hashing for particle self-contact at construction.

``SolverVBD`` solves one block per node, Gauss-Seidel by colour. ``SolverNeDO`` evaluates the forces of all
bodies and particles once (``_evaluate_forces``), lets the two optimizers compute their updates from those
forces, and applies both.

Nothing is added to ``Model`` or ``State``. The optimizer histories live on the optimizers.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import newton
import numpy as np
import torch
import warp as wp
from newton import JointType
from newton.solvers import SolverBase, SolverVBD

from ..core.graph import GraphedWork
from ..core.precision import Precision
from ..nedo import kernels as K
from ..nedo import vbd_access
from ..nedo.collision import GridDetector
from ..nedo.deformable import NeDODeformable
from ..nedo.optimizer import NeDOStateData, NeuralDynamicsOptimizer
from ..nedo.rigid import NeDORigid

INITIALIZATION = ("inertia-adaptive", "inertia-full", "inertia-velocity-only")
"""Values of ``initialization``; the first is the default."""

CONTACT_PENALTY = {"cubic": K.CONTACT_PENALTY_CUBIC, "quadratic": K.CONTACT_PENALTY_QUADRATIC}
"""Values of ``contact_penalty`` with the constant that the kernels take."""

BODY_ADAPTIVE_SCALE_START = 1.0
"""Adaptive scale of a body that has no last step: the full gravity, as in the training of NeDO rigid."""


class SolverNeDO(SolverVBD):
    """Implicit solver for rigid bodies and particles whose iteration is a learned optimizer.

    The caller captures :meth:`step` into a CUDA graph with ``wp.ScopedCapture``, as for every Newton solver, after
    one step outside the capture: the first step compiles and allocates. From the second call on the step reads
    nothing back to the host and allocates nothing. A capture on the CPU raises an error, because it would record
    the Warp launches only.

    The joints are the joints of ``SolverVBD`` and the distance joint (:attr:`newton.JointType.DISTANCE`), which
    ``SolverVBD`` does not have: a spring of stiffness ``rigid_joint_linear_ke`` and a damper
    ``rigid_joint_linear_kd`` on the distance of the two anchors beyond the range of the joint.

    Args:
        model: The model to step. It must be coloured (``ModelBuilder.color``), as for ``SolverVBD``.
        iterations: NeDO iterations per step. Each is one force pass and one network pass.
        friction_epsilon: Slip speed below which friction is smoothed [m/s], for every contact kind.
        dat_conservative_bound_relaxation: Scale in (0, 1) of the bound that Divide and Truncate puts on a
            displacement.
        integrate_with_external_rigid_solver: True: another solver moves the bodies, and NeDO moves the particles
            only.
        initialization: Where the iterate starts in a step. ``"inertia-adaptive"``: at ``x + dt v + dt^2 s g``;
            the adaptive scale ``s`` in [0, 1] is the part of gravity that the node followed in the last step. A
            body also takes its external force and torque, and its ``s`` is 1 in the first step and after a reset.
            ``"inertia-full"``: at the inertial target ``x + dt v + dt^2 (g + f / m)``, as ``SolverVBD``.
            ``"inertia-velocity-only"``: at ``x + dt v``, the start that NeDO deformable trained with. NeDO rigid
            trained with all three starts: its training drew one for each world at each time step. The objective
            is the same in all three: its inertial target always includes gravity and the external force.
        contact_penalty: Normal load ``N`` of a contact of a particle (body-particle contact and self-contact)
            with penetration ``p``, stiffness ``k`` and band ``r``. ``"cubic"``: ``N = k p^2 / r``, the law that
            NeDO deformable trained with. ``"quadratic"``: ``N = k p``, the penalty of Newton's solvers.
            Body-body contact always has Newton's quadratic penalty at the margins of the scene, the law that
            NeDO rigid trained with.
        particle_optimizer: Optimizer of the particles. ``None`` builds :class:`NeDODeformable` with the weights
            of the package.
        particle_enable_self_contact: Detect and resolve contact between the triangles and edges of the particles.
        particle_self_contact_detector: Detector for enabled particle self-contact. Choose ``"bvh"`` for the
            default Newton triangle mesh BVH or ``"spatial_hashing"`` for the Triton grid from standalone NeDO
            on CUDA. This setting is fixed at construction. It has no effect on rigid or body-particle contacts.
        particle_self_contact_margin: Distance at which a self-contact pair starts to interact [m]; the band ``r``
            of that contact. ``None`` uses the default of ``SolverVBD``.
        particle_self_contact_gap: Extra distance for detection only [m]; detection queries margin + gap. ``None``
            is zero.
        particle_vertex_contact_buffer_size: Vertex-triangle pairs kept per vertex; more pairs are dropped.
        particle_edge_contact_buffer_size: Edge-edge pairs kept per edge; more pairs are dropped.
        particle_edge_parallel_epsilon: Below this value two edges count as parallel in edge-edge contact.
        particle_topological_contact_filter_threshold: Self-contact pairs closer than this number of mesh rings
            are ignored.
        particle_rest_shape_contact_exclusion_radius: Self-contact pairs closer than this in the rest shape are
            ignored [m].
        particle_external_vertex_contact_filtering_map: Vertex index to the triangles that never touch it.
        particle_external_edge_contact_filtering_map: Edge index to the edges that never touch it.
        rigid_optimizer: Optimizer of the bodies. ``None`` builds :class:`NeDORigid` with the weights of the
            package. NeDO rigid is an experiment: it may change drastically at any time, and its performance is
            not guaranteed.
        rigid_joint_linear_ke: Penalty stiffness of the position constraints of joints [N/m]. ``None`` reads the
            scene value on the model, else 1e5.
        rigid_joint_angular_ke: The same for the rotation constraints of joints [N m/rad].
        rigid_joint_linear_kd: Damping of the position constraints of joints [N s/m]. ``None`` reads the scene
            value on the model, else 0.
        rigid_joint_angular_kd: The same for the rotation constraints of joints [N m s/rad].
        rigid_soft_enable_dat: Truncate the updates of bodies and particles so that a body does not pass through
            cloth.
        collision_pipeline: When given, the solver runs collision detection itself and :meth:`step` takes
            ``contacts=None``.
        collision_frequency: Per contact kind: detect again every n iterations.
        collision_frequency_type: Per contact kind: at which point of the step detection runs.
        precision: Number format of the network products, ``"fp32"``, ``"tf32"``, ``"fp16"`` or ``"bf16"``.
            ``None`` is ``"tf32"``, which is ``"fp32"`` on the CPU.
        compile: Run the networks through ``torch.compile``. ``None`` is True on CUDA and False on the CPU.

    Attributes:
        rigid_optimizer: The optimizer of the bodies, or ``None`` when the solver moves no body.
        particle_optimizer: The optimizer of the particles, or ``None`` when the model has no particle.
        precision: Resolved :class:`~newton_neural.models.Precision`.
        compiled: Whether the networks run through ``torch.compile``.
    """

    def __init__(
        self,
        model: newton.Model,
        *,
        iterations: int = 10,
        friction_epsilon: float = 1.0e-2,
        dat_conservative_bound_relaxation: float = 0.85,
        integrate_with_external_rigid_solver: bool = False,
        initialization: str = "inertia-adaptive",
        contact_penalty: str = "cubic",
        particle_optimizer: NeuralDynamicsOptimizer | None = None,
        particle_enable_self_contact: bool = False,
        particle_self_contact_detector: str = "bvh",
        particle_self_contact_margin: float | None = None,
        particle_self_contact_gap: float | None = None,
        particle_vertex_contact_buffer_size: int = 32,
        particle_edge_contact_buffer_size: int = 64,
        particle_edge_parallel_epsilon: float = 1.0e-5,
        particle_topological_contact_filter_threshold: int = 2,
        particle_rest_shape_contact_exclusion_radius: float = 0.0,
        particle_external_vertex_contact_filtering_map: dict | None = None,
        particle_external_edge_contact_filtering_map: dict | None = None,
        rigid_optimizer: NeuralDynamicsOptimizer | None = None,
        rigid_joint_linear_ke: float | None = None,
        rigid_joint_angular_ke: float | None = None,
        rigid_joint_linear_kd: float | None = None,
        rigid_joint_angular_kd: float | None = None,
        rigid_soft_enable_dat: bool = False,
        collision_pipeline: newton.CollisionPipeline | None = None,
        collision_frequency: Mapping[SolverBase.CollisionSlot, int] | None = None,
        collision_frequency_type: Mapping[SolverBase.CollisionSlot, SolverBase.CollisionFrequencyType] | None = None,
        precision: Precision | str | None = None,
        compile: bool | None = None,
    ) -> None:
        if initialization not in INITIALIZATION:
            raise ValueError(f"initialization must be one of {INITIALIZATION}, got {initialization!r}")
        if contact_penalty not in CONTACT_PENALTY:
            raise ValueError(f"contact_penalty must be one of {tuple(CONTACT_PENALTY)}, got {contact_penalty!r}")
        if particle_self_contact_detector not in ("bvh", "spatial_hashing"):
            raise ValueError(
                "particle_self_contact_detector must be 'bvh' or 'spatial_hashing', "
                f"got {particle_self_contact_detector!r}"
            )
        use_grid = (
            particle_enable_self_contact
            and particle_self_contact_detector == "spatial_hashing"
            and model.particle_count > 0
        )
        if use_grid:
            if not model.device.is_cuda:
                raise ValueError('particle_self_contact_detector="spatial_hashing" requires CUDA. Use "bvh" on CPU.')
            # SolverVBD builds a triangle BVH during setup, even when the grid will handle queries.
            if not model.tri_count:
                raise ValueError('particle_self_contact_detector="spatial_hashing" requires a particle triangle mesh.')
        if int(model.tendon_count) > 0:
            raise NotImplementedError(
                "the model has tendons, and SolverNeDO has no tendon term yet. Step such a model with SolverVBD"
            )
        vbd_access.require_solver_methods()
        self.initialization = initialization
        self.contact_penalty = contact_penalty
        self._contact_penalty = CONTACT_PENALTY[contact_penalty]
        self.precision = Precision("tf32" if precision is None else precision)
        if self.precision is Precision.TF32 and not model.device.is_cuda:
            self.precision = Precision.FP32  # TF32 is CUDA-only
        self.compiled = model.device.is_cuda if compile is None else bool(compile)

        with warnings.catch_warnings():
            # NeDO evaluates the plain penalty objective, which is the legacy branch of the base class with a fixed
            # stiffness and no multipliers. Newton deprecates that branch for users of SolverVBD.
            warnings.filterwarnings(
                "ignore", message="VBD options rigid_compliant_alm=False", category=DeprecationWarning
            )
            super().__init__(
                model,
                iterations=iterations,
                friction_epsilon=friction_epsilon,
                dat_conservative_bound_relaxation=dat_conservative_bound_relaxation,
                integrate_with_external_rigid_solver=integrate_with_external_rigid_solver,
                particle_enable_self_contact=particle_enable_self_contact,
                particle_self_contact_margin=particle_self_contact_margin,
                particle_self_contact_gap=0.0 if particle_self_contact_gap is None else particle_self_contact_gap,
                particle_vertex_contact_buffer_size=particle_vertex_contact_buffer_size,
                particle_edge_contact_buffer_size=particle_edge_contact_buffer_size,
                particle_edge_parallel_epsilon=particle_edge_parallel_epsilon,
                particle_enable_tile_solve=False,
                particle_topological_contact_filter_threshold=particle_topological_contact_filter_threshold,
                particle_rest_shape_contact_exclusion_radius=particle_rest_shape_contact_exclusion_radius,
                particle_external_vertex_contact_filtering_map=particle_external_vertex_contact_filtering_map,
                particle_external_edge_contact_filtering_map=particle_external_edge_contact_filtering_map,
                rigid_compliant_alm=False,
                rigid_contact_history=False,  # NeDO keeps no contact multipliers to warm-start
                rigid_joint_linear_ke=rigid_joint_linear_ke,
                rigid_joint_angular_ke=rigid_joint_angular_ke,
                rigid_joint_linear_kd=rigid_joint_linear_kd,
                rigid_joint_angular_kd=rigid_joint_angular_kd,
                rigid_soft_enable_dat=rigid_soft_enable_dat,
                collision_pipeline=collision_pipeline,
                collision_frequency=collision_frequency,
                collision_frequency_type=collision_frequency_type,
            )
        device = self.device
        body_count = int(model.body_count)
        particle_count = int(model.particle_count)
        has_particles = particle_count > 0
        self._integrate_bodies = body_count > 0 and self._integrates_rigid_bodies
        vbd_access.require_solver_attributes(
            self,
            vbd_access.SOLVER_ATTRIBUTES,
            vbd_access.PARTICLE_ATTRIBUTES if has_particles else (),
            vbd_access.SELF_CONTACT_ATTRIBUTES if has_particles and particle_enable_self_contact else (),
            vbd_access.RIGID_ATTRIBUTES if self._integrate_bodies else (),
            vbd_access.DAT_ATTRIBUTES if self._integrate_bodies and rigid_soft_enable_dat else (),
            vbd_access.ATTACHMENT_ATTRIBUTES if int(model.attachment_particle_body_count) > 0 else (),
        )

        self._particle_self_contact_detector = particle_self_contact_detector
        self._grid_detector = None
        if use_grid:
            self._grid_detector = GridDetector(
                model,
                self.trimesh_collision_info,
                vbd_access.self_contact_filters(self),
                particle_edge_parallel_epsilon,
                # External exclusion maps may remove only one direction of an edge pair.
                directed_edges=bool(particle_external_edge_contact_filtering_map),
            )

        self._first_iteration = True
        self._data = NeDOStateData()

        if self._integrate_bodies:
            # constant inputs of the joint evaluator in its plain penalty form: every row soft, zero multipliers
            rows = int(self.joint_is_hard.shape[0])
            self._joint_is_soft = wp.zeros(max(rows, 1), dtype=wp.int32, device=device)
            self._joint_zero_dof = wp.zeros(max(int(model.joint_dof_count), 1), dtype=float, device=device)
            self._joint_zero_vec = wp.zeros(max(int(model.joint_count), 1), dtype=wp.vec3, device=device)
            # SolverVBD has no term for a distance joint; NeDO evaluates these joints itself
            distance_joints = np.flatnonzero(model.joint_type.numpy() == int(JointType.DISTANCE))
            self._distance_joints = wp.array(distance_joints, dtype=wp.int32, device=device)
            self._body_update = wp.zeros((body_count, 6), dtype=float, device=device)
            self._body_applied = wp.zeros((body_count, 6), dtype=float, device=device)
            self._body_q_before = wp.zeros(body_count, dtype=wp.transform, device=device)
            # pose and velocity at the step start: the start phase of SolverVBD overwrites them in state_in
            self._body_q_start = wp.zeros(body_count, dtype=wp.transform, device=device)
            self._body_qd_start = wp.zeros(body_count, dtype=wp.spatial_vector, device=device)
            # adaptive scale s of each body: written as the last action of a step, read by the start of the next.
            # A body with no last step starts with the full gravity, as in the training of NeDO rigid.
            self._body_adaptive_scale = wp.full(body_count, BODY_ADAPTIVE_SCALE_START, dtype=float, device=device)
        if has_particles:
            self._particle_q_before = wp.zeros(particle_count, dtype=wp.vec3, device=device)
            self._particle_update = wp.zeros(particle_count, dtype=wp.vec3, device=device)
            self._particle_applied = wp.zeros(particle_count, dtype=wp.vec3, device=device)
            self._particle_adaptive_scale = wp.zeros(particle_count, dtype=float, device=device)
        if not self._integrate_bodies:
            # the body side of a soft contact is not written then; the kernel still needs an array
            self._unused_body_forces = wp.zeros(1, dtype=wp.vec3, device=device)
            self._no_body_q = wp.empty(0, dtype=wp.transform, device=device)

        self.rigid_optimizer = self._bind_optimizer(rigid_optimizer, NeDORigid, self._integrate_bodies)
        self.particle_optimizer = self._bind_optimizer(particle_optimizer, NeDODeformable, has_particles)
        # The record path of the helper puts torch on Warp's stream and, inside a capture of the caller, takes
        # torch temporaries from a private memory pool. The solver records no graph of its own.
        self._work = GraphedWork(self._advance, device, use_cuda_graph=False)

    def _init_joint_constraint_layout(self) -> np.ndarray:
        """Count the constraint rows of the joints as ``SolverVBD`` does, with no row for a distance joint.

        ``SolverVBD`` raises on :attr:`newton.JointType.DISTANCE`. NeDO evaluates a distance joint itself
        (``accumulate_distance_joint_force``), so the layout of ``SolverVBD`` gets it as a joint without rows.
        """
        model = self.model
        self.model = vbd_access.ModelWithoutDistanceJoints(model)
        try:
            return super()._init_joint_constraint_layout()
        finally:
            self.model = model

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(rigid_optimizer={self.rigid_optimizer!r}, "
            f"particle_optimizer={self.particle_optimizer!r}, iterations={self.iterations}, "
            f"initialization={self.initialization!r}, contact_penalty={self.contact_penalty!r}, "
            f"particle_self_contact_detector={self.particle_self_contact_detector!r}, "
            f"precision={self.precision.value!r}, compiled={self.compiled})"
        )

    def _bind_optimizer(
        self, optimizer: NeuralDynamicsOptimizer | None, default: type[NeuralDynamicsOptimizer], needed: bool
    ) -> NeuralDynamicsOptimizer | None:
        """Bind ``optimizer``, or a new ``default`` with the weights of the package, to this solver. A side that
        the model does not have gets no optimizer and loads no weights."""
        if not needed:
            return None
        if optimizer is None:
            optimizer = default()
        elif not isinstance(optimizer, NeuralDynamicsOptimizer):
            raise TypeError(
                f"an optimizer of SolverNeDO is a NeuralDynamicsOptimizer or None, got {type(optimizer).__name__}"
            )
        optimizer.bind(self)
        return optimizer

    # ------------------------------------------------------------------------------------------------- Newton
    def step(
        self,
        state_in: newton.State,
        state_out: newton.State,
        control: newton.Control | None,
        contacts: newton.Contacts | None,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
    ) -> None:
        """Advance the model by one time step.

        Args:
            state_in: Input state. The step uses its arrays as the iterate and changes them.
            state_out: Output state.
            control: Controls; ``None`` uses the control arrays of the model.
            contacts: Contacts of ``state_in`` from a collision pipeline; ``None`` when the solver owns the
                pipeline, or to step without body contact.
            dt: Step size [s].
            observables: Optional arrays from :meth:`observables`. With ``CONTACT_F`` the step writes one wrench
                per contact record from the contact load of NeDO at the final iterate.

        Raises:
            RuntimeError: If called inside a capture on the CPU, or inside a CUDA capture before one step outside
                a capture.
        """
        self._work.run(state_in, state_out, control, contacts, dt, observables)

    @torch.inference_mode()  # one mode for every call, so that a compiled network never compiles again
    def _advance(
        self,
        state_in: newton.State,
        state_out: newton.State,
        control: newton.Control | None,
        contacts: newton.Contacts | None,
        dt: float,
        observables: SolverBase.Observables | None,
    ) -> None:
        """The step of ``SolverVBD`` with the phases that this class replaces."""
        self._first_iteration = True
        super().step(state_in, state_out, control, contacts, dt, observables=observables)

    def reset(
        self,
        state: newton.State,
        world_mask: wp.array[wp.bool] | None = None,
        flags: newton.StateFlags | int | None = None,
    ) -> None:
        """Reset as ``SolverVBD.reset``; also give the optimizer histories and the adaptive scales of the selected
        worlds their start values."""
        super().reset(state, world_mask, flags)
        mask = self._normalize_reset_world_mask(world_mask)
        model = self.model
        for optimizer in (self.rigid_optimizer, self.particle_optimizer):
            if optimizer is not None:
                optimizer.reset(mask)
        for scale, world, start_value in (
            (getattr(self, "_body_adaptive_scale", None), model.body_world, BODY_ADAPTIVE_SCALE_START),
            (getattr(self, "_particle_adaptive_scale", None), model.particle_world, 0.0),
        ):
            if scale is None:
                continue
            if mask is None or int(mask.shape[0]) == 0:
                scale.fill_(start_value)
            else:
                wp.launch(
                    K.reset_adaptive_scale,
                    dim=scale.shape[0],
                    inputs=[mask, world, start_value],
                    outputs=[scale],
                    device=self.device,
                )

    def notify_model_changed(self, flags: newton.ModelFlags | int) -> None:
        """Refresh as ``SolverVBD``; then bind the optimizers again, which clears their histories. A capture needs
        one new step outside a capture afterwards."""
        super().notify_model_changed(flags)
        if getattr(self, "_work", None) is None:
            return  # called while the base class is still under construction
        for optimizer in (self.rigid_optimizer, self.particle_optimizer):
            if optimizer is not None:
                optimizer.bind(self)
        self._work = GraphedWork(self._advance, self.device, use_cuda_graph=False)

    # ------------------------------------------------------------------------------------------------- phases
    @property
    def particle_self_contact_detector(self) -> str:
        """The detector selected at construction for particle self-contact."""
        return self._particle_self_contact_detector

    def _collision_detection_penetration_free(
        self, current_state: newton.State, *, reset_reference: bool = True
    ) -> None:
        """Run the selected detector at each self-contact checkpoint of SolverVBD."""
        if self._grid_detector is None:
            super()._collision_detection_penetration_free(current_state, reset_reference=reset_reference)
            return
        if reset_reference:
            self.pos_prev_collision_detection.assign(current_state.particle_q)
            self.particle_displacements.zero_()
        pipeline = self.collision_pipeline
        if pipeline is None:
            radius = self._self_contact_query_radius
            exclusion = self.particle_rest_shape_contact_exclusion_radius
        else:
            radius = pipeline.soft_self_contact_margin + pipeline.soft_self_contact_gap
            exclusion = pipeline.soft_self_contact_rest_shape_exclusion_radius
        self._grid_detector.detect(current_state.particle_q, radius, exclusion)

    def _initialize_rigid_bodies(
        self,
        state_in: newton.State,
        control: newton.Control,
        contacts: newton.Contacts | None,
        dt: float,
        refresh: bool,
    ) -> None:
        """As ``SolverVBD``, which sets the inertial target; then the start of the iterate of ``initialization``."""
        own_start = self._integrate_bodies and self.initialization != "inertia-full"
        if own_start:
            wp.copy(self._body_q_start, state_in.body_q)
            wp.copy(self._body_qd_start, state_in.body_qd)
        super()._initialize_rigid_bodies(state_in, control, contacts, dt, refresh)
        if not own_start:
            return
        model = self.model
        if self.initialization == "inertia-adaptive":
            wp.launch(
                K.set_adaptive_body_start,
                dim=model.body_count,
                inputs=[
                    float(dt),
                    model.gravity,
                    model.body_world,
                    self._body_q_start,
                    self._body_qd_start,
                    model.body_com,
                    model.body_inertia,
                    self.body_inv_mass_effective,
                    self.body_inv_inertia_effective,
                    state_in.body_f,
                    self._body_adaptive_scale,
                ],
                outputs=[state_in.body_q],
                device=self.device,
            )
        else:
            wp.launch(
                K.set_velocity_only_body_start,
                dim=model.body_count,
                inputs=[
                    float(dt),
                    self._body_q_start,
                    self._body_qd_start,
                    model.body_com,
                    model.body_inertia,
                    self.body_inv_mass_effective,
                    self.body_inv_inertia_effective,
                ],
                outputs=[state_in.body_q],
                device=self.device,
            )
        self._rigid_penetration_free_truncation(state_in, contacts)

    def _initialize_particles(
        self, state_in: newton.State, state_out: newton.State, contacts: newton.Contacts | None, dt: float
    ) -> None:
        """As ``SolverVBD``, which sets the inertial target; then the start displacement of ``initialization``."""
        model = self.model
        if model.particle_count == 0 or self.initialization == "inertia-full":
            super()._initialize_particles(state_in, state_out, contacts, dt)
            return
        if not self.rigid_soft_enable_dat and not self.particle_enable_self_contact:
            self.pos_prev_collision_detection.assign(state_in.particle_q)
            self.particle_displacements.zero_()
        wp.launch(
            vbd_access.forward_step,
            dim=model.particle_count,
            inputs=[
                float(dt),
                model.gravity,
                model.particle_world,
                self.particle_q_prev,
                state_in.particle_q,
                state_in.particle_qd,
                model.particle_inv_mass,
                state_in.particle_f,
                model.particle_flags,
            ],
            outputs=[self.inertia, self.particle_displacements],
            device=self.device,
        )
        if self.initialization == "inertia-adaptive":
            wp.launch(
                K.set_adaptive_particle_start,
                dim=model.particle_count,
                inputs=[
                    float(dt),
                    model.gravity,
                    model.particle_world,
                    state_in.particle_qd,
                    model.particle_inv_mass,
                    model.particle_flags,
                    self._particle_adaptive_scale,
                ],
                outputs=[self.particle_displacements],
                device=self.device,
            )
        else:
            wp.launch(
                K.set_velocity_only_particle_start,
                dim=model.particle_count,
                inputs=[float(dt), state_in.particle_qd, model.particle_inv_mass, model.particle_flags],
                outputs=[self.particle_displacements],
                device=self.device,
            )
        self._penetration_free_truncation(state_in, contacts)

    def _begin_iterations(self, state_in: newton.State, contacts: newton.Contacts | None, dt: float) -> None:
        """Build the optimizers' view of this step, after the two initialize phases."""
        data = self._data
        data.dt = float(dt)
        data.contacts = contacts
        if self.particle_optimizer is not None:
            data.particle_q_prev = wp.to_torch(self.particle_q_prev)
            data.particle_inertia = wp.to_torch(self.inertia)
            data.particle_q = wp.to_torch(state_in.particle_q)
            data.particle_forces = wp.to_torch(self.particle_forces)
            self.particle_optimizer.initialize(data)
        if self.rigid_optimizer is not None:
            data.body_q_prev = wp.to_torch(self.body_q_prev)
            data.body_inertia_q = wp.to_torch(self.body_inertia_q)
            data.body_q = wp.to_torch(state_in.body_q)
            data.body_forces = wp.to_torch(self.body_forces)
            data.body_torques = wp.to_torch(self.body_torques)
            self.rigid_optimizer.initialize(data)

    def _solve_rigid_body_iteration(
        self,
        state_in: newton.State,
        state_out: newton.State,
        control: newton.Control,
        contacts: newton.Contacts | None,
        dt: float,
    ) -> None:
        """One force pass on bodies and particles, both optimizer passes from the same iterate, then the body
        update. The particle update follows in :meth:`_solve_particle_iteration`."""
        first = self._first_iteration
        if first:
            self._begin_iterations(state_in, contacts, dt)
            self._first_iteration = False
        self._evaluate_forces(state_in, state_out, control, contacts, dt)

        # The two passes are independent: neither reads the output of the other. The solver never applies a row
        # of a kinematic body or particle, or a row that is not finite.
        model = self.model
        if self.rigid_optimizer is not None:
            body_update = self.rigid_optimizer.iterate(self._data, first)
            wp.launch(
                K.filter_body_update,
                dim=model.body_count,
                inputs=[wp.from_torch(body_update, requires_grad=False), self.body_inv_mass_effective],
                outputs=[self._body_update],
                device=self.device,
            )
        if self.particle_optimizer is not None:
            displacement = self.particle_optimizer.iterate(self._data, first)
            wp.launch(
                K.filter_particle_update,
                dim=model.particle_count,
                inputs=[
                    wp.from_torch(displacement, dtype=wp.vec3, requires_grad=False),
                    model.particle_flags,
                    model.particle_mass,
                ],
                outputs=[self._particle_update],
                device=self.device,
            )

        if self.rigid_optimizer is not None:
            self._apply_rigid_body_update(state_in, contacts)

    def _apply_rigid_body_update(self, state_in: newton.State, contacts: newton.Contacts | None) -> None:
        """Apply the body update to the iterate, truncate it when Divide and Truncate is on, and hand the applied
        update to the optimizer."""
        model = self.model
        wp.copy(self._body_q_before, state_in.body_q)
        wp.launch(
            K.apply_body_update,
            dim=model.body_count,
            inputs=[self._body_update, model.body_com],
            outputs=[state_in.body_q],
            device=self.device,
        )
        applied = self._body_update
        if self.rigid_soft_enable_dat:
            self._rigid_penetration_free_truncation(state_in, contacts)
            wp.launch(
                K.body_pose_change,
                dim=model.body_count,
                inputs=[self._body_q_before, state_in.body_q, model.body_com],
                outputs=[self._body_applied],
                device=self.device,
            )
            wp.launch(
                K.keep_update_without_truncation,
                dim=model.body_count,
                inputs=[self.body_truncation_ts, self._body_update],
                outputs=[self._body_applied],
                device=self.device,
            )
            applied = self._body_applied
        self.rigid_optimizer.commit(wp.to_torch(applied))

    def _solve_particle_iteration(
        self, state_in: newton.State, state_out: newton.State, contacts: newton.Contacts | None, dt: float
    ) -> None:
        """Apply the particle displacement of this iteration through the inherited truncation."""
        model = self.model
        if model.particle_count == 0:
            return
        wp.copy(self._particle_q_before, state_in.particle_q)
        wp.launch(
            K.add_particle_update,
            dim=model.particle_count,
            inputs=[self._particle_update],
            outputs=[self.particle_displacements],
            device=self.device,
        )
        self._penetration_free_truncation(state_in, contacts)  # writes state_in.particle_q
        wp.launch(
            K.particle_position_change,
            dim=model.particle_count,
            inputs=[self._particle_q_before, state_in.particle_q],
            outputs=[self._particle_applied],
            device=self.device,
        )
        self.particle_optimizer.commit(wp.to_torch(self._particle_applied))
        wp.copy(state_out.particle_q, state_in.particle_q)

    def _finalize_rigid_bodies(self, state_in: newton.State, state_out: newton.State, dt: float) -> None:
        """Compute the adaptive scale of the next step, then finalize as ``SolverVBD``.

        The step calls this method before ``_finalize_particles``, so the velocities of the step start still exist:
        ``state_in.particle_qd`` is not written before the finalize phases, and the body velocity was saved before
        the start phase overwrote it.
        """
        if self.initialization == "inertia-adaptive":
            model = self.model
            if self.particle_optimizer is not None:
                wp.launch(
                    K.update_particle_adaptive_scale,
                    dim=model.particle_count,
                    inputs=[
                        float(dt),
                        model.gravity,
                        model.particle_world,
                        self.particle_q_prev,
                        state_in.particle_q,
                        state_in.particle_qd,
                        model.particle_inv_mass,
                        model.particle_flags,
                    ],
                    outputs=[self._particle_adaptive_scale],
                    device=self.device,
                )
            if self._integrate_bodies:
                wp.launch(
                    K.update_body_adaptive_scale,
                    dim=model.body_count,
                    inputs=[
                        float(dt),
                        model.gravity,
                        model.body_world,
                        self.body_q_prev,
                        state_in.body_q,
                        self._body_qd_start,
                        model.body_com,
                        self.body_inv_mass_effective,
                    ],
                    outputs=[self._body_adaptive_scale],
                    device=self.device,
                )
        super()._finalize_rigid_bodies(state_in, state_out, dt)

    # ---------------------------------------------------------------------------------------------- objective
    def _evaluate_forces(
        self,
        state_in: newton.State,
        state_out: newton.State,
        control: newton.Control,
        contacts: newton.Contacts | None,
        dt: float,
    ) -> None:
        """Fill ``particle_forces``, ``body_forces`` and ``body_torques`` with minus the gradient of the objective
        at the iterate. Called once per iteration, at its start. One launch per element kind, atomic adds."""
        model = self.model
        device = self.device
        dt = float(dt)
        if model.particle_count and self.particle_optimizer is not None:
            pos, pos_prev = state_in.particle_q, self.particle_q_prev
            wp.launch(
                K.evaluate_particle_inertia_force,
                dim=model.particle_count,
                inputs=[dt, pos, model.particle_mass, self.inertia, model.particle_flags],
                outputs=[self.particle_forces],
                device=device,
            )
            if model.tri_count:
                wp.launch(
                    K.accumulate_triangle_force,
                    dim=model.tri_count,
                    inputs=[
                        dt,
                        pos,
                        pos_prev,
                        model.tri_indices,
                        model.tri_poses,
                        model.tri_materials,
                        model.tri_areas,
                    ],
                    outputs=[self.particle_forces],
                    device=device,
                )
            if model.edge_count:
                wp.launch(
                    K.accumulate_bending_force,
                    dim=model.edge_count,
                    inputs=[
                        dt,
                        pos,
                        pos_prev,
                        model.edge_indices,
                        model.edge_rest_angle,
                        model.edge_rest_length,
                        model.edge_bending_properties,
                    ],
                    outputs=[self.particle_forces],
                    device=device,
                )
            if model.tet_count:
                wp.launch(
                    K.accumulate_tet_force,
                    dim=model.tet_count,
                    inputs=[dt, pos, pos_prev, model.tet_indices, model.tet_poses, model.tet_materials],
                    outputs=[self.particle_forces],
                    device=device,
                )
            if model.spring_count:
                wp.launch(
                    K.accumulate_spring_force,
                    dim=model.spring_count,
                    inputs=[
                        dt,
                        pos,
                        pos_prev,
                        model.spring_indices,
                        model.spring_rest_length,
                        model.spring_stiffness,
                        model.spring_damping,
                    ],
                    outputs=[self.particle_forces],
                    device=device,
                )

        if self.rigid_optimizer is not None:
            wp.launch(
                K.evaluate_body_inertia_force,
                dim=model.body_count,
                inputs=[
                    dt,
                    state_in.body_q,
                    self.body_inertia_q,
                    model.body_mass,
                    self.body_inv_mass_effective,
                    model.body_inertia,
                    model.body_com,
                ],
                outputs=[self.body_forces, self.body_torques],
                device=device,
            )
            if model.joint_count:
                wp.launch(
                    K.accumulate_joint_force,
                    dim=model.joint_count,
                    inputs=[
                        dt,
                        state_in.body_q,
                        self.body_q_prev,
                        model.body_q,
                        model.body_com,
                        model.joint_type,
                        model.joint_enabled,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        model.joint_axis,
                        self.joint_rod_rest_kb_local,
                        self.joint_rod_rest_twist,
                        model.joint_qd_start,
                        model.joint_target_q_start,
                        self.joint_constraint_start,
                        self.joint_material_k,  # the fixed penalty stiffness of every row
                        self.joint_rho,
                        self.joint_material_k,
                        self.joint_penalty_kd,
                        self.joint_sigma_start,
                        self.joint_C_fric,
                        model.joint_target_ke,
                        model.joint_target_kd,
                        control.joint_target_q,
                        control.joint_target_qd,
                        model.joint_limit_lower,
                        model.joint_limit_upper,
                        model.joint_limit_ke,
                        model.joint_limit_kd,
                        self.joint_drive_limit_support,
                        self._joint_zero_dof,
                        self._joint_zero_vec,
                        self._joint_is_soft,
                        model.joint_dof_dim,
                        self.joint_rest_angle,
                        self.joint_angle_prev,
                    ],
                    outputs=[self.body_forces, self.body_torques],
                    device=device,
                )
            if self._distance_joints.shape[0]:
                wp.launch(
                    K.accumulate_distance_joint_force,
                    dim=self._distance_joints.shape[0],
                    inputs=[
                        dt,
                        state_in.body_q,
                        self.body_q_prev,
                        model.body_com,
                        self._distance_joints,
                        model.joint_enabled,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        model.joint_qd_start,
                        model.joint_limit_lower,
                        model.joint_limit_upper,
                        self.rigid_joint_linear_ke,
                        self.rigid_joint_linear_kd,
                    ],
                    outputs=[self.body_forces, self.body_torques],
                    device=device,
                )

        if model.attachment_particle_body_count and self.particle_optimizer is not None:
            integrate = self.rigid_optimizer is not None
            wp.launch(
                K.accumulate_attachment_force,
                dim=model.attachment_particle_body_count,
                inputs=[
                    dt,
                    state_in.particle_q,
                    self.particle_q_prev,
                    state_in.body_q,
                    self.body_q_prev,
                    model.body_com,
                    model.attachment_particle_body_body,
                    model.attachment_particle_body_particle,
                    model.attachment_particle_body_body_point,
                    model.attachment_particle_body_stiffness,
                    model.attachment_particle_body_damping,
                    model.attachment_particle_body_enabled,
                    self._attachment_particle_body_rho,
                ],
                outputs=[
                    self.particle_forces,
                    self.body_forces if integrate else self._unused_body_forces,
                    self.body_torques if integrate else self._unused_body_forces,
                ],
                device=device,
            )

        self._evaluate_contact_forces(state_in, state_out, contacts, dt)

        if model.particle_count and self.particle_optimizer is not None:
            wp.launch(
                K.mask_kinematic_particle_forces,
                dim=model.particle_count,
                inputs=[model.particle_mass, model.particle_flags],
                outputs=[self.particle_forces],
                device=device,
            )
        if self.rigid_optimizer is not None:
            wp.launch(
                K.mask_kinematic_body_forces,
                dim=model.body_count,
                inputs=[self.body_inv_mass_effective],
                outputs=[self.body_forces, self.body_torques],
                device=device,
            )

    def _soft_contact_bodies(self, state_in: newton.State, state_out: newton.State) -> tuple[Any, Any]:
        """The body poses (iterate, step start) that the particles collide against, as ``SolverVBD`` selects
        them."""
        if self.integrate_with_external_rigid_solver:
            body_q, body_q_prev = state_out.body_q, state_in.body_q
        else:
            body_q = state_in.body_q
            body_q_prev = self.body_q_prev if self.model.body_count > 0 else None
        if body_q is None:
            body_q = self._no_body_q
        if body_q_prev is None:
            body_q_prev = self._no_body_q
        return body_q, body_q_prev

    def _soft_contact_inputs(
        self, state_in: newton.State, state_out: newton.State, contacts: newton.Contacts, dt: float
    ) -> list[Any]:
        """Inputs that the force kernel and the export kernel of the soft contacts share."""
        model = self.model
        body_q, body_q_prev = self._soft_contact_bodies(state_in, state_out)
        return [
            self._contact_penalty,
            float(dt),
            self.friction_epsilon,
            state_in.particle_q,
            self.particle_q_prev,
            model.particle_radius,
            contacts.soft_contact_count,
            vbd_access.make_soft_contact_filter_data(model, contacts, state_in.particle_q, body_q),
            contacts.soft_contact_indices,
            contacts.soft_contact_barycentric,
            contacts.soft_contact_shape,
            contacts.soft_contact_body_pos,
            contacts.soft_contact_body_vel,
            contacts.soft_contact_normal,
            model.soft_contact_ke,
            model.soft_contact_kd,
            model.soft_contact_mu,
            model.shape_material_ke,
            model.shape_material_kd,
            model.shape_material_mu,
            model.shape_margin,
            model.shape_body,
            body_q,
            body_q_prev,
            model.body_com,
        ]

    def _rigid_contact_inputs(self, state_in: newton.State, contacts: newton.Contacts, dt: float) -> list[Any]:
        """Inputs that the force kernel and the export kernel of the rigid contacts share."""
        model = self.model
        return [
            float(dt),
            self.friction_epsilon,
            state_in.body_q,
            self.body_q_prev,
            model.body_com,
            contacts.rigid_contact_count,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            contacts.rigid_contact_point0,
            contacts.rigid_contact_point1,
            contacts.rigid_contact_offset0,
            contacts.rigid_contact_offset1,
            contacts.rigid_contact_normal,
            contacts.rigid_contact_margin0,
            contacts.rigid_contact_margin1,
            model.shape_body,
            model.shape_material_ke,
            model.shape_material_kd,
            model.shape_material_mu,
        ]

    def _evaluate_contact_forces(
        self, state_in: newton.State, state_out: newton.State, contacts: newton.Contacts | None, dt: float
    ) -> None:
        """Add the contact forces: one launch per contact kind, atomic adds on both sides."""
        model = self.model
        device = self.device
        integrate = self.rigid_optimizer is not None
        has_particles = bool(model.particle_count) and self.particle_optimizer is not None
        if contacts is not None and has_particles and model.shape_count and contacts.soft_contact_max:
            wp.launch(
                K.accumulate_body_particle_contact_force,
                dim=contacts.soft_contact_max,
                inputs=[*self._soft_contact_inputs(state_in, state_out, contacts, dt), int(integrate)],
                outputs=[
                    self.particle_forces,
                    self.body_forces if integrate else self._unused_body_forces,
                    self.body_torques if integrate else self._unused_body_forces,
                ],
                device=device,
            )
        if has_particles and self.particle_enable_self_contact:
            wp.launch(
                K.accumulate_self_contact_force,
                dim=self.particle_self_contact_evaluation_kernel_launch_size,
                inputs=[
                    self._contact_penalty,
                    float(dt),
                    state_in.particle_q,
                    self.particle_q_prev,
                    model.tri_indices,
                    model.edge_indices,
                    self.trimesh_collision_info,
                    self.particle_self_contact_margin,
                    model.soft_contact_ke,
                    model.soft_contact_kd,
                    model.soft_contact_mu,
                    self.friction_epsilon,
                    self._self_contact_edge_edge_parallel_epsilon,
                ],
                outputs=[self.particle_forces],
                device=device,
            )
        if contacts is not None and integrate and contacts.rigid_contact_max:
            wp.launch(
                K.accumulate_body_body_contact_force,
                dim=contacts.rigid_contact_max,
                inputs=self._rigid_contact_inputs(state_in, contacts, dt),
                outputs=[self.body_forces, self.body_torques],
                device=device,
            )

    def _export_contact_forces(
        self,
        state_in: newton.State,
        state_out: newton.State,
        contacts: newton.Contacts,
        dt: float,
        contact_f: wp.array[wp.spatial_vector],
    ) -> None:
        """Write one wrench per contact record from the contact load of NeDO at the final iterate.

        The layout, the sign and the reference point are those of ``SolverVBD``: rigid records first, then the
        soft records; a rigid row holds the force on body 0 and a soft row the force on the body of the contacted
        shape, each with its torque about the centre of mass of that body, the world origin for a static shape.
        The step calls this method before the finalize phases, while the poses of the step start still exist.
        """
        model = self.model
        contact_f.zero_()
        if self.rigid_optimizer is not None and contacts.rigid_contact_max:
            wp.launch(
                K.export_body_body_contact_force,
                dim=contacts.rigid_contact_max,
                inputs=self._rigid_contact_inputs(state_in, contacts, dt),
                outputs=[contact_f],
                device=self.device,
            )
        if contacts.soft_contact_max and model.particle_count and self.particle_optimizer is not None:
            wp.launch(
                K.export_body_particle_contact_force,
                dim=contacts.soft_contact_max,
                inputs=self._soft_contact_inputs(state_in, state_out, contacts, dt),
                # slicing makes a view; it allocates nothing, also during a capture
                outputs=[contact_f[contacts.rigid_contact_max :]],
                device=self.device,
            )
