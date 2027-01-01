# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``SolverNeDO``: the Newton solver of the Neural Dynamics Optimizer.

The solver uses the collision schedules, predictors and velocity updates of ``SolverVBD``.
Particle self-contact refreshes the truncation planes at each iterate unless rigid-soft DAT is active.
Each iteration evaluates forces on one configuration. Both optimizers propose changes before either
side moves. Both commit the changes that remain after truncation.

Nothing is added to ``Model`` or ``State``. The optimizer histories live on the optimizers.
"""

from __future__ import annotations

import importlib.util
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
from ..nedo.collision import HashGridDetector, resolve_detector
from ..nedo.deformable import NeDODeformable
from ..nedo.optimizer import NeDOStateData, NeuralDynamicsOptimizer
from ..nedo.rigid import NeDORigidMaximal

INITIALIZATION = ("inertia-adaptive", "inertia-full", "inertia-velocity-only")
"""Values of ``initialization``; the first is the default."""

CONTACT_PENALTY = {"cubic": K.CONTACT_PENALTY_CUBIC, "quadratic": K.CONTACT_PENALTY_QUADRATIC}
"""Values of ``contact_penalty`` with the constant that the kernels take."""

_SELF_CONTACT_MARGIN = 0.002
_SELF_CONTACT_GAP = 0.003

BODY_ADAPTIVE_SCALE_START = 1.0
"""Adaptive scale of a body that has no last step: the full gravity, as in the training of NeDO rigid."""


class SolverNeDO(SolverVBD):
    """Implicit solver for rigid bodies and particles whose iteration is a learned optimizer.

    The caller captures :meth:`step` into a CUDA graph with ``wp.ScopedCapture``, as for every Newton solver, after
    one step outside the capture: the first step compiles and allocates. From the second call on the step reads
    nothing back to the host and allocates nothing. A capture on the CPU raises an error, because it would record
    the Warp launches only.

    See :class:`newton.solvers.SolverVBD` for the shared parameters. Its constructor checks the color groups
    of particles and internally integrated bodies, so call :meth:`newton.ModelBuilder.color` before finalizing
    the model. NeDO evaluates all nodes together and does not iterate by color.

    NeDO always uses fixed penalty stiffness for rigid joints and contacts. It ignores VBD's
    hard-row and compliant ALM settings, including on Newton 1.9 where VBD always uses ALM.
    No multipliers enter the learned update.

    An explicit ``iterations=0`` skips the optimizers and leaves output particle positions untouched.

    For :attr:`newton.JointType.DISTANCE`, NeDO applies ``rigid_joint_linear_ke`` and ``rigid_joint_linear_kd``
    to the anchor distance outside the joint limits. Each iteration projects supported mimic joints after
    the rigid update, as in Newton 1.8. Optimizers record the motion after projection and truncation.

    Args:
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
        particle_optimizer: Optimizer of the particles. ``None`` builds :class:`NeDODeformable` with the fully local
            G12 weights of the package.
        particle_enable_self_contact: Enable particle self-contact. Defaults to ``False``.
        particle_self_contact_margin: Interaction distance in meters. Defaults to 0.002 (2 mm).
        particle_self_contact_gap: Extra distance in meters for detection only. Defaults to 0.003 (3 mm),
            giving a 5 mm query radius with the default margin. Pass 0.0 to detect only within the margin.
        particle_self_contact_detector: With self-contact enabled, ``"auto"`` uses the Triton hash grid
            for CUDA triangle meshes and Newton's BVH otherwise. Choose ``"bvh"`` to force the BVH or
            ``"hash_grid"`` to require a CUDA triangle mesh. If Triton is missing, both grid paths warn
            and use the BVH. The detector is fixed at construction.
        rigid_optimizer: Optimizer of the bodies. ``None`` builds :class:`NeDORigidMaximal` with the weights of the
            package. NeDO rigid is an experiment: it may change drastically at any time, and its performance is
            not guaranteed.
        precision: Shared network product precision, ``"fp32"``, ``"tf32"``, ``"fp16"`` or ``"bf16"``.
            The per-network options take precedence. On CPU, ``"tf32"`` resolves to ``"fp32"``.
        particle_precision: Override ``precision`` for the particle network only. With neither option set,
            G12 uses ``"fp16"`` on CUDA with Triton and ``"fp32"`` otherwise.
        rigid_precision: Override ``precision`` for the rigid network only. With neither option set,
            the rigid network uses ``"tf32"`` on CUDA with Triton and ``"fp32"`` otherwise.
        particle_inference_backend: Particle inference. ``"auto"`` uses fused Triton inference for supported
            CUDA models and falls back to ``"torch"``. ``"fused"`` requires a supported model and device.
        rigid_inference_backend: Rigid inference. Use ``"auto"`` for fusion when supported, ``"torch"``
            for PyTorch or ``"fused"`` to require fusion.
        compile: Use ``torch.compile`` for the PyTorch parts of each network. The default enables it
            on CUDA when Triton is installed.

    Attributes:
        rigid_optimizer: The optimizer of the bodies, or ``None`` when the solver moves no body.
        particle_optimizer: The optimizer of the particles, or ``None`` when the model has no particle.
        precision: Resolved particle network precision, or rigid precision for a rigid-only model.
        particle_precision: Resolved precision for the particle network.
        rigid_precision: Resolved precision for the rigid network.
        particle_inference_backend: Resolved particle backend, or ``None`` for a custom or absent particle optimizer.
        rigid_inference_backend: Resolved rigid backend, or ``None`` for a custom or absent rigid optimizer.
        compiled: Whether to use ``torch.compile`` for PyTorch inference.
    """

    # Newton 1.9 opts solvers into reduced contacts by default. NeDO has been
    # validated with unreduced body pairs, so retain its existing input contract.
    supports_body_pair_reduced_contacts = False

    def __init__(
        self,
        model: newton.Model,
        *,
        iterations: int | None = None,
        friction_epsilon: float = 1.0e-2,
        dat_conservative_bound_relaxation: float = 0.85,
        integrate_with_external_rigid_solver: bool = False,
        initialization: str = "inertia-adaptive",
        contact_penalty: str = "cubic",
        particle_optimizer: NeuralDynamicsOptimizer | None = None,
        particle_enable_self_contact: bool = False,
        particle_self_contact_detector: str = "auto",
        particle_self_contact_margin: float | None = _SELF_CONTACT_MARGIN,
        particle_self_contact_gap: float | None = _SELF_CONTACT_GAP,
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
        particle_precision: Precision | str | None = None,
        rigid_precision: Precision | str | None = None,
        compile: bool | None = None,
        particle_inference_backend: str = "auto",
        rigid_inference_backend: str = "auto",
    ) -> None:
        if initialization not in INITIALIZATION:
            raise ValueError(f"initialization must be one of {INITIALIZATION}, got {initialization!r}")
        if contact_penalty not in CONTACT_PENALTY:
            raise ValueError(f"contact_penalty must be one of {tuple(CONTACT_PENALTY)}, got {contact_penalty!r}")
        if particle_inference_backend not in ("auto", "torch", "fused"):
            raise ValueError("particle_inference_backend must be one of 'auto', 'torch', 'fused'")
        if rigid_inference_backend not in ("auto", "torch", "fused"):
            raise ValueError("rigid_inference_backend must be one of 'auto', 'torch', 'fused'")
        self._rigid_inference_backend = rigid_inference_backend
        uses_g12 = model.particle_count > 0 and (
            particle_optimizer is None or isinstance(particle_optimizer, NeDODeformable)
        )
        if particle_inference_backend == "fused" and not uses_g12:
            raise ValueError("particle_inference_backend='fused' requires a NeDODeformable particle optimizer")
        self._particle_inference_backend = particle_inference_backend
        detector = resolve_detector(model, particle_enable_self_contact, particle_self_contact_detector)
        if int(model.tendon_count) > 0:
            raise NotImplementedError(
                "the model has tendons, and SolverNeDO has no tendon term yet. Step such a model with SolverVBD"
            )
        # Report incompatible private VBD methods with the Newton version before allocating solver buffers.
        vbd_access.require_solver_methods()
        self.initialization = initialization
        self.contact_penalty = contact_penalty
        self._contact_penalty = CONTACT_PENALTY[contact_penalty]
        # Inductor needs Triton on CUDA. Eager TF32 can exceed the first-step accuracy
        # tolerance, so use the FP32 reference precision when Triton is unavailable.
        cuda_with_triton = model.device.is_cuda and importlib.util.find_spec("triton") is not None
        self.compiled = cuda_with_triton if compile is None else bool(compile)
        shared = Precision(precision) if precision is not None else None

        def resolve_precision(override: Precision | str | None, default: Precision) -> Precision:
            mode = Precision(override) if override is not None else shared or default
            if mode is Precision.TF32 and not model.device.is_cuda:
                return Precision.FP32
            return mode

        rigid_default = Precision.TF32 if cuda_with_triton else Precision.FP32
        particle_default = Precision.FP16 if cuda_with_triton and uses_g12 else rigid_default
        self.particle_precision = resolve_precision(particle_precision, particle_default)
        self.rigid_precision = resolve_precision(rigid_precision, rigid_default)
        # Preserve the single precision attribute for callers that inspect the active network.
        self.precision = self.particle_precision if model.particle_count else self.rigid_precision

        # Always pass both distances. Newton 1.8 treats a margin alone as a legacy query radius.
        if particle_self_contact_margin is None:
            particle_self_contact_margin = _SELF_CONTACT_MARGIN
        if particle_self_contact_gap is None:
            particle_self_contact_gap = _SELF_CONTACT_GAP

        with warnings.catch_warnings():
            # Select the VBD penalty branch where it exists. Newer VBD supplies geometry and
            # predictors while NeDO evaluates the same fixed penalties without ALM state.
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
                particle_self_contact_gap=particle_self_contact_gap,
                particle_vertex_contact_buffer_size=particle_vertex_contact_buffer_size,
                particle_edge_contact_buffer_size=particle_edge_contact_buffer_size,
                particle_edge_parallel_epsilon=particle_edge_parallel_epsilon,
                particle_enable_tile_solve=False,
                particle_topological_contact_filter_threshold=particle_topological_contact_filter_threshold,
                particle_rest_shape_contact_exclusion_radius=particle_rest_shape_contact_exclusion_radius,
                particle_external_vertex_contact_filtering_map=particle_external_vertex_contact_filtering_map,
                particle_external_edge_contact_filtering_map=particle_external_edge_contact_filtering_map,
                **({"rigid_compliant_alm": False} if vbd_access.HAS_VBD_PENALTY else {}),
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
            vbd_access.ATTACHMENT_ATTRIBUTES if int(model.attachment_particle_body_count) > 0 else (),
        )

        self._particle_self_contact_detector = detector
        self._hash_grid_detector = None
        if detector == "hash_grid":
            self._hash_grid_detector = HashGridDetector(
                model,
                self.trimesh_collision_info,
                vbd_access.self_contact_filters(self),
                particle_edge_parallel_epsilon,
            )

        self._data = NeDOStateData()

        if self._integrate_bodies:
            # constant inputs of the joint evaluator in its plain penalty form: every row soft, zero multipliers
            self._joint_is_soft = self._joint_zero_dof = self._joint_zero_vec = None
            if vbd_access.HAS_VBD_PENALTY:
                rows = int(self.joint_material_k.shape[0])
                self._joint_is_soft = wp.zeros(max(rows, 1), dtype=wp.int32, device=device)
                self._joint_zero_dof = wp.zeros(max(int(model.joint_dof_count), 1), dtype=float, device=device)
                self._joint_zero_vec = wp.zeros(max(int(model.joint_count), 1), dtype=wp.vec3, device=device)
            # SolverVBD has no term for a distance joint; NeDO evaluates these joints itself
            distance_joints = np.flatnonzero(model.joint_type.numpy() == int(JointType.DISTANCE))
            self._distance_joints = wp.array(distance_joints, dtype=wp.int32, device=device)
            self._body_update = wp.zeros((body_count, 6), dtype=float, device=device)
            if self._has_joint_mimics:
                # VBD 1.9 uses ALM for mimic joints and no longer allocates projection scratch space.
                self._projection_deltas = getattr(self, "_mimic_body_deltas", None)
                if self._projection_deltas is None:
                    self._projection_deltas = wp.empty(body_count, dtype=wp.spatial_vector, device=device)
            self._measure_body_change = self.rigid_soft_enable_dat or self._has_joint_mimics
            if self._measure_body_change:
                self._body_applied = wp.empty_like(self._body_update)
                self._body_q_before = wp.empty_like(model.body_q)
                self._body_q_proposed = wp.empty_like(model.body_q)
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

        if rigid_inference_backend == "fused" and (
            not self._integrate_bodies
            or (rigid_optimizer is not None and not isinstance(rigid_optimizer, NeDORigidMaximal))
        ):
            raise ValueError("rigid_inference_backend='fused' requires a NeDORigidMaximal optimizer")
        self.rigid_optimizer = self._bind_optimizer(rigid_optimizer, NeDORigidMaximal, self._integrate_bodies)
        self.particle_optimizer = self._bind_optimizer(particle_optimizer, NeDODeformable, has_particles)
        self.rigid_inference_backend = getattr(self.rigid_optimizer, "inference_backend", None)
        self.particle_inference_backend = getattr(self.particle_optimizer, "inference_backend", None)
        # Share the Warp stream and use a private Torch pool during caller capture.
        self._work = GraphedWork(None, device, use_cuda_graph=False)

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
            f"particle_precision={self.particle_precision.value!r}, "
            f"rigid_precision={self.rigid_precision.value!r}, "
            f"rigid_inference_backend={self.rigid_inference_backend!r}, "
            f"compiled={self.compiled}, particle_inference_backend={self.particle_inference_backend!r})"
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
    @torch.inference_mode()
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
        contacts = self._resolve_step_contacts(contacts)
        self.validate_observables(observables, contacts)
        self._require_unreduced_contacts(contacts)
        with self._work.scope():
            self._apply_module_options()
            update_rigid = self._update_rigid_history
            self._update_rigid_history = True
            frequency_type = SolverBase.CollisionFrequencyType
            self._self_contact_mode_this_step, self._self_contact_freq_this_step = self._resolve_self_contact_schedule()
            self._rigid_mode_this_step = frequency_type.NONE
            self._rigid_freq_this_step = 1
            if self.collision_pipeline is not None:
                rigid_slot = SolverBase.CollisionSlot.RIGID
                self._rigid_mode_this_step = self._resolved_collision_frequency_type(rigid_slot)
                self._rigid_freq_this_step = self._collision_frequency[rigid_slot]
            self._validate_dat_collision_schedules()

            if control is None:
                control = self.model.control(clone_variables=False)
            if vbd_access.PARTICLE_PROLOGUE:
                # Newton 1.9 saves the old positions and sets kinematic targets before collision detection.
                self._apply_particle_kinematic_prologue(state_in, control)
            if self._pre_initialization_detection(state_in, dt):
                update_rigid = True
            self._initialize_rigid_bodies(state_in, control, contacts, dt, update_rigid)
            self._initialize_particles(state_in, state_out, contacts, dt)
            if self.model.attachment_particle_body_count:
                # The hard attachment penalty stays fixed for the step. No dual updates.
                self._initialize_particle_body_attachments(state_in, dt)

            rigid_due, soft_due = self._collision_detection_due((frequency_type.PRE_POST_INIT,))
            self._mid_step_detection(
                state_in,
                state_out,
                contacts,
                dt,
                rigid_due=rigid_due,
                soft_due=soft_due,
                preserve_history=self.rigid_contact_history,
            )
            for iter_num in range(self.iterations):
                rigid_due = self.collision_pipeline is not None and self._rigid_collision_is_due(iter_num)
                soft_due = self.particle_enable_self_contact and self._self_contact_is_due(iter_num)
                self._mid_step_detection(
                    state_in, state_out, contacts, dt, rigid_due=rigid_due, soft_due=soft_due, preserve_history=True
                )
                first = iter_num == 0
                if first:
                    self._begin_iterations(state_in, contacts, dt)
                self._evaluate_forces(state_in, state_out, control, contacts, dt)
                self._propose_updates(first)
                self._apply_updates(state_in, contacts, dt)
                if self.rigid_optimizer is not None:
                    applied = self._body_applied if self._measure_body_change else self._body_update
                    self.rigid_optimizer.commit(wp.to_torch(applied))
                if self.particle_optimizer is not None:
                    self.particle_optimizer.commit(wp.to_torch(self._particle_applied))

            if self.particle_optimizer is not None and self.iterations > 0:
                wp.copy(state_out.particle_q, state_in.particle_q)

            if observables is not None and observables.is_requested(SolverBase.ObservableKind.CONTACT_F):
                self._export_contact_forces(state_in, state_out, contacts, dt, observables.contact_f)
            self._snapshot_rigid_contact_history(contacts)
            self._finalize_rigid_bodies(state_in, state_out, dt)
            self._finalize_particles(state_out, dt)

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
        self._work = GraphedWork(None, self.device, use_cuda_graph=False)

    # ------------------------------------------------------------------------------------------------- phases
    @property
    def particle_self_contact_detector(self) -> str:
        """The active backend after resolving ``"auto"`` and any fallback at construction."""
        return self._particle_self_contact_detector

    def _collision_detection_penetration_free(
        self, current_state: newton.State, *, reset_reference: bool = True
    ) -> None:
        """Run the selected detector at each self-contact checkpoint of SolverVBD."""
        if self._hash_grid_detector is None:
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
        self._hash_grid_detector.detect(current_state.particle_q, radius, exclusion)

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
                *([] if vbd_access.PARTICLE_PROLOGUE else [self.particle_q_prev]),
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
        if self.rigid_optimizer is not None:
            data.body_q_prev = wp.to_torch(self.body_q_prev)
            data.body_inertia_q = wp.to_torch(self.body_inertia_q)
            data.body_q = wp.to_torch(state_in.body_q)
            data.body_forces = wp.to_torch(self.body_forces)
            data.body_torques = wp.to_torch(self.body_torques)
        for optimizer in (self.rigid_optimizer, self.particle_optimizer):
            if optimizer is not None:
                optimizer.initialize(data)

    def _propose_updates(self, first: bool) -> None:
        """Stage each proposal immediately. An optimizer may reuse its output buffer."""
        model = self.model
        if self.rigid_optimizer is not None:
            body_update = self.rigid_optimizer.iterate(self._data, first)
            if body_update.shape != (model.body_count, 6):
                raise ValueError(
                    f"rigid_optimizer.iterate expected shape ({model.body_count}, 6), got {body_update.shape}"
                )
            wp.launch(
                K.filter_body_update,
                dim=model.body_count,
                inputs=[wp.from_torch(body_update, requires_grad=False), self.body_inv_mass_effective],
                outputs=[self._body_update],
                device=self.device,
            )
        if self.particle_optimizer is not None:
            displacement = self.particle_optimizer.iterate(self._data, first)
            if displacement.shape != (model.particle_count, 3):
                raise ValueError(
                    f"particle_optimizer.iterate expected shape ({model.particle_count}, 3), got {displacement.shape}"
                )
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

    def _apply_incremental_dat(self, state: newton.State) -> None:
        """Rebuild separating planes at each accepted iterate, keeping the candidate set fixed."""
        self.truncation_ts.fill_(1.0)
        model = self.model
        gamma = self.dat_conservative_bound_relaxation
        wp.launch(
            vbd_access.apply_planar_truncation_parallel_by_collision,
            dim=self.particle_self_contact_evaluation_kernel_launch_size,
            inputs=[
                state.particle_q,
                self._particle_update,
                model.tri_indices,
                model.edge_indices,
                self.trimesh_collision_info,
                gamma,
            ],
            outputs=[self.truncation_ts],
            device=self.device,
        )
        wp.launch(
            K.apply_incremental_dat,
            dim=model.particle_count,
            inputs=[
                self.pos_prev_collision_detection,
                state.particle_q,
                self._particle_update,
                self.truncation_ts,
                self._self_contact_query_radius * gamma * 0.5,
            ],
            outputs=[self.particle_displacements, state.particle_q, self._particle_applied],
            device=self.device,
        )

    def _apply_updates(self, state_in: newton.State, contacts: newton.Contacts | None, dt: float) -> None:
        """Measure the changes across the whole iteration. Either DAT pass can move both sides."""
        model = self.model
        # Joint rigid-soft DAT must keep both sides on VBD's shared trajectory.
        incremental = self.particle_enable_self_contact and not self.rigid_soft_enable_dat
        if self.particle_optimizer is not None and not incremental:
            wp.copy(self._particle_q_before, state_in.particle_q)
        if self.rigid_optimizer is not None:
            if self._measure_body_change:
                wp.copy(self._body_q_before, state_in.body_q)
            wp.launch(
                K.apply_body_update,
                dim=model.body_count,
                inputs=[self._body_update, model.body_com],
                outputs=[state_in.body_q],
                device=self.device,
            )
            if self._measure_body_change:
                wp.copy(self._body_q_proposed, state_in.body_q)
            if self.rigid_soft_enable_dat:
                self._rigid_penetration_free_truncation(state_in, contacts)
            if self._has_joint_mimics:
                vbd_access.project_joint_mimics(
                    model,
                    state_in.body_q,
                    state_in.body_qd,
                    self.body_inv_mass_effective,
                    self.body_inv_inertia_effective,
                    self._projection_deltas,
                    dt,
                )
        if self.particle_optimizer is not None and incremental:
            self._apply_incremental_dat(state_in)
        elif self.particle_optimizer is not None:
            wp.launch(
                K.add_particle_update,
                dim=model.particle_count,
                inputs=[self._particle_update],
                outputs=[self.particle_displacements],
                device=self.device,
            )
            self._penetration_free_truncation(state_in, contacts)
            wp.launch(
                K.particle_position_change,
                dim=model.particle_count,
                inputs=[self._particle_q_before, state_in.particle_q],
                outputs=[self._particle_applied],
                device=self.device,
            )
        if self.rigid_optimizer is not None and self._measure_body_change:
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
                inputs=[self._body_q_proposed, state_in.body_q, self._body_update],
                outputs=[self._body_applied],
                device=self.device,
            )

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

    def _rigid_contact_inputs(
        self, body_q: wp.array[wp.transform], body_q_prev: wp.array[wp.transform], contacts: newton.Contacts, dt: float
    ) -> list[Any]:
        """Inputs that the force kernel and the export kernel of the rigid contacts share."""
        model = self.model
        return [
            float(dt),
            self.friction_epsilon,
            body_q,
            body_q_prev,
            model.body_com,
            contacts.rigid_contact_count,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            contacts.rigid_contact_point0,
            contacts.rigid_contact_point1,
            contacts.rigid_contact_offset0,
            contacts.rigid_contact_offset1,
            contacts.rigid_contact_surface_velocity,
            contacts.rigid_contact_normal,
            contacts.rigid_contact_margin0,
            contacts.rigid_contact_margin1,
            model.shape_body,
            model.shape_material_ke,
            model.shape_material_kd,
            model.shape_material_mu,
        ]

    def collect_rigid_contact_forces(
        self,
        body_q: wp.array[wp.transform],
        body_q_prev: wp.array[wp.transform],
        contacts: newton.Contacts | None,
        dt: float,
    ) -> tuple:
        """Return the VBD contact tuple using the same fixed penalty as the step.

        Supply the previous poses used by the step. The collected force acts on body 1,
        opposite to the force on body 0 in ``CONTACT_F``. Only the first count rows are valid.
        """
        size = contacts.rigid_contact_max if contacts is not None else 0
        capacity = self._rigid_contact_body0.shape[0]
        if size and self._integrate_bodies and size > capacity:
            self._raise_if_capturing_resize("rigid contact output", capacity, size)
            self._rigid_contact_body0 = wp.empty(size, dtype=wp.int32, device=self.device)
            self._rigid_contact_body1 = wp.empty(size, dtype=wp.int32, device=self.device)
            self._rigid_contact_point0_world = wp.empty(size, dtype=wp.vec3, device=self.device)
            self._rigid_contact_point1_world = wp.empty(size, dtype=wp.vec3, device=self.device)
        geometry = (
            self._rigid_contact_body0,
            self._rigid_contact_body1,
            self._rigid_contact_point0_world,
            self._rigid_contact_point1_world,
        )
        force = contacts.rigid_contact_force if contacts is not None else self._rigid_contact_zero_force
        if not size or not self._integrate_bodies:
            for array in geometry[:2]:
                array.fill_(-1)
            for array in geometry[2:]:
                array.zero_()
            if force is not None:
                force.zero_()
            return (*geometry, force, self._rigid_contact_zero_count)
        wp.launch(
            K.export_body_body_contact_force,
            dim=size,
            inputs=self._rigid_contact_inputs(body_q, body_q_prev, contacts, dt),
            outputs=[None, *geometry, force],
            device=self.device,
        )
        return (*geometry, force, contacts.rigid_contact_count)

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
                inputs=self._rigid_contact_inputs(state_in.body_q, self.body_q_prev, contacts, dt),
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
                inputs=self._rigid_contact_inputs(state_in.body_q, self.body_q_prev, contacts, dt),
                outputs=[contact_f, None, None, None, None, None],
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
