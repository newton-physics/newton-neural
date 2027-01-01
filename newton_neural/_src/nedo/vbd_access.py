# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""All access of NeDO to private names of Newton, in one place.

NeDO reuses element forces, contact geometry and phases of ``SolverVBD``. Newton does not export these
names, so a Newton release may move or change them. This module is the only one that imports from ``newton._src``,
and it lists every private member of ``SolverVBD`` that :class:`~newton_neural.nedo.SolverNeDO` overrides or
reads. A missing name raises an error that states the installed Newton version, at import for the functions and at
construction for the solver members.
"""

from __future__ import annotations

from typing import Any

import newton
import warp as wp

try:
    from newton._src.geometry.kernels import triangle_closest_point
    from newton._src.geometry.soft_contacts_mesh import _make_soft_contact_filter_data as make_soft_contact_filter_data
    from newton._src.geometry.soft_contacts_mesh import _soft_contact_force_enabled as soft_contact_force_enabled
    from newton._src.geometry.soft_contacts_mesh import _SoftContactFilterData as SoftContactFilterData
    from newton._src.geometry.tri_mesh_collision import (
        TriMeshCollisionInfo,
        get_edge_colliding_edges_count,
        get_vertex_colliding_triangles_count,
    )
    from newton._src.sim.contacts import contact_surface_point, contact_surface_separation
    from newton._src.solvers.solver import integrate_rigid_body
    from newton._src.solvers.vbd import rigid_vbd_kernels as rigid
    from newton._src.solvers.vbd.particle_vbd_kernels import (
        NUM_THREADS_PER_COLLISION_PRIMITIVE,
        apply_planar_truncation_parallel_by_collision,
        damp_collision,
        evaluate_dihedral_angle_based_bending_force_hessian,
        evaluate_neo_hookean_membrane_force_hessian,
        evaluate_spring_force_and_hessian_both_vertices,
        evaluate_volumetric_neo_hookean_force_and_hessian,
        forward_step,
    )
    from newton._src.solvers.vbd.rigid_vbd_kernels import (
        _average_contact_material as average_contact_material,
    )
    from newton._src.solvers.vbd.rigid_vbd_kernels import (
        compute_projected_isotropic_friction,
        evaluate_joint_force_hessian,
    )
    from newton._src.solvers.xpbd.kernels import project_joint_mimics
except ImportError as error:
    raise RuntimeError(
        f"Newton {newton.__version__} does not have a private name that NeDO builds on ({error}). "
        "NeDO supports the Newton versions that newton-neural is tested with"
    ) from error


# Newton 1.9 removed the soft penalty paths of both rigid evaluators.
HAS_VBD_PENALTY = hasattr(rigid, "evaluate_rigid_contact_from_collision")


class ModelWithoutDistanceJoints:
    """View of a model for the joint layout of ``SolverVBD``: each distance joint has the type ``FREE``.

    ``SolverVBD`` has no term for :attr:`newton.JointType.DISTANCE` and raises on it when it counts the constraint
    rows of the joints. NeDO has that term itself, so ``SolverVBD`` must see a distance joint as a joint without
    rows, which is what it does for a free joint. Every other attribute is the attribute of the model.
    """

    def __init__(self, model: newton.Model):
        self._model = model
        joint_type = model.joint_type.numpy().copy()
        joint_type[joint_type == int(newton.JointType.DISTANCE)] = int(newton.JointType.FREE)
        self.joint_type = wp.array(joint_type, dtype=model.joint_type.dtype, device="cpu")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


PARTICLE_PROLOGUE = hasattr(newton.solvers.SolverVBD, "_apply_particle_kinematic_prologue")

SOLVER_METHODS = (
    "_collision_detection_penetration_free",
    "_initialize_rigid_bodies",
    "_initialize_particles",
    "_resolve_step_contacts",
    "_require_unreduced_contacts",
    "_apply_module_options",
    "_raise_if_capturing_resize",
    "_resolve_self_contact_schedule",
    "_resolved_collision_frequency_type",
    "_validate_dat_collision_schedules",
    "_pre_initialization_detection",
    "_initialize_particle_body_attachments",
    "_collision_detection_due",
    "_mid_step_detection",
    "_rigid_collision_is_due",
    "_self_contact_is_due",
    "_snapshot_rigid_contact_history",
    "_export_contact_forces",
    "_finalize_rigid_bodies",
    "_finalize_particles",
    "_penetration_free_truncation",
    "_rigid_penetration_free_truncation",
    "_normalize_reset_world_mask",
    "_init_joint_constraint_layout",
)
"""Private methods of ``SolverVBD`` that ``SolverNeDO`` overrides or calls."""

SOLVER_ATTRIBUTES = (
    "_update_rigid_history",
    "_collision_frequency",
    "rigid_contact_history",
    "_integrates_rigid_bodies",
    "integrate_with_external_rigid_solver",
    "particle_enable_self_contact",
    "rigid_soft_enable_dat",
    "friction_epsilon",
    "_rigid_contact_body0",
    "_rigid_contact_body1",
    "_rigid_contact_point0_world",
    "_rigid_contact_point1_world",
    "_rigid_contact_zero_force",
    "_rigid_contact_zero_count",
)
"""Attributes of ``SolverVBD`` that every ``SolverNeDO`` reads."""

PARTICLE_ATTRIBUTES = (
    "particle_q_prev",
    "inertia",
    "particle_forces",
    "particle_displacements",
    "pos_prev_collision_detection",
)
"""Attributes that ``SolverVBD`` builds for a model with particles."""

SELF_CONTACT_ATTRIBUTES = (
    "truncation_ts",
    "dat_conservative_bound_relaxation",
    "trimesh_collision_info",
    "_self_contact_query_radius",
    "particle_rest_shape_contact_exclusion_radius",
    "particle_self_contact_margin",
    "particle_self_contact_evaluation_kernel_launch_size",
    "_self_contact_edge_edge_parallel_epsilon",
)
"""Attributes that ``SolverVBD`` builds for particle self-contact."""

RIGID_ATTRIBUTES = (
    "_has_joint_mimics",
    "body_q_prev",
    "body_inertia_q",
    "body_forces",
    "body_torques",
    "body_inv_mass_effective",
    "body_inv_inertia_effective",
    "joint_constraint_start",
    "joint_material_k",
    "joint_rho",
    "joint_penalty_kd",
    "joint_sigma_start",
    "joint_C_fric",
    "joint_drive_limit_support",
    "joint_rest_angle",
    "joint_angle_prev",
    "joint_rod_rest_kb_local",
    "joint_rod_rest_twist",
)
"""Attributes that ``SolverVBD`` builds when it integrates the bodies."""

ATTACHMENT_ATTRIBUTES = ("_attachment_particle_body_rho",)
"""Attributes that ``SolverVBD`` builds for particle-body attachments."""


def _missing(what: str, names: list[str]) -> RuntimeError:
    return RuntimeError(
        f"SolverVBD of Newton {newton.__version__} has no {what} {', '.join(names)}, which SolverNeDO builds on. "
        "NeDO supports the Newton versions that newton-neural is tested with"
    )


def self_contact_filters(solver: newton.solvers.SolverVBD) -> tuple:
    """Get Newton's sorted topology and external exclusions for the two grid queries."""
    pipeline = solver.collision_pipeline
    owner, name = (
        (solver, "trimesh_collision_detector") if pipeline is None else (pipeline, "_soft_self_contact_detector")
    )
    detector = getattr(owner, name, None)
    if detector is None:
        raise _missing("detector", [name])
    return (
        (detector.vertex_triangle_filtering_list, detector.vertex_triangle_filtering_list_offsets),
        (detector.edge_filtering_list, detector.edge_filtering_list_offsets),
    )


def require_solver_methods() -> None:
    """Raise ``RuntimeError`` with the Newton version when ``SolverVBD`` lacks a method of :data:`SOLVER_METHODS`."""
    missing = [name for name in SOLVER_METHODS if not callable(getattr(newton.solvers.SolverVBD, name, None))]
    if missing:
        raise _missing("method", missing)


def require_solver_attributes(solver: newton.solvers.SolverVBD, *groups: tuple[str, ...]) -> None:
    """Raise ``RuntimeError`` with the Newton version when ``solver`` lacks an attribute of ``groups``."""
    missing = [name for group in groups for name in group if not hasattr(solver, name)]
    if missing:
        raise _missing("attribute", missing)


__all__ = [
    "ATTACHMENT_ATTRIBUTES",
    "HAS_VBD_PENALTY",
    "NUM_THREADS_PER_COLLISION_PRIMITIVE",
    "PARTICLE_ATTRIBUTES",
    "PARTICLE_PROLOGUE",
    "RIGID_ATTRIBUTES",
    "SELF_CONTACT_ATTRIBUTES",
    "SOLVER_ATTRIBUTES",
    "SOLVER_METHODS",
    "SoftContactFilterData",
    "TriMeshCollisionInfo",
    "apply_planar_truncation_parallel_by_collision",
    "average_contact_material",
    "compute_projected_isotropic_friction",
    "contact_surface_point",
    "contact_surface_separation",
    "damp_collision",
    "evaluate_dihedral_angle_based_bending_force_hessian",
    "evaluate_joint_force_hessian",
    "evaluate_neo_hookean_membrane_force_hessian",
    "evaluate_spring_force_and_hessian_both_vertices",
    "evaluate_volumetric_neo_hookean_force_and_hessian",
    "forward_step",
    "get_edge_colliding_edges_count",
    "get_vertex_colliding_triangles_count",
    "integrate_rigid_body",
    "make_soft_contact_filter_data",
    "project_joint_mimics",
    "require_solver_attributes",
    "require_solver_methods",
    "rigid",
    "self_contact_filters",
    "soft_contact_force_enabled",
    "triangle_closest_point",
]
