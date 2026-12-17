# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Training worlds from Newton's own assets: the scenes of Newton's examples and robot files.

A source is one world: a Newton builder and a bank of start states (body poses, body velocities, joint targets).
  scene: the builder that a Newton example finalizes, and the states that the example's own solver passes through.
  robot: a robot file through Newton's importer, and states from random joint coordinates (forward kinematics).
`AssetPool` copies the sources into many worlds and resamples state and parameters at each reset.
"""

import importlib
import json
import math
import os
import runpy
import sys
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import newton
import newton.examples
import newton.viewer
import numpy as np
import torch
import warp as wp
from scipy.spatial.transform import Rotation

from .contact import NewtonCollider
from .lie import quat_rotate, quat_rotate_inv
from .model import BALL, D6, DISTANCE, FREE, PRISMATIC, REVOLUTE, ROD, dof_map, from_newton, stiffness_rule, world_mass
from .scenes import sample_damping
from .solver import Driver, RigidSim

# Newton solvers that use the joint armature. VBD, XPBD and the semi-implicit solver ignore it, so the rigid LeCO
# does too.
ARMATURE_SOLVERS = ("SolverMuJoCo", "SolverFeatherstone", "SolverKamino")
KAMINO_SIM = "newton._src.solvers.kamino.examples.sim"
# Scenes whose clearances are below LeCO's 5 mm contact radius.
CONTACT_RADIUS = {"cable_cross_slide_table": 3.0e-4}
DRIFT_FREQUENCY = 0.01  # [Hz] of the driver sine that makes a constant velocity over a training horizon

# Robot files: name -> (asset folder of newton-assets, or None for Newton's bundled example assets; file).
ROBOTS = {
    "cassie": ("agility_cassie", "cassie.xml"),
    "aloha": ("aloha", "aloha.xml"),
    "anymal_c": ("anybotics_anymal_c", "urdf/anymal.urdf", {"floating": True}),
    "anymal_d": ("anybotics_anymal_d", "usd/anymal_d.usda"),
    "apollo": ("apptronik_apollo", "apptronik_apollo.xml"),
    "asroballet": ("asroballet", "mjcf/asRoBallet.xml"),
    "booster_t1": ("booster_t1", "t1.xml"),
    "spot": ("boston_dynamics_spot", "spot.xml"),
    "spot_arm": ("boston_dynamics_spot", "spot_arm.xml"),
    "dr_legs": ("disneyresearch", "dr_legs/usd/dr_legs_with_boxes.usda"),
    "dr_testmech": ("disneyresearch", "dr_testmech/usd/dr_testmech.usda"),
    "fanuc": ("fanuc_m710id_50m", "usd/fanuc_arm.usd"),
    "franka_fr3_hand": ("franka_emika_panda", "urdf/fr3_franka_hand.urdf"),
    "franka_fr3": ("franka_emika_panda", "urdf/fr3.urdf"),
    "franka_fr3_v2": ("franka_fr3_v2", "fr3v2.xml"),
    "leap_hand_left": ("leap_hand", "left_hand.xml"),
    "leap_hand_right": ("leap_hand", "right_hand.xml"),
    "robotiq_2f85": ("robotiq_2f85", "2f85.xml"),
    "so101": ("robotstudio_so101", "so101.xml"),
    "shadow_hand_left": ("shadow_hand", "left_hand.xml"),
    "shadow_hand_right": ("shadow_hand", "right_hand.xml"),
    "g1": ("unitree_g1", "g1.xml"),
    "g1_hands": ("unitree_g1", "g1_with_hands.xml"),
    "go2": ("unitree_go2", "usd/go2.usda"),
    "h1": ("unitree_h1", "mjcf/h1.xml"),
    "h1_hands": ("unitree_h1", "mjcf/h1_with_hand.xml"),
    "ur10e": ("universal_robots_ur10e", "ur10e.xml"),
    "ur5e": ("universal_robots_ur5e", "usd_structured/ur5e.usda"),
    "ur10": ("universal_robots_ur10", "usd/ur10_instanceable.usda"),
    "allegro_left": ("wonik_allegro", "left_hand.xml"),
    "allegro_right": ("wonik_allegro", "right_hand.xml"),
    "ant": (None, "nv_ant.xml"),
    "ant_usd": (None, "ant.usda"),
    "humanoid": (None, "nv_humanoid.xml"),
    "humanoid_usd": (None, "humanoid.usda"),
    "cartpole": (None, "cartpole.urdf"),
    "cartpole_usd": (None, "cartpole.usda"),
    "cartpole_single": (None, "cartpole_single_pendulum.usda"),
    "quadruped": (None, "quadruped.urdf", {"floating": True}),
}


def example_modules() -> dict:
    """Newton's examples and the extra scenes of the Kamino solver: name -> module."""
    modules = dict(newton.examples.get_examples())
    folder = Path(next(iter(importlib.import_module(KAMINO_SIM).__path__)))
    for path in sorted(folder.glob("example_*.py")):
        modules.setdefault(path.stem.replace("example_", "sim_"), f"{KAMINO_SIM}.{path.stem}")
    return modules


def example_parser(module):
    """Read the parser built by the example entry point, including options defined only in __main__."""
    parsers = []

    class ParserReady(Exception):
        pass

    def capture(parser=None):
        parsers.append(parser or newton.examples.create_parser())
        raise ParserReady

    with patch("sys.argv", [module, "--test"]), patch.object(newton.examples, "init", capture):
        try:
            runpy.run_module(module, run_name="__main__")
        except ParserReady:
            pass
    (parser,) = parsers
    return parser


def capture_example(name, extra=(), device="cpu"):
    """Build one Newton example with a null viewer and catch the builder that it finalizes."""
    captured = []
    original = newton.ModelBuilder.finalize

    def finalize(self, *args, **kwargs):
        captured.append(self)
        return original(self, *args, **kwargs)

    newton.ModelBuilder.finalize = finalize
    try:
        module_name = example_modules()[name]
        parser = example_parser(module_name)
        module = importlib.import_module(module_name)
        options = {option for action in parser._actions for option in action.option_strings}
        one = ["--world-count", "1"] if "--world-count" in options and "--world-count" not in extra else []
        args = parser.parse_args(["--viewer", "null", "--device", device, "--quiet", *one, *extra])
        wp.set_device(device)
        example = module.Example(newton.viewer.ViewerNull(num_frames=10**9), args)
    finally:
        newton.ModelBuilder.finalize = original
    builder = next(b for b in reversed(captured) if b.body_count == example.model.body_count)
    if builder.world_count > 1:
        separate_worlds(builder)
    return example, builder


def separate_worlds(builder):
    """A builder with several worlds becomes one training world (Newton's `add_world` joins them). Its worlds stay
    apart: the shapes of each world get their own collision groups. Newton's rule: a positive group collides with
    the same group and with negative groups."""
    groups = {}
    for shape in range(builder.shape_count):
        world, group = builder.shape_world[shape], builder.shape_collision_group[shape]
        if group > 0:
            builder.shape_collision_group[shape] = (
                -1000 if world < 0 else groups.setdefault((world, group), 1000 + len(groups))
            )


def _robot_path(name) -> Path:
    folder, file = ROBOTS[name][:2]
    if folder is None:
        return Path(newton.examples.get_asset_directory()) / file
    # Newton's asset cache first (it also holds robot files that Newton's downloader took from other repositories).
    cached = sorted(
        Path(os.environ.get("NEWTON_CACHE_PATH", Path.home() / ".cache" / "newton")).glob(f"*/{folder}/{file}")
    )
    return cached[0] if cached else Path(newton.utils.download_asset(folder)) / file


def robot_builder(name, scale=1.0, seed=0):
    """One world with the robot file `name`, 0 to 3 loose bodies, and a ground plane when the robot has a free base."""
    rng = np.random.default_rng(seed)
    path = _robot_path(name)
    builder = newton.ModelBuilder()
    options = dict(enable_self_collisions=False, **(ROBOTS[name][2] if len(ROBOTS[name]) > 2 else {}))
    if path.suffix == ".xml":
        builder.add_mjcf(str(path), scale=scale, **options)
    elif path.suffix == ".urdf":
        builder.add_urdf(str(path), scale=scale, **options)
    else:
        builder.add_usd(str(path), **options)
    for shape in range(
        builder.shape_count
    ):  # a floor or a wall of the file: no collision (the world gets a ground plane)
        if builder.shape_body[shape] < 0:
            builder.shape_flags[shape] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
    robot_bodies = builder.body_count
    floating = any(kind == FREE for kind in builder.joint_type)
    for _ in range(int(rng.integers(0, 4))):
        body = builder.add_body(xform=wp.transform((0.0, 0.0, 2.0), wp.quat_identity()))
        size = rng.uniform(0.03, 0.1, size=3) * scale
        kind = int(rng.integers(0, 3))
        if kind == 0:
            builder.add_shape_box(body, hx=size[0], hy=size[1], hz=size[2])
        elif kind == 1:
            builder.add_shape_sphere(body, radius=size[0])
        else:
            builder.add_shape_capsule(body, radius=0.5 * size[0], half_height=size[1])
    if floating:
        builder.add_ground_plane()
    return builder, robot_bodies, floating


def _finite_difference_twists(poses, com, dt):
    """World twists [F, B, 6] at the centre of mass between successive poses [F + 1, B, 7]."""
    shape = poses.shape[:2]
    rotation = Rotation.from_quat(poses.reshape(-1, 7)[:, 3:])
    centre = (poses.reshape(-1, 7)[:, :3] + rotation.apply(np.tile(com, (shape[0], 1)))).reshape(*shape, 3)
    linear = (centre[1:] - centre[:-1]) / dt
    q0, q1 = poses[:-1].reshape(-1, 7)[:, 3:], poses[1:].reshape(-1, 7)[:, 3:]
    angular = (Rotation.from_quat(q1) * Rotation.from_quat(q0).inv()).as_rotvec().reshape(
        shape[0] - 1, shape[1], 3
    ) / dt
    return np.concatenate((linear, angular), -1)


def targets_of(control, newton_model, dofs, coords):
    target = control.joint_target_q if control is not None else None
    if target is None:
        return np.zeros(len(dofs), dtype=np.float32)
    target = target.numpy()
    return (
        target[coords]
        if len(target) == newton_model.joint_coord_count
        and newton_model.joint_coord_count != newton_model.joint_dof_count
        else target[dofs]
    )


def record_scene(example, frames, *, advance=None):
    """Capture one solver input per display frame, after the example writes its controls and loads."""
    model, solver = example.model, example.solver
    advance = example.step if advance is None else advance
    dofs, coords = dof_map(model)
    rows = []
    original = solver.step
    native_contacts = bool(getattr(getattr(solver, "_config", None), "use_collision_detector", False))
    disable_contacts = False
    if isinstance(solver, newton.solvers.SolverMuJoCo):
        import mujoco

        disable_contacts = bool(solver.mj_model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT))
        native_contacts = solver._use_mujoco_contacts
    seen = 0

    def record(state_in, state_out, control, contacts, dt, *args, **kwargs):
        nonlocal seen
        if seen == 0:
            rows.append(
                (
                    state_in.body_q.numpy().copy(),
                    state_in.body_qd.numpy().copy(),
                    targets_of(control, model, dofs, coords).copy(),
                    model.joint_X_p.numpy().copy(),
                    state_in.body_f.numpy().copy(),
                    (native_contacts or contacts is not None) and not disable_contacts,
                )
            )
        seen += 1
        return original(state_in, state_out, control, contacts, dt, *args, **kwargs)

    graph = getattr(example, "graph", None)
    solver.step = record
    if graph is not None:
        example.graph = None
    try:
        for _ in range(frames):
            seen = 0
            advance()
            if not seen:
                raise ValueError("No solver input observed during the authored frame")
    finally:
        solver.step = original
        if graph is not None:
            example.graph = graph
    poses, twists, targets, anchors, wrenches, contacts_on = [np.stack(column) for column in zip(*rows, strict=False)]
    # Kinematic state buffers sometimes omit twist despite a changing prescribed pose.
    with_end = np.concatenate((poses, example.state_0.body_q.numpy()[None]))
    difference = _finite_difference_twists(with_end, model.body_com.numpy(), float(example.frame_dt))
    kinematic = ((model.body_flags.numpy() & 2) != 0) | (model.body_mass.numpy() <= 0.0)
    silent = np.abs(twists).max(initial=0.0) < 1e-9 and np.abs(difference).max(initial=0.0) > 1e-6
    twists[:, kinematic | silent] = difference[:, kinematic | silent]
    return poses, twists, targets, anchors if np.any(anchors != anchors[:1]) else None, wrenches, contacts_on


def sample_robot(builder, robot_bodies, floating, frames, seed):
    """States of a robot world from random joint coordinates. Returns the bank: poses, twists, joint targets."""
    rng = np.random.default_rng(seed)
    model = builder.finalize(device="cpu", skip_validation_joints=True)
    state = model.state()
    joint_type, child = model.joint_type.numpy(), model.joint_child.numpy()
    q_start, qd_start, dims = model.joint_q_start.numpy(), model.joint_qd_start.numpy(), model.joint_dof_dim.numpy()
    lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
    q_default = model.joint_q.numpy().copy()
    dofs, coords = dof_map(model)
    shape_body = model.shape_body.numpy()
    solid = (shape_body >= 0) & (shape_body < robot_bodies)
    shape_offset = model.shape_transform.numpy()[solid, :3]
    shape_radius = model.shape_collision_radius.numpy()[solid]
    loose_radius = [
        float(model.shape_collision_radius.numpy()[shape_body == body].max(initial=0.05))
        for body in range(robot_bodies, model.body_count)
    ]
    # A robot with a closed loop (a body that two joints hold): random joint coordinates would break the loop.
    loop = len(set(child.tolist())) < len(child)
    poses, twists, targets = [], [], []
    for _ in range(frames):
        default = loop or rng.random() < 0.4  # near the pose of the file, else spread over the joint ranges
        spread = 0.0 if loop else 0.05 if default else rng.uniform(0.3, 1.0)
        speed = 0.0 if loop else float(rng.random() < 0.7)
        q, qd = q_default.copy(), np.zeros(model.joint_dof_count, dtype=np.float32)
        half = np.zeros(model.joint_dof_count)
        for j in range(len(joint_type)):
            qs, ds = int(q_start[j]), int(qd_start[j])
            if joint_type[j] in (REVOLUTE, PRISMATIC, D6):
                for k in range(int(dims[j][0]) + int(dims[j][1])):
                    angular = k >= int(dims[j][0])
                    lo, hi = float(lower[ds + k]), float(upper[ds + k])
                    limited = lo > -1.0e5 and hi < 1.0e5
                    half[ds + k] = 0.5 * (hi - lo) if limited else (1.5 if angular else 0.1)
                    value = q[qs + k] + rng.uniform(-1.0, 1.0) * spread * half[ds + k]
                    q[qs + k] = min(max(value, lo), hi) if limited else value
                    qd[ds + k] = rng.normal(0.0, 1.5 if angular else 0.3) * speed
            elif joint_type[j] == BALL:
                turn = Rotation.from_rotvec(_unit(rng) * rng.uniform(0.0, 1.2) * spread)
                q[qs : qs + 4] = (Rotation.from_quat(q[qs : qs + 4]) * turn).as_quat()
                qd[ds : ds + 3] = rng.normal(0.0, 1.5, 3) * speed
            elif joint_type[j] == FREE and child[j] < robot_bodies:
                if (loop or not default) and rng.random() < 0.5:
                    q[qs + 3 : qs + 7] = Rotation.random(random_state=rng).as_quat()
                moving = float(rng.random() < 0.7)
                qd[ds : ds + 3], qd[ds + 3 : ds + 6] = (
                    rng.normal(0.0, 0.5, 3) * moving,
                    rng.normal(0.0, 1.5, 3) * moving,
                )

        def forward(q, qd):
            newton.eval_fk(model, wp.array(q, dtype=float), wp.array(qd, dtype=float), state)
            pose, twist = state.body_q.numpy().copy(), state.body_qd.numpy().copy()
            rotation = Rotation.from_quat(pose[shape_body[solid], 3:])
            return pose, twist, pose[shape_body[solid], :3] + rotation.apply(shape_offset)

        pose, twist, centre = forward(q, qd)
        if floating:  # put the lowest shape of the robot just above the ground: move the free roots
            clearance = rng.uniform(0.002, 0.03) if default and rng.random() < 0.5 else rng.uniform(0.01, 0.4)
            lift = clearance - float((centre[:, 2] - shape_radius).min())
            for j in range(len(joint_type)):
                if joint_type[j] == FREE and child[j] < robot_bodies:
                    q[int(q_start[j]) + 2] += lift
            pose, twist, centre = forward(q, qd)
        top, low, high = float((centre[:, 2] + shape_radius).max()), centre[:, :2].min(0), centre[:, :2].max(0)
        for index, body in enumerate(
            range(robot_bodies, len(pose))
        ):  # loose bodies fall on the robot, one above the other
            top += loose_radius[index] + rng.uniform(0.05, 0.4)
            pose[body, :2] = rng.uniform(low, high)
            pose[body, 2] = top
            top += loose_radius[index]
            pose[body, 3:] = Rotation.random(random_state=rng).as_quat()
            twist[body] = np.concatenate((rng.normal(0.0, 1.0, 3), rng.normal(0.0, 3.0, 3)))
        # The drive target: the coordinate, or a point near it (at most 0.45 rad or 3 cm away).
        linear = np.array(
            [
                k < int(dims[j][0])
                for j in range(len(joint_type))
                if joint_type[j] not in (FREE, DISTANCE, ROD)
                for k in range(int(dims[j][0]) + int(dims[j][1]))
            ],
            dtype=bool,
        )
        reach = np.minimum(half[dofs], np.where(linear, 0.1, 1.5))
        target = q[coords] + rng.uniform(-0.3, 0.3, len(coords)) * reach * float(rng.random() < 0.5)
        limited = (lower[dofs] > -1.0e5) & (upper[dofs] < 1.0e5)
        target = np.where(limited, np.clip(target, lower[dofs], upper[dofs]), target)
        single = np.isin(joint_type[_dof_joint(model)], (REVOLUTE, PRISMATIC, D6))
        poses.append(pose)
        twists.append(twist)
        targets.append(np.where(single, target, 0.0))
    return np.array(poses, dtype=np.float32), np.array(twists, dtype=np.float32), np.array(targets, dtype=np.float32)


def _unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _dof_joint(newton_model):
    """Newton joint index of each coordinate of the rigid LeCO model (the order of `dof_map`)."""
    joint_type, dims = newton_model.joint_type.numpy(), newton_model.joint_dof_dim.numpy()
    return np.array(
        [
            j
            for j in range(len(joint_type))
            if joint_type[j] not in (FREE, DISTANCE, ROD)
            for _ in range(int(dims[j][0]) + int(dims[j][1]))
        ],
        dtype=np.int64,
    )


@dataclass
class Source:
    name: str
    kind: str  # scene | robot
    builder: object
    poses: np.ndarray  # [F, B, 7] Newton body poses
    twists: np.ndarray  # [F, B, 6] velocity of the centre of mass and angular velocity, world axes
    targets: np.ndarray  # [F, D]
    armature: bool  # scene: its solver uses the joint armature
    contact_radius: float
    bodies: int
    anchors: np.ndarray | None = None  # [F, J, 7]: parent frames of the Newton joints, when the example moves them
    gravity: tuple | None = None  # scene: the gravity of the example's model
    wrenches: np.ndarray | None = None
    operating_point: dict | None = None
    contacts_on: np.ndarray | None = None


def load_source(folder: Path, meta: dict, *, preserve_shape_parameters=False) -> Source:
    """Rebuild the builder of a source and read its bank."""
    bank = np.load(folder / f"{meta['name']}.npz")
    if meta["kind"] == "scene":
        example, builder = capture_example(meta["example"], meta["example_args"])
        if meta["example"] == "kamino_basic_heterogeneous":
            # The USD slider connects to the world. Its separate solid rail passes through the cart.
            cart = "/cartpole/RigidBodies/cart/Geometry/box"
            rail = "/cartpole/StaticGeometry/rail"
            labels = builder.shape_label
            if cart in labels and rail in labels:
                builder.add_shape_collision_filter_pair(labels.index(cart), labels.index(rail))
        if preserve_shape_parameters:
            # Examples can edit finalized model values after building their shapes.
            for field in ("shape_margin", "shape_gap"):
                values = getattr(example.model, field).numpy()
                if len(values) != builder.shape_count:
                    raise ValueError(f"{meta['name']}: original and imported shape counts differ")
                getattr(builder, field)[:] = values.tolist()
    else:
        builder, _, _ = robot_builder(meta["robot"], meta["scale"], meta["seed"])
    if builder.body_count != bank["poses"].shape[1]:
        raise ValueError(
            f"{meta['name']}: the builder has {builder.body_count} bodies, the bank {bank['poses'].shape[1]}"
        )
    return Source(
        meta["name"],
        meta["kind"],
        builder,
        bank["poses"],
        bank["twists"],
        bank["targets"],
        bool(meta.get("armature", False)),
        float(meta.get("contact_radius", 0.005)),
        builder.body_count,
        bank["anchors"] if "anchors" in bank else None,
        tuple(meta["gravity"]) if meta.get("gravity") is not None else None,
        bank["wrenches"] if "wrenches" in bank else None,
        meta.get("operating_point"),
        bank["contacts_on"] if "contacts_on" in bank else None,
    )


class AssetPool:
    """Newton scenes and robots. Each reset takes a state of the bank and new parameters."""

    def __init__(
        self,
        network,
        folder,
        *,
        worlds: int,
        seed: int,
        device="cuda",
        names=None,
        budgets=(10, 20, 30),
        dt_range=None,
        timesteps=(1.0 / 120.0, 1.0 / 200.0, 1.0 / 240.0, 1.0 / 250.0),
        body_cap=4000,
        friction_cap=2.0,
        spread=3.0,
        max_triangle_pairs=8_000_000,
        copies=None,
        damping=0.0,
        damping_time=(1.0e-4, 0.2),
        k_lin=None,
        k_ang=None,
        k_contact=None,
        authored_share=0.0,
    ):
        """`spread`: the joint and contact stiffness of a world is the value of the stiffness rule times a random
        factor in [1 / spread, spread]. `k_lin`, `k_ang`, `k_contact`: limits (low, high) of the result; None: no limit.
        `body_cap`: most bodies that the copies of one source have together.
        `damping`: share of the resets with Newton VBD's dampers; `damping_time`: range of the damping time [s]."""
        self.rng = rng = np.random.default_rng(seed)
        folder = Path(folder)
        metas = [json.loads(path.read_text()) for path in sorted(folder.glob("*.json")) if path.name != "manifest.json"]
        metas = [meta for meta in metas if meta.get("ok") and (names is None or meta["name"] in names)]
        if names is not None:
            unavailable = set(names) - {m["name"] for m in metas}
            if unavailable:
                raise ValueError(f"Unavailable asset sources: {sorted(unavailable)}")
        if len(metas) > worlds and copies is None:
            raise ValueError("Allocate at least one world per requested source")
        self.sources = []
        for meta in metas:
            try:
                self.sources.append(load_source(folder, meta, preserve_shape_parameters=True))
            except Exception as error:
                message = {
                    "event": "source_failed",
                    "name": meta["name"],
                    "error": f"{type(error).__name__}: {error}"[:200],
                }
                sys.stderr.write(json.dumps(message) + "\n")
                if names is not None:
                    raise
        sources = self.sources
        if not sources:
            raise ValueError("No asset sources loaded")
        # Copies per source: an equal share of the worlds, limited by the body cap; the rest goes to sources below
        # their cap.
        given = copies
        limit = [max(1, body_cap // source.bodies) for source in sources]
        copies = [min(limit[i], max(1, worlds // len(sources))) for i in range(len(sources))]
        while sum(copies) < worlds and any(copies[i] < limit[i] for i in range(len(sources))):
            for i in sorted(range(len(sources)), key=lambda i: copies[i]):
                if copies[i] < limit[i] and sum(copies) < worlds:
                    copies[i] += 1
        while sum(copies) > worlds:
            copies[int(np.argmax(copies))] -= 1
        if given is not None:  # the number of worlds of each source by name (to rebuild a pool)
            copies = [int(given[source.name]) for source in sources]
        self.copies = copies
        builder = newton.ModelBuilder()
        self.world_source = []
        for index, source in enumerate(sources):
            for _ in range(copies[index]):
                builder.add_world(source.builder)
                self.world_source.append(index)
        self.worlds = len(self.world_source)
        self.newton_model = builder.finalize(device=device, skip_validation_joints=True)
        for field in ("shape_margin", "shape_gap"):
            actual = getattr(self.newton_model, field).numpy()
            offset = 0
            for source_index in self.world_source:
                source = sources[source_index]
                expected = np.asarray(getattr(source.builder, field), dtype=actual.dtype)
                values = actual[offset : offset + len(expected)]
                np.testing.assert_array_equal(values, expected, err_msg=f"{source.name}: imported {field}")
                offset += len(expected)
            if offset != len(actual):
                raise ValueError(f"unexpected additional shapes in packed {field}")
        self.model = model = from_newton(self.newton_model, device=device)
        self.authored_share = authored_share
        self.budgets, self.spread = budgets, spread
        self.ranges = {
            "dt_range": dt_range,
            "timesteps": None if dt_range else timesteps,
            "spread": spread,
            "mass": (0.5, 2.0),
            "friction_scale": (0.5, 1.2),
            "k_lin": k_lin,
            "k_ang": k_ang,
            "k_contact": k_contact,
            "damping": damping,
            "damping_time": damping_time,
        }
        if damping > 0.0 or authored_share > 0.0:
            model.kd_lin, model.kd_ang, model.kd_contact = (torch.zeros_like(model.k_lin) for _ in range(3))

        dofs, _ = dof_map(self.newton_model)
        joints = _dof_joint(self.newton_model)
        enabled = self.newton_model.joint_enabled.numpy()[joints]
        dofs, joints = dofs[enabled], joints[enabled]

        def read(name):
            return torch.as_tensor(getattr(self.newton_model, name).numpy()[dofs], dtype=torch.float32, device=device)

        dof_world = model.joint_world[model.dof_joint]
        joint_kind = torch.as_tensor(self.newton_model.joint_type.numpy()[joints], device=device)
        self.single = (joint_kind == REVOLUTE) | (joint_kind == PRISMATIC) | (joint_kind == D6)
        uses_armature = torch.tensor([sources[s].armature for s in self.world_source], device=device)[dof_world]
        self.base = {
            "mass": model.mass.clone(),
            "inertia": model.inertia.clone(),
            "ke": read("joint_target_ke"),
            "kd": read("joint_target_kd") + read("joint_damping"),
            "armature": read("joint_armature") * uses_armature,
        }
        self.world_mass = world_mass(model).to(device)
        model.dof_armature = torch.zeros_like(model.dof_ke)
        model.contact_radius = torch.tensor(
            [sources[s].contact_radius for s in self.world_source], dtype=torch.float32, device=device
        )
        for world, s in enumerate(self.world_source):  # an example can set the gravity on its model, after the builder
            if sources[s].gravity is not None:
                model.gravity[world] = torch.tensor(sources[s].gravity, dtype=torch.float32, device=device)
        self.offsets = torch.cat((model.lengths.new_zeros(1), model.lengths.cumsum(0))).tolist()
        self.joint_offsets = np.concatenate(
            ([0], np.cumsum(np.bincount(model.joint_world.cpu().numpy(), minlength=self.worlds)))
        ).tolist()
        self.dof_offsets = np.concatenate(
            ([0], np.cumsum(np.bincount(dof_world.cpu().numpy(), minlength=self.worlds)))
        ).tolist()

        # The bank of each source in the rigid LeCO's state: centre-of-mass position, rotation, velocity, body-frame
        # spin.
        self.bank = []
        first = {s: self.world_source.index(s) for s in range(len(sources))}

        def tensor(value):
            return torch.as_tensor(np.asarray(value), dtype=torch.float32, device=device)

        for s, source in enumerate(sources):
            rows = slice(self.offsets[first[s]], self.offsets[first[s] + 1])
            com = model.com[rows]
            q = tensor(source.poses[:, :, 3:])
            twist = tensor(source.twists)
            dof_rows = slice(self.dof_offsets[first[s]], self.dof_offsets[first[s] + 1])
            # Recorded targets use the original joint order. Anchors include free joints too.
            enabled = np.asarray(source.builder.joint_enabled, dtype=bool)
            kinds = np.asarray(source.builder.joint_type)
            counts = np.asarray(source.builder.joint_dof_dim).reshape(-1, 2).sum(axis=1).astype(int)
            counts[np.isin(kinds, (FREE, DISTANCE, ROD))] = 0
            targets = tensor(source.targets[:, np.repeat(enabled, counts)])
            if targets.shape[1] != dof_rows.stop - dof_rows.start:
                raise ValueError(
                    f"{source.name}: expected joint targets {targets.shape[1]}, got {dof_rows.stop - dof_rows.start}"
                )
            self.bank.append(
                {
                    "x": tensor(source.poses[:, :, :3]) + quat_rotate(q, com.expand_as(twist[:, :, :3])),
                    "q": q,
                    "v": twist[:, :, :3],
                    "w": quat_rotate_inv(q, twist[:, :, 3:]),
                    "targets": targets,
                }
            )
            if source.contacts_on is not None:
                self.bank[-1]["contacts_on"] = source.contacts_on
            if source.wrenches is not None:
                self.bank[-1]["wrench"] = tensor(source.wrenches)
                if model.body_wrench is None:
                    model.body_wrench = torch.zeros((model.bodies, 6), device=device)
            if source.anchors is not None:  # the moving joint frames, from the centre of mass of the parent body
                joint_rows = slice(self.joint_offsets[first[s]], self.joint_offsets[first[s] + 1])
                kept = np.flatnonzero(enabled & (kinds != FREE))
                parent = model.joint_parent[joint_rows] - rows.start
                world_parent = model.joint_parent[joint_rows] >= model.bodies
                parent_com = torch.where(world_parent[:, None], 0.0, com[parent.clamp(0, com.shape[0] - 1)])
                anchors = tensor(source.anchors[:, kept])
                self.bank[-1].update(anchor_x=anchors[:, :, :3] - parent_com, anchor_q=anchors[:, :, 3:])

        kinematic = model.kinematic.nonzero().flatten()
        zeros = torch.zeros((len(kinematic), 2, 6), device=device)
        identity = torch.zeros((len(kinematic), 4), device=device)
        identity[:, 3] = 1.0
        frequency = torch.full_like(zeros, DRIFT_FREQUENCY)
        self.driver = Driver(
            kinematic, torch.zeros((len(kinematic), 3), device=device), identity, zeros, frequency, zeros.clone()
        )
        kinematic_world = model.world[kinematic].cpu().numpy()
        self.driver_offsets = np.concatenate(
            ([0], np.cumsum(np.bincount(kinematic_world, minlength=self.worlds)))
        ).tolist()
        self.collider = NewtonCollider(
            self.newton_model, model, friction_cap=friction_cap, max_triangle_pairs=max_triangle_pairs
        )
        self.collider.world_collides = torch.ones(self.worlds, dtype=torch.bool, device=device)
        self.frame_orders = [rng.permutation(len(bank["x"])) for bank in self.bank]
        self.frame_hits = [np.zeros(len(bank["x"]), dtype=np.int64) for bank in self.bank]
        self.operating_hits = {}
        self.authored_resets = 0
        self.collider.friction_scale = torch.ones(self.worlds, device=device)
        self.sim = RigidSim(model, network, collider=self.collider, driver=self.driver)
        self.steps_left = torch.zeros(self.worlds, dtype=torch.int64)
        self.resets = 0
        self.failures_by_source = np.zeros(len(sources), dtype=np.int64)
        self.resets_by_source = np.zeros(len(sources), dtype=np.int64)

    def reset(self, worlds, horizons):
        """New start state, parameters and horizon for the given world indices."""
        sim, model, rng, device = self.sim, self.model, self.rng, self.model.world.device
        worlds = list(worlds)
        if not worlds:
            return

        def factor(spread):
            return float(np.exp(rng.uniform(-math.log(spread), math.log(spread))))

        def log_uniform(low, high):
            return float(np.exp(rng.uniform(math.log(low), math.log(high))))

        for world in worlds:
            source, bank = self.sources[self.world_source[world]], self.bank[self.world_source[world]]
            self.resets_by_source[self.world_source[world]] += 1
            s = self.world_source[world]
            slot = (self.resets_by_source[s] - 1) % len(self.frame_orders[s])
            if slot == 0:
                rng.shuffle(self.frame_orders[s])
            frame = int(self.frame_orders[s][slot])
            if "contacts_on" in bank:
                self.collider.world_collides[world] = bool(bank["contacts_on"][frame])
            self.frame_hits[self.world_source[world]][frame] += 1
            point = source.operating_point if rng.random() < self.authored_share else None
            speed = 1.0 if point else float(rng.uniform(0.5, 1.5))
            rows = slice(self.offsets[world], self.offsets[world + 1])
            sim.x[rows], sim.q[rows], sim.v[rows], sim.w[rows] = (
                bank["x"][frame],
                bank["q"][frame],
                speed * bank["v"][frame],
                speed * bank["w"][frame],
            )
            if "wrench" in bank:
                model.body_wrench[rows] = bank["wrench"][frame]
            # Kinematic bodies keep the velocity that they have in the bank.
            drive = slice(self.driver_offsets[world], self.driver_offsets[world + 1])
            if drive.stop > drive.start:
                bodies = self.driver.bodies[drive]
                self.driver.position[drive], self.driver.rotation[drive] = sim.x[bodies], sim.q[bodies]
                self.driver.amplitude[drive, 0, :3] = sim.v[bodies] / (2.0 * math.pi * DRIFT_FREQUENCY)
                self.driver.amplitude[drive, 0, 3:] = sim.w[bodies] / (2.0 * math.pi * DRIFT_FREQUENCY)
            if "anchor_x" in bank:
                joint_rows = slice(self.joint_offsets[world], self.joint_offsets[world + 1])
                model.joint_xp[joint_rows], model.joint_qp[joint_rows] = (
                    bank["anchor_x"][frame],
                    bank["anchor_q"][frame],
                )
            mass = 1.0 if point else log_uniform(*self.ranges["mass"])
            model.mass[rows], model.inertia[rows] = mass * self.base["mass"][rows], mass * self.base["inertia"][rows]
            k_lin, k_ang, k_contact = stiffness_rule(self.world_mass[world] * mass)
            values = {
                "k_lin": float(k_lin) * factor(self.spread),
                "k_ang": float(k_ang) * factor(self.spread),
                "k_contact": float(k_contact) * factor(self.spread),
            }
            for name, value in values.items():
                limits = self.ranges[name]
                values[name] = value if limits is None else min(max(value, limits[0]), limits[1])
            model.k_lin[world], model.k_ang[world], model.k_contact[world] = (
                values["k_lin"],
                values["k_ang"],
                values["k_contact"],
            )
            if model.kd_lin is not None:
                model.kd_lin[world], model.kd_ang[world], model.kd_contact[world] = sample_damping(
                    rng, self.ranges["damping"], self.ranges["damping_time"], **values
                )
            self.collider.friction_scale[world] = rng.uniform(*self.ranges["friction_scale"])
            dt_range = self.ranges["dt_range"]
            model.timestep[world] = float(rng.uniform(*dt_range) if dt_range else rng.choice(self.ranges["timesteps"]))
            dof = slice(self.dof_offsets[world], self.dof_offsets[world + 1])
            if dof.stop > dof.start:
                model.dof_target[dof] = bank["targets"][frame]
                single = self.single[dof]
                if source.kind == "scene":  # the gains of the example, times a random factor
                    model.dof_ke[dof], model.dof_kd[dof] = (
                        self.base["ke"][dof] * factor(2.0),
                        self.base["kd"][dof] * factor(2.0),
                    )
                    model.dof_armature[dof] = self.base["armature"][dof] * factor(2.0)
                else:  # a robot file: a position drive on all joints, or passive joints
                    angular = model.dof_angular[dof]
                    if rng.random() < 0.7:
                        ke = torch.where(angular, log_uniform(10.0, 2000.0), log_uniform(1.0e3, 1.0e5)) * single
                        kd = ke * log_uniform(0.005, 0.1)
                    else:
                        ke = torch.zeros_like(model.dof_ke[dof])
                        kd = single * (log_uniform(1.0e-3, 1.0) if rng.random() < 0.5 else 0.0)
                    model.dof_ke[dof], model.dof_kd[dof] = ke, kd
                    model.dof_armature[dof] = single * (log_uniform(1.0e-3, 0.1) if rng.random() < 0.5 else 0.0)
            sim.time[world] = 0.0
            sim.budget[world] = int(rng.choice(self.budgets))
            if point:
                self.authored_resets += 1
                sim.budget[world] = point["budget"]
                if dt_range is None:
                    model.timestep[world] = point["dt"]
                for field in ("k_lin", "k_ang", "k_contact", "kd_lin", "kd_ang", "kd_contact"):
                    getattr(model, field)[world] = point[field]
                self.collider.friction_scale[world] = 1.0
                model.dof_ke[dof], model.dof_kd[dof] = self.base["ke"][dof], self.base["kd"][dof]
                model.dof_armature[dof] = self.base["armature"][dof]
            key = (int(sim.budget[world]), round(float(model.timestep[world]), 4 if dt_range else 9))
            self.operating_hits[key] = self.operating_hits.get(key, 0) + 1
            self.steps_left[world] = int(rng.choice(horizons))
        mask = torch.zeros(model.worlds, dtype=torch.bool, device=device)
        mask[torch.as_tensor(worlds, device=device)] = True
        fresh_start(sim, mask)
        self.resets += len(worlds)


def fresh_start(sim: RigidSim, worlds: torch.Tensor):
    """After new states were written for `worlds` (bool [W]): a fresh optimizer state, joint coordinates read anew,
    and each rotation target moved to the turn count of its joint coordinate."""
    sim.restart(worlds)
