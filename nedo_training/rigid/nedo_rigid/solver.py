# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The training loop of NeDO rigid: one node per body and all vectors in the body frame.

The learned part of an iteration is a :class:`~nedo_rigid.optimizer.NeDORigidTraining`, the trainable form of the
rigid optimizer of ``SolverNeDO``. This module keeps the states of a batch of training worlds, builds the step
objective around them and applies the proposal of the optimizer.
"""

import math
from dataclasses import dataclass

import torch

from .baseline import baseline_features, inertia_position, inertia_rotation
from .energy import (
    StepContext,
    _wrap,
    body_gradient,
    continuous_coordinates,
    dahl_advance,
    dof_coordinates,
    dof_rates,
    energy,
    energy_terms,
    joint_coordinates,
    rod_strain,
)
from .lie import (
    quat_exp,
    quat_log,
    quat_mul,
    quat_normalize,
    quat_relative,
    quat_rotate,
    retract,
)
from .model import RigidModel
from .optimizer import NeDORigidTraining
from .state import History
from .training_graph import Replay, network_proposal


@dataclass
class Driver:
    """Prescribed smooth paths of the kinematic bodies: a sum of two sines per coordinate."""

    bodies: torch.Tensor  # [K]
    position: torch.Tensor  # [K, 3]
    rotation: torch.Tensor  # [K, 4]
    amplitude: torch.Tensor  # [K, 2, 6]: translation [m], then rotation vector [rad]
    frequency: torch.Tensor  # [K, 2, 6] in Hz
    phase: torch.Tensor  # [K, 2, 6]

    def pose(self, time: torch.Tensor):
        """Pose at `time` [K]. The pose at time zero is (position, rotation)."""
        angle = 2.0 * math.pi * self.frequency * time[:, None, None] + self.phase
        offset = (self.amplitude * (torch.sin(angle) - torch.sin(self.phase))).sum(1)
        return self.position + offset[:, :3], quat_normalize(quat_mul(self.rotation, quat_exp(offset[:, 3:])))

    def to(self, dtype) -> "Driver":
        return Driver(
            self.bodies,
            *[value.to(dtype) for value in (self.position, self.rotation, self.amplitude, self.frequency, self.phase)],
        )


POSE_GUESSES = ("full", "velocity", "adaptive-gravity")


class RigidSim:
    """A batch of worlds that advance together. State: centre-of-mass position `x`, rotation `q`,
    world linear velocity `v`, body-frame angular velocity `w`."""

    def __init__(
        self,
        model: RigidModel,
        network: NeDORigidTraining,
        *,
        collider=None,
        driver: Driver | None = None,
        iterations: int = 10,
    ):
        self.model, self.network, self.collider, self.driver = model, network, collider, driver
        self.graph_network = False
        self.network_replay = None
        self.objective = energy
        self.iterations = iterations
        self.object_count = int(model.object_ids.max().item()) + 1
        self.topology = network.topology(model)
        self.scale_ids = self.topology.group  # scale group of each body [N]
        self.scale_world = self.topology.group_world  # world of each scale group [G]
        bodies, device, dtype = model.bodies, model.world.device, model.mass.dtype
        self.x = torch.zeros((bodies, 3), device=device, dtype=dtype)
        self.q = torch.zeros((bodies, 4), device=device, dtype=dtype)
        self.q[:, 3] = 1.0
        self.v = torch.zeros((bodies, 3), device=device, dtype=dtype)
        self.pose_generator = None
        self.last_acceleration = torch.zeros_like(self.v)
        self.has_acceleration = torch.zeros(model.worlds, dtype=torch.bool, device=device)
        self.w = torch.zeros((bodies, 3), device=device, dtype=dtype)
        self.time = torch.zeros(model.worlds, device=device, dtype=dtype)
        self.history = self.initial_history()
        self.default_log = self.history.log_scale[0].clone()  # start log step scales [2]
        radius = math.log(network.scale_carry_ratio)
        self.min_carry_log = self.default_log - radius
        self.max_carry_log = self.default_log + radius
        # CUDA-graph replays of the step functions, by name; None: the functions run eagerly. See `use_graphs`.
        self.replays = None
        self.fuse = False
        self.candidate = self.context = self.pending = None
        self.dof_value = None
        # (bodies, x, q): the pose that kinematic bodies take at the end of the next step. None: they do not move.
        self.kinematic_target = None
        # Dahl friction state of the rod joints: (strain, strain change, stress) [R, 3] at the end of the last step.
        self.dahl = None
        # Worlds can have different iteration budgets, so each world counts its own iterations.
        self.iteration = torch.zeros(model.worlds, dtype=torch.int64, device=device)
        self.budget = torch.full((model.worlds,), iterations, dtype=torch.int64, device=device)
        # A frozen world gets no update until its next reset (set after a non-finite proposal).
        self.frozen = torch.zeros(model.worlds, dtype=torch.bool, device=device)
        self.contact_scale = 1.0
        self.position_limit = 1.0e3  # [m] see `iterate`

    def initial_history(self) -> History:
        model = self.model
        zeros = torch.zeros((model.bodies, 6), device=model.world.device, dtype=model.mass.dtype)
        log_scale = zeros.new_tensor([self.network.initial_scale, self.network.initial_rotational_scale]).log()
        window = self.network.history_window
        older = zeros.new_zeros((model.bodies, 12 * (window - 1))) if window > 1 else None
        return History(zeros, zeros.clone(), log_scale.expand(len(self.scale_world), 2).clone(), older)

    def reset_history(self, worlds: torch.Tensor):
        """Fresh optimizer state for the given worlds (bool [W])."""
        self.history = self.fresh_history(self.history, worlds)

    def fresh_history(self, history: History, worlds: torch.Tensor) -> History:
        """`history` with the start values in the given worlds (bool [W])."""
        bodies = worlds[self.model.world][:, None]
        zero = history.last_gradient.new_zeros(())
        return History(
            torch.where(bodies, zero, history.last_gradient),
            torch.where(bodies, zero, history.last_update),
            torch.where(worlds[self.scale_world][:, None], self.default_log, history.log_scale),
            None if history.older is None else torch.where(bodies, zero, history.older),
        )

    @staticmethod
    def transport_history(history, old_q, new_q):
        """Express every stored vector in the candidate body's new coordinate frame."""
        relative = quat_relative(new_q, old_q)

        def rotate(value):
            vectors = value.reshape(len(relative), -1, 3)
            return quat_rotate(relative[:, None], vectors).reshape_as(value)

        return History(
            rotate(history.last_gradient),
            rotate(history.last_update),
            history.log_scale,
            None if history.older is None else rotate(history.older),
        )

    def sample_training_initializations(self, seed: int):
        """Draw one uniform pose guess per world when it starts a physical step."""
        self.pose_generator = torch.Generator(device=self.x.device).manual_seed(seed)
        self.pose_counts = torch.zeros(len(POSE_GUESSES), dtype=torch.long, device=self.x.device)

    def use_graphs(self, *, fuse: bool = False):
        """Replay the start and the end of a time step as CUDA graphs from now on. `fuse`: compile them first."""
        self.replays, self.fuse = {}, fuse

    def run(self, name, function, state, *options):
        """`function(*options, state)`, eagerly or as the replay of a CUDA graph. `state` and the result are dicts
        of tensors; `options` are values that select a code path, so each combination has its own graph."""
        if self.replays is None:
            return function(*options, state)
        key = (name, *options, *state)
        if key not in self.replays:
            self.replays[key] = Replay(lambda tensors: function(*options, tensors), state, fuse=self.fuse)
        return self.replays[key](state)

    @torch.no_grad()
    def prepare(self, worlds: torch.Tensor | None = None, *, pose_guess: str | None = None):
        """Start a time step at the inertial pose and detect the contacts of this step.

        `worlds` (bool [W]) limits this to some worlds; the others stay inside their current step."""
        model = self.model
        mode = self.network.pose_guess if pose_guess is None else pose_guess
        if mode != "mixed" and mode not in POSE_GUESSES:
            raise ValueError(f"Unknown pose initialization {mode!r}")
        every = worlds is None or self.context is None
        state = {"selected": torch.ones_like(self.frozen) if every else worlds}
        if mode == "mixed":
            if self.pose_generator is None:
                mode = "full"  # deterministic inference default
            else:
                state["modes"] = torch.randint(
                    len(POSE_GUESSES), (model.worlds,), device=self.x.device, generator=self.pose_generator
                )
        old = self.context
        state.update(
            x=self.x,
            q=self.q,
            v=self.v,
            w=self.w,
            time=self.time,
            last_acceleration=self.last_acceleration,
            has_acceleration=self.has_acceleration,
            **self.history.tensors("history_"),
        )
        # Before the first step every world is selected, so the values of the old step are not read.
        state["candidate_x"], state["candidate_q"] = self.candidate if self.candidate is not None else (self.x, self.q)
        state.update(target_x=self.x, target_q=self.q, start_x=self.x, start_q=self.q) if old is None else state.update(
            target_x=old.target_x, target_q=old.target_q, start_x=old.start_x, start_q=old.start_q
        )
        if len(model.dof_joint):
            # `dof_value` follows each joint coordinate without the jump at 180 degrees. A caller may set it before the
            # first step when a joint starts beyond half a turn. NaN marks a coordinate that starts anew.
            nan = model.dof_ke.new_full((len(model.dof_joint),), torch.nan)
            state["dof_value"] = nan if self.dof_value is None else self.dof_value
            state["start_dof"], state["start_dof_rate"] = (
                (nan, nan) if old is None else (old.start_dof, old.start_dof_rate)
            )
        if self.kinematic_target is not None or model.rod_dahl_eps is not None:
            out = self.start_step(mode, state)  # these read values that change outside the model: no graph
        else:
            out = self.run("start", self.start_step, state, mode)
        self.dof_value = out.get("dof_value")
        self.history = History.from_tensors(out, "history_")
        if "pose_counts" in out:
            self.pose_counts += out["pose_counts"]
        rod_stress = None
        if model.rod_dahl_eps is not None:
            assert worlds is None, "Dahl friction: all worlds step together"
            # Newton's rule: the strain at the step start, with the kinematic bodies already at their new pose.
            moved = model.kinematic[:, None] & ~self.fixed_bodies()[:, None]
            strain = rod_strain(
                model, torch.where(moved, out["target_x"], self.x), torch.where(moved, out["target_q"], self.q)
            )[:, 3:]
            if self.dahl is None:
                self.dahl = (strain, torch.zeros_like(strain), torch.zeros_like(strain))
            last_strain, last_change, stress = self.dahl
            limit = model.rod_ke[:, 3:] * model.rod_dahl_eps[:, None]
            change = strain - last_strain
            change = torch.cat((change[:, :2], _wrap(change[:, 2:])), -1)
            rod_stress = dahl_advance(change, last_change, stress, limit, model.rod_dahl_tau[:, None])
            rod_stress = torch.maximum(torch.minimum(rod_stress, limit), -limit)
        pose_x, pose_q = out["candidate_x"], out["candidate_q"]
        contacts = None
        if self.collider is not None:
            contacts = self.collider.detect(pose_x, pose_q)
            if not every:
                keep = (~worlds[old.contacts.world]).nonzero().flatten()
                take = worlds[contacts.world].nonzero().flatten()
                contacts = type(contacts)(
                    *[
                        None if a is None or b is None else torch.cat((a[keep], b[take]))
                        for a, b in zip(vars(old.contacts).values(), vars(contacts).values(), strict=False)
                    ]
                )
        self.context = StepContext(
            out["target_x"],
            out["target_q"],
            out["start_x"],
            out["start_q"],
            contacts,
            self.contact_scale,
            out.get("start_dof"),
            out.get("start_dof_rate"),
            rod_stress,
            True,
        )
        self.candidate = (pose_x, pose_q)
        if every:
            self.iteration.zero_()
        else:
            self.iteration[worlds] = 0

    @torch.no_grad()
    def restart(self, worlds: torch.Tensor, drive=None):
        """After new states were written for `worlds` (bool [W]): a fresh optimizer state, joint coordinates read
        anew, and each rotation target moved to the turn count of its joint coordinate.

        `drive` (offset [D], mask [D]): first put the drive target of the masked coordinates of these worlds at the
        new coordinate plus the offset, inside the joint limits."""
        model = self.model
        state = dict(
            selected=worlds,
            has_acceleration=self.has_acceleration,
            frozen=self.frozen,
            **self.history.tensors("history_"),
        )
        if len(model.dof_joint):
            state.update(x=self.x, q=self.q, dof_target=model.dof_target)
            if self.dof_value is not None:
                state["dof_value"] = self.dof_value
            if drive is not None:
                state["drive_offset"], state["drive_mask"] = drive
        out = self.run("restart", self.restart_state, state)
        self.history = History.from_tensors(out, "history_")
        self.has_acceleration, self.frozen = out["has_acceleration"], out["frozen"]
        if "dof_target" in out:
            model.dof_target.copy_(out["dof_target"])  # the model keeps its storage: graphs read it in place
        if "dof_value" in out:
            self.dof_value = out["dof_value"]

    def restart_state(self, state):
        """`restart` as a function of tensors with fixed shapes."""
        model, selected = self.model, state["selected"]
        out = dict(
            has_acceleration=state["has_acceleration"] & ~selected,
            frozen=state["frozen"] & ~selected,
            **self.fresh_history(History.from_tensors(state, "history_"), selected).tensors("history_"),
        )
        if "dof_target" in state:
            dofs = selected[model.joint_world[model.dof_joint]]
            raw = dof_coordinates(model, *joint_coordinates(model, state["x"], state["q"]))
            target = state["dof_target"]
            if "drive_offset" in state:
                held = torch.maximum(torch.minimum(raw + state["drive_offset"], model.dof_hi), model.dof_lo)
                target = torch.where(dofs & state["drive_mask"], held, target)
            turn = 2.0 * math.pi
            near = raw + torch.remainder(target - raw + math.pi, turn) - math.pi
            out["dof_target"] = torch.where(dofs & model.dof_angular, near, target)
            if "dof_value" in state:
                out["dof_value"] = torch.where(dofs, torch.nan, state["dof_value"])
        return out

    def fixed_bodies(self):
        """Kinematic bodies that keep their pose over a step: those without a driver and without a target."""
        fixed = self.model.kinematic
        for bodies in ([] if self.driver is None else [self.driver.bodies]) + (
            [] if self.kinematic_target is None else [self.kinematic_target[0]]
        ):
            fixed = fixed.index_fill(0, bodies, False)  # no host value: a CUDA graph can record it
        return fixed

    def start_step(self, mode, state):
        """The start of a time step for the worlds `selected`, as a function of tensors with fixed shapes.

        `state`: the sim state, the history, the candidate pose and the context of the running step. Returns the
        context tensors, the candidate pose, the history and the joint coordinates with the new step in the
        selected worlds and the running step in the others."""
        model = self.model
        x, q, v, w, selected = state["x"], state["q"], state["v"], state["w"], state["selected"]
        body = selected[model.world][:, None]
        h = model.timestep[model.world][:, None]
        # The target always includes the full load. Only the initial iterate depends on mode.
        gravity = model.gravity[model.world]
        target_x = inertia_position(model, x, v, h, gravity)
        target_q = inertia_rotation(model, q, w, h, model.body_wrench)
        if self.driver is not None:
            driver = self.driver
            kin_x, kin_q = driver.pose((state["time"] + model.timestep)[model.world[driver.bodies]])
            target_x[driver.bodies], target_q[driver.bodies] = kin_x, kin_q
        if self.kinematic_target is not None:
            bodies, kin_x, kin_q = self.kinematic_target
            target_x[bodies], target_q[bodies] = kin_x, kin_q
        fixed = self.fixed_bodies()[:, None]
        target_x, target_q = torch.where(fixed, x, target_x), torch.where(fixed, q, target_q)
        out = {}
        if "dof_value" in state:
            linear, angular = joint_coordinates(model, x, q)
            raw = dof_coordinates(model, linear, angular)
            last = state["dof_value"]
            fresh = torch.isnan(last)
            previous = torch.where(fresh, raw, last)
            current = continuous_coordinates(model, raw, previous)
            world = model.joint_world[model.dof_joint]
            dofs = selected[world]
            rate = (current - previous) / model.timestep[world]
            if model.dof_armature is not None:
                rate = torch.where(fresh, dof_rates(model, x, q, v, w, angular), rate)
            out["dof_value"] = torch.where(dofs, current, last)
            out["start_dof"] = torch.where(dofs, current, state["start_dof"])
            out["start_dof_rate"] = torch.where(dofs, rate, state["start_dof_rate"])
        history = History.from_tensors(state, "history_")
        scales = selected[self.scale_world, None]
        policy = self.network.step_history
        if policy == "reset-scale":
            history.log_scale = torch.where(scales, self.default_log, history.log_scale)
        elif policy != "carry":
            previous = history.log_scale
            history = self.fresh_history(history, selected)
            if policy == "keep-scale":
                history.log_scale = previous
        bounded = torch.clamp(history.log_scale, self.min_carry_log, self.max_carry_log)
        history.log_scale = torch.where(scales, bounded, history.log_scale)
        modes = None
        if "modes" in state:
            out["pose_counts"] = torch.stack(
                [(selected & (state["modes"] == i)).sum() for i in range(len(POSE_GUESSES))]
            )
            modes = state["modes"][model.world, None]
        guess_x, guess_q = target_x, target_q
        moving = ~model.kinematic[:, None]
        if mode in ("adaptive-gravity", "mixed"):
            denom = gravity.square().sum(-1, keepdim=True)
            fraction = (state["last_acceleration"] * gravity).sum(-1, keepdim=True) / torch.where(denom > 0, denom, 1)
            weight = torch.where(state["has_acceleration"][model.world, None], fraction.clamp(0, 1), 1)
            adaptive = moving if modes is None else moving & (modes == POSE_GUESSES.index("adaptive-gravity"))
            guess_x = torch.where(adaptive, inertia_position(model, x, v, h, weight * gravity), target_x)
        if mode in ("velocity", "mixed"):
            # SolverNeDO still integrates gyroscopic spin for a velocity-only start.
            velocity_x, velocity_q = x + h * v, target_q
            if model.body_wrench is not None:
                velocity_q = inertia_rotation(model, q, w, h, None)
            velocity = moving if modes is None else moving & (modes == POSE_GUESSES.index("velocity"))
            guess_x = torch.where(velocity, velocity_x, guess_x)
            guess_q = torch.where(velocity, velocity_q, guess_q)
        old_q = state["candidate_q"]
        # Reset worlds may have been teleported. Their history is already zero.
        history = self.transport_history(history, old_q, torch.where(body, guess_q, old_q))
        out.update(
            target_x=torch.where(body, target_x, state["target_x"]),
            target_q=torch.where(body, target_q, state["target_q"]),
            start_x=torch.where(body, x, state["start_x"]),
            start_q=torch.where(body, q, state["start_q"]),
            candidate_x=torch.where(body, guess_x, state["candidate_x"]),
            candidate_q=torch.where(body, guess_q, old_q),
            **history.tensors("history_"),
        )
        return out

    def features(self, gradient):
        model = self.model
        return baseline_features(gradient, self.history, model.kinematic, model.object_ids, self.object_count)

    def proposal(self, x, q, context, history, frozen, objective=energy, rule=None):
        """One optimizer iteration as a function of tensors: the candidate pose, the step context, the history and
        the frozen flag of each world. No step reads the host and every shape is fixed, so a CUDA graph can replay it.

        `rule` replaces `update_rule`, for a compiled form of it.

        Returns the objective after the update per world (with autograd on it carries the gradient to the network
        weights), a validity flag per world, the objective before the update, the proposed pose (x, q) and the
        four tensors of the history that follows, in the frame of the proposed pose."""
        gradient, before = body_gradient(self.model, x, q, context, objective)
        tensors = [value for value in vars(history).values() if value is not None]
        new_x, new_q, bodies_valid, *next_history = (rule or self.update_rule)(gradient, x, q, frozen, *tensors)
        after = objective(self.model, new_x, new_q, context)
        valid = torch.isfinite(after) & bodies_valid
        if history.older is None:
            next_history.append(None)
        return (after, valid, before, new_x.detach(), new_q.detach(), *next_history)

    def update_rule(self, gradient, x, q, frozen, last_gradient, last_update, log_scale, older=None):
        """From the gradient at the candidate pose to the proposed pose: the features, the network and the step.

        Returns the proposed pose (x, q), which carries the gradient to the network weights, a flag per world that
        every body got a finite step inside the position limit, and the tensors of the history that follows."""
        model = self.model
        history = History(last_gradient, last_update, log_scale, older)
        features, raw_gradient = baseline_features(
            gradient, history, model.kinematic, model.object_ids, self.object_count
        )
        if self.graph_network:
            direction, log_scale = network_proposal(self, features, history.log_scale)
        else:
            direction, log_scale = self.network.propose(features, history.log_scale, self.topology)
        direction = direction.masked_fill((model.kinematic | frozen[model.world])[:, None], 0.0)
        body_log_scale = log_scale[self.scale_ids].repeat_interleave(3, dim=-1)
        scale = body_log_scale.exp()
        update = scale * direction
        new_x, new_q = retract(x, q, update)
        stored_update = direction.detach()
        # A body that leaves the position limit makes its world invalid, like a non-finite update. Far-away bodies
        # also break the collision detection: at 1e12 m all bodies overlap in float32 and the contact count explodes.
        body_ok = torch.isfinite(update).all(-1) & ~(new_x.abs().amax(-1) > self.position_limit)
        body_ok &= (torch.isfinite(scale) & torch.isfinite(body_log_scale) & torch.isfinite(stored_update)).all(-1)
        bodies_valid = torch.segment_reduce(body_ok.to(x.dtype), "min", lengths=model.lengths, unsafe=True).bool()
        following = self.transport_history(
            History(raw_gradient, stored_update, log_scale.detach(), history.shifted()), q, new_q.detach()
        )
        return (new_x, new_q, bodies_valid, *(value for value in vars(following).values() if value is not None))

    def iterate(self):
        """One optimizer iteration. Returns the objective after the update per world and a validity flag per world.
        With autograd on, the objective carries the gradient to the network weights."""
        after, valid, self.before, new_x, new_q, *history = self.proposal(
            *self.candidate, self.context, self.history, self.frozen, self.objective
        )
        self.pending = (new_x, new_q, History(*history))
        return after, valid

    @torch.no_grad()
    def accept(self, valid: torch.Tensor | None = None):
        """Take the proposed update. A world with a non-finite proposal keeps its pose, gets a fresh optimizer
        state and is frozen until its next reset."""
        new_x, new_q, self.history = self.pending
        if valid is not None and not bool(valid.all()):
            bad = ~valid
            body = bad[self.model.world][:, None]
            new_x, new_q = torch.where(body, self.candidate[0], new_x), torch.where(body, self.candidate[1], new_q)
            self.reset_history(bad)
            self.frozen |= bad
        self.candidate = (new_x, new_q)
        self.pending = None
        self.iteration += 1

    @torch.no_grad()
    def finish(self, worlds: torch.Tensor | None = None):
        """End the time step of all worlds, or of the given worlds (bool [W])."""
        model = self.model
        new_x, new_q = self.candidate
        if model.rod_dahl_eps is not None:
            last_strain, last_change, stress = self.dahl
            strain = rod_strain(model, new_x, new_q)[:, 3:]
            change = strain - last_strain
            change = torch.cat((change[:, :2], _wrap(change[:, 2:])), -1)
            limit = model.rod_ke[:, 3:] * model.rod_dahl_eps[:, None]
            self.dahl = (strain, change, dahl_advance(change, last_change, stress, limit, model.rod_dahl_tau[:, None]))
        state = {
            "selected": torch.ones_like(self.frozen) if worlds is None else worlds,
            "new_x": new_x,
            "new_q": new_q,
            "x": self.x,
            "q": self.q,
            "v": self.v,
            "w": self.w,
            "time": self.time,
            "last_acceleration": self.last_acceleration,
            "has_acceleration": self.has_acceleration,
        }
        out = self.run("end", self.end_step, state)
        self.x, self.q, self.v, self.w, self.time = out["x"], out["q"], out["v"], out["w"], out["time"]
        self.last_acceleration, self.has_acceleration = out["last_acceleration"], out["has_acceleration"]

    def end_step(self, state):
        """The end of a time step for the worlds `selected`, as a function of tensors with fixed shapes: the new
        pose becomes the state, and the velocities follow from the motion over the step."""
        model = self.model
        selected, new_x, new_q, x, q = state["selected"], state["new_x"], state["new_q"], state["x"], state["q"]
        h = model.timestep[model.world][:, None]
        v = (new_x - x) / h
        body = selected[model.world][:, None]
        turn = quat_relative(q, new_q)
        # Newton differences the accepted orientations. The same rotation axis is
        # expressed here in body coordinates because the trainer stores body spin.
        w = quat_log(turn) / h
        return {
            "x": torch.where(body, new_x, x),
            "q": torch.where(body, new_q, q),
            "v": torch.where(body, v, state["v"]),
            "w": torch.where(body, w, state["w"]),
            "time": torch.where(selected, state["time"] + model.timestep, state["time"]),
            "last_acceleration": torch.where(body, (v - state["v"]) / h, state["last_acceleration"]),
            "has_acceleration": state["has_acceleration"] | selected,
        }

    @torch.no_grad()
    def step(self, iterations: int | None = None, *, pose_guess: str | None = None):
        """One time step of all worlds for inference. Returns the objective per world after the last iteration."""
        self.prepare(pose_guess=pose_guess)
        for _ in range(self.iterations if iterations is None else iterations):
            after, valid = self.iterate()
            if not valid.all():
                raise FloatingPointError("invalid rigid neural proposal")
            self.accept()
        self.finish()
        return after

    def terms(self):
        x, q = self.candidate
        return energy_terms(self.model, x, q, self.context)
