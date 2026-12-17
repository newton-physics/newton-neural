# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CUDA graphs for the rigid training objective and its backward pass."""

import time
from dataclasses import replace

import torch

from .energy import Contacts, _body_terms, _contact_terms, energy
from .state import History


class _ContactGraph:
    """Stage A7 contact rows for the current step. Grow capacity on demand."""

    def __init__(self):
        self.capacity = 0
        self.count = 0
        self.source = None
        self.scale = None
        self.fields = ()

    def terms(self, model, x, q, step):
        source = step.contacts
        if source is None or not len(source.world):
            return ()
        if not step.margin_contact:
            return tuple(_contact_terms(model, x, q, step).values())

        count = len(source.world)
        fields = (
            self.fields
            if source is self.source
            else tuple(name for name, value in vars(source).items() if value is not None)
        )
        if count > self.capacity or fields != self.fields:
            block = 256 if count > 256 else 32
            self.capacity = ((count + block - 1) // block) * block
            self.fields = fields
            buffers = {}
            # Two static world endpoints and zero margin give padding zero energy and force.
            for name in fields:
                value = getattr(source, name)
                fill = model.bodies if name in ("body0", "body1") else 0
                buffers[name] = value.new_full((self.capacity, *value.shape[1:]), fill)
            self.rows = replace(source, **buffers)
            self.count = 0
            self.source = None
            self.scale_buffer = x.new_tensor(step.contact_scale)
            self.scale = step.contact_scale
            template = replace(step, contacts=self.rows, contact_scale=self.scale_buffer)

            def evaluate(pos, rot, start_x, start_q):
                ctx = replace(template, start_x=start_x, start_q=start_q)
                return tuple(_contact_terms(model, pos, rot, ctx).values())

            sample = (
                x.detach().clone().requires_grad_(),
                q.detach().clone().requires_grad_(),
                step.start_x.clone(),
                step.start_q.clone(),
            )
            self.replay = torch.cuda.make_graphed_callables(evaluate, sample, num_warmup_iters=1)

        if source is not self.source:
            for name in fields:
                dest = getattr(self.rows, name)
                dest[:count].copy_(getattr(source, name))
                if count < self.count:
                    dest[count : self.count].fill_(model.bodies if name in ("body0", "body1") else 0)
            self.source = source
            self.count = count
        if step.contact_scale != self.scale:
            self.scale_buffer.fill_(step.contact_scale)
            self.scale = step.contact_scale
        return self.replay(x, q, step.start_x, step.start_q)


def capture_training_energy(sim, *, graph_contacts=True):
    """Reuse the eager FP32 kernels and their backward pass across solver iterations.

    The pool updates model tensors in place at reset. Context and candidate tensors
    change storage at prepare/accept, so they are explicit replay inputs. The trainer
    consumes each pose's backward before evaluating the next pose on this pool.
    """
    model, context = sim.model, sim.context
    fields = [
        name
        for name in ("target_x", "target_q", "start_x", "start_q", "start_dof", "start_dof_rate", "rod_stress")
        if getattr(context, name) is not None
    ]
    # Body topology is fixed. Contact capacity can change independently.
    template = replace(context, contacts=None)

    def fixed_terms(x, q, *values):
        step = replace(template, **dict(zip(fields, values, strict=True)))
        return tuple(_body_terms(model, x, q, step).values())

    sample = tuple(t.detach().clone().requires_grad_() for t in sim.candidate)
    sample += tuple(getattr(context, name).clone() for name in fields)
    replay = torch.cuda.make_graphed_callables(fixed_terms, sample, num_warmup_iters=1)

    contacts = _ContactGraph() if graph_contacts else None

    def objective(model, x, q, step):
        body = replay(x, q, *(getattr(step, name) for name in fields))
        contact = (
            contacts.terms(model, x, q, step) if contacts is not None else _contact_terms(model, x, q, step).values()
        )
        return torch.stack((*body, *contact)).sum(0)

    return objective


class _TrainingNetwork(torch.nn.Module):
    """Bind the fixed topology of a pool to the optimizer whose parameters autograd must see."""

    def __init__(self, sim):
        super().__init__()
        self.net = sim.network
        self.topology = sim.topology

    def forward(self, features, log_scale):
        return self.net.propose(features, log_scale, self.topology)


def network_proposal(sim, features, log_scale):
    graph = sim.network_replay
    if graph is None or graph.net is not sim.network:
        graph = _TrainingNetwork(sim)
        sim.network_replay = torch.cuda.make_graphed_callables(
            graph, (features.detach().clone(), log_scale.detach().clone()), num_warmup_iters=2
        )
    return sim.network_replay(features, log_scale)


class Replay:
    """A function from a dict of tensors to a dict of tensors, without autograd, recorded once in a CUDA graph.

    The function may read tensors that the caller writes in place between replays, such as the model. Each call
    copies its inputs into fixed buffers, replays the graph and returns copies of the outputs, so the caller owns
    what it gets, as it does with the eager function. `fuse` compiles the function before the capture."""

    def __init__(self, function, state, *, fuse=False):
        if fuse:
            function = torch.compile(function, fullgraph=True)
        self.inputs = {name: value.clone() for name, value in state.items()}
        with torch.no_grad():
            for _ in range(2):  # lazy initialisations must not land in the capture
                function(self.inputs)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.outputs = function(self.inputs)

    def __call__(self, state):
        torch._foreach_copy_(list(self.inputs.values()), [state[name] for name in self.inputs])
        self.graph.replay()
        return {name: value.clone() for name, value in self.outputs.items()}


_CONTEXT_TENSORS = ("target_x", "target_q", "start_x", "start_q", "start_dof", "start_dof_rate")


class UpdateGraph:
    """One training iteration of a pool in two CUDA graphs: the proposal of `RigidSim.proposal`, then the gradient
    of its summed objective with respect to the weights.

    A replay launches no kernel from Python, so the host cost of an iteration no longer grows with its number of
    tensor operations. The graphs read the weights and the model tensors where they are: the weight optimizers
    and the pool reset write both in place. The candidate pose, the history and the frozen flags change storage
    between iterations, so each replay copies them into fixed buffers. The step context and its contacts change
    only when a time step starts; `load` copies them then. Contact rows are padded to a fixed capacity with rows
    that give no energy and no force; a longer contact list captures the graphs again.

    The backward graph runs before the host knows whether the proposal is valid. The caller reads the validity
    once and drops the gradient of an invalid update.
    """

    def __init__(self, sim, *, fuse=False):
        """`fuse`: compile the objective and the update rule with `torch.compile` before the capture. The graphs
        then hold a few fused kernels in place of thousands of small ones. The fused kernels round float32
        differently from the eager kernels."""
        if sim.graph_network or sim.context.rod_stress is not None or not sim.context.margin_contact:
            raise ValueError("the update graph covers the A7 objective with an eager network")
        self.sim = sim
        self.objective, self.rule = energy, None
        if fuse:
            self.objective = torch.compile(energy, fullgraph=True)
            self.rule = torch.compile(sim.update_rule, fullgraph=True)
        self.parameters = tuple(sim.network.network.parameters())

        def clone(value):
            return None if value is None else value.detach().clone()

        self.x, self.q = (clone(value) for value in sim.candidate)
        self.history = History(*(clone(value) for value in vars(sim.history).values()))
        self.frozen = clone(sim.frozen)
        self.inputs = [
            self.x,
            self.q,
            self.frozen,
            *(value for value in vars(self.history).values() if value is not None),
        ]
        self.context = self.loaded = None
        self.capacity = self.count = self.captures = 0
        self.capture_log = []  # one entry per capture: contact count, row capacity, duration [s]
        self.fields = self.tensors = ()
        self.load(sim.context)

    def load(self, context):
        """Copy a new step context into the buffers of the graphs."""
        contacts = context.contacts
        count = 0 if contacts is None else len(contacts.world)
        fields = () if contacts is None else tuple(name for name, value in vars(contacts).items() if value is not None)
        tensors = tuple(name for name in _CONTEXT_TENSORS if getattr(context, name) is not None)
        capture = self.context is None or count > self.capacity or fields != self.fields or tensors != self.tensors
        if capture:
            rows = None
            if contacts is not None:
                # Half as many spare rows: the contact count of a pool moves, a capture costs many replays (seconds
                # with compiled kernels), and a padding row costs next to nothing.
                self.capacity = max(256, -(-count * 3 // 2 // 32) * 32)
                # Two static world endpoints and zero margin give padding zero energy and force.
                rows = Contacts(
                    **{
                        name: getattr(contacts, name).new_full(
                            (self.capacity, *getattr(contacts, name).shape[1:]), self._padding(name)
                        )
                        for name in fields
                    }
                )
            self.scale = context.target_x.new_tensor(float(context.contact_scale))
            self.scale_value = float(context.contact_scale)
            self.context = replace(
                context,
                contacts=rows,
                contact_scale=self.scale,
                **{name: getattr(context, name).clone() for name in tensors},
            )
            self.fields, self.tensors, self.count = fields, tensors, 0
        torch._foreach_copy_(
            [getattr(self.context, name) for name in tensors], [getattr(context, name) for name in tensors]
        )
        for name in fields:
            rows = getattr(self.context.contacts, name)
            rows[:count].copy_(getattr(contacts, name))
            if count < self.count:
                rows[count : self.count].fill_(self._padding(name))
        self.count, self.loaded = count, context
        if capture:
            started = time.perf_counter()
            self._capture()
            self.capture_log.append(
                {"contacts": count, "capacity": self.capacity, "seconds": round(time.perf_counter() - started, 2)}
            )

    def _padding(self, name):
        return self.sim.model.bodies if name in ("body0", "body1") else 0

    def _capture(self):
        sim = self.sim

        def run():
            with torch.enable_grad():
                outputs = sim.proposal(
                    self.x, self.q, self.context, self.history, self.frozen, self.objective, self.rule
                )
                return outputs, outputs[0].sum()

        for _ in range(2):  # lazy initialisations must not land in the capture
            torch.autograd.grad(run()[1], self.parameters)
        # An autograd graph of the caller that is still alive holds the weights on the stream of its own
        # iteration; the capture takes them on its stream.
        torch.autograd.graph.set_override_stale_capture_stream(True)
        self.forward_graph, self.backward_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.forward_graph):
            outputs, total = run()
        with torch.cuda.graph(self.backward_graph, pool=self.forward_graph.pool()):
            self.gradients = torch.autograd.grad(total, self.parameters)
        self.outputs = tuple(None if value is None else value.detach() for value in outputs)
        self.captures += 1

    def forward(self):
        """The iteration of `RigidSim.iterate` from the state of the sim: (objective after the update, validity),
        each per world. The tensors are buffers of the graph; the next replay writes them again."""
        sim = self.sim
        if sim.context is not self.loaded:
            self.load(sim.context)
        if float(sim.context.contact_scale) != self.scale_value:
            self.scale_value = float(sim.context.contact_scale)
            self.scale.fill_(self.scale_value)
        history = [value for value in vars(sim.history).values() if value is not None]
        torch._foreach_copy_(self.inputs, [*sim.candidate, sim.frozen, *history])
        self.forward_graph.replay()
        after, valid, sim.before, new_x, new_q, *history = self.outputs
        # The sim keeps its pending state across the next replay, so it gets its own tensors.
        sim.pending = (
            new_x.clone(),
            new_q.clone(),
            History(*(None if value is None else value.clone() for value in history)),
        )
        return after, valid

    def backward(self):
        """Gradient of the summed objective of the last `forward` with respect to each weight, as buffers of the
        graph."""
        self.backward_graph.replay()
        return self.gradients
