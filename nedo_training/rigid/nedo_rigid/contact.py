# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Collision detection by Newton's collision pipeline, once per time step."""

import newton
import torch
import warp as wp

from .energy import Contacts
from .lie import quat_rotate
from .model import RigidModel


class NewtonCollider:
    def __init__(
        self,
        newton_model,
        model: RigidModel,
        *,
        rigid_contact_max: int | None = None,
        friction_cap: float | None = None,
        max_triangle_pairs: int | None = None,
        authored_materials: bool = False,
    ):
        """`friction_cap`: when set, each contact takes Newton's friction of its shape pair (the geometric mean of the
        two shape values), limited to this value. When None, the contacts use the friction of their world."""
        self.model = model
        # `max_triangle_pairs`: Newton's buffer for mesh contacts (default 1e6); a large batch of worlds with meshes
        # needs more.
        options = {} if max_triangle_pairs is None else {"max_triangle_pairs": max_triangle_pairs}
        self.pipeline = newton.CollisionPipeline(newton_model, rigid_contact_max=rigid_contact_max, **options)
        self.contacts = self.pipeline.contacts()
        self.state = newton_model.state()
        device = model.world.device
        self.shape_body = torch.as_tensor(newton_model.shape_body.numpy(), dtype=torch.int64, device=device)
        self.body_q = wp.to_torch(self.state.body_q)
        self.shape_ke = self.shape_kd = None
        if authored_materials:
            self.shape_ke = wp.to_torch(newton_model.shape_material_ke).to(device)
            self.shape_kd = wp.to_torch(newton_model.shape_material_kd).to(device)
            friction_cap = float("inf")
        self.world_collides = None
        self.shape_friction = None
        self.friction_scale = None  # [W]: a factor on the pair friction of each world (training)
        self.keep_last = False  # keep a CPU copy of the last poses given to Newton (to study a fault in its kernels)
        self.last_body_q = None
        if friction_cap is not None:
            self.shape_friction = torch.as_tensor(
                newton_model.shape_material_mu.numpy(), dtype=model.mass.dtype, device=device
            )
            self.friction_cap = friction_cap
        self.graph = None

    def use_graph(self):
        """Record Newton's collision pass in a Warp CUDA graph. The pass is a fixed sequence of kernels over buffers of
        fixed capacity, so one replay does the work of the many kernel launches from Python."""
        device = self.state.body_q.device
        if not device.is_cuda:
            return
        self.pipeline.collide(self.state, self.contacts)  # loads the kernels and sizes the buffers before the capture
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            self.pipeline.collide(self.state, self.contacts)
        self.graph = capture.graph

    @torch.no_grad()
    def detect(self, x: torch.Tensor, q: torch.Tensor) -> Contacts:
        model = self.model
        self.body_q[:, :3] = (x - quat_rotate(q, model.com)).float()
        self.body_q[:, 3:] = q.float()
        if self.keep_last:
            self.last_body_q = self.body_q.cpu().numpy().copy()
        if self.graph is None:
            self.pipeline.collide(self.state, self.contacts)
        else:
            wp.capture_launch(self.graph)
        return self.unpack(self.contacts, x.dtype)

    def unpack(self, contacts, dtype):
        """Read frozen contact geometry and the authored material of each contacting pair."""
        model, bodies = self.model, self.model.bodies
        count = int(contacts.rigid_contact_count.numpy()[0])
        if count > contacts.rigid_contact_max:
            raise RuntimeError(f"Contact buffer overflow: {count} > {contacts.rigid_contact_max}")

        def read(name):
            value = wp.to_torch(getattr(contacts, name))[:count].clone()
            return value.to(dtype) if value.is_floating_point() else value

        shape0, shape1 = read("rigid_contact_shape0").long(), read("rigid_contact_shape1").long()
        body0, body1 = self.shape_body[shape0], self.shape_body[shape1]
        friction = None
        if self.shape_friction is not None:
            friction = (
                (self.shape_friction[shape0] * self.shape_friction[shape1])
                .sqrt()
                .clamp_max(self.friction_cap)
                .to(dtype)
            )
        point0, point1 = read("rigid_contact_point0"), read("rigid_contact_point1")
        # Newton's friction anchor: the point on the surface of the shape (point + offset), in the body frame.
        anchor0, anchor1 = point0 + read("rigid_contact_offset0"), point1 + read("rigid_contact_offset1")
        com = torch.cat((model.com, model.com.new_zeros((1, 3))))
        body0, body1 = torch.where(body0 < 0, bodies, body0), torch.where(body1 < 0, bodies, body1)
        world = torch.where(
            body1 < bodies, model.world[body1.clamp_max(bodies - 1)], model.world[body0.clamp_max(bodies - 1)]
        )
        if friction is not None and self.friction_scale is not None:
            friction = friction * self.friction_scale[world].to(dtype)
        keep = body0 != body1
        if self.world_collides is not None:
            keep &= self.world_collides[world]
        # Newton already applied the authored pair filters. Static shapes share the world
        # sentinel, so excluding a world joint here would also remove its floor contacts.
        rows = keep.nonzero().flatten()
        ke = None if self.shape_ke is None else 0.5 * (self.shape_ke[shape0] + self.shape_ke[shape1])
        kd = None if self.shape_kd is None else 0.5 * (self.shape_kd[shape0] + self.shape_kd[shape1])

        def pick(value):
            return value.index_select(0, rows)

        return Contacts(
            pick(body0),
            pick(body1),
            pick(point0 - com[body0]),
            pick(point1 - com[body1]),
            pick(read("rigid_contact_normal")),
            pick(read("rigid_contact_margin0") + read("rigid_contact_margin1")),
            pick(world),
            None if friction is None else pick(friction),
            pick(anchor0 - com[body0]),
            pick(anchor1 - com[body1]),
            None if ke is None else pick(ke),
            None if kd is None else pick(kd),
        )
