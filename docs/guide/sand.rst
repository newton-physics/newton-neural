.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. currentmodule:: newton_neural.sand

Sand Contact
============

Simulating sand with particles (the material point method, MPM) is expensive. :class:`NeSC` (neural sand contact)
replaces the particles with a learned law for the **force the sand exerts on a rigid body**. The model never sees the
particles. It sees the body, described by small surface elements, and the top height of the sand around the body,
described by a height field.

.. mermaid::

    flowchart LR
        A["<b>Body</b><br/>surface elements,<br/>pose, twist"] --> C["<b>NeSC</b><br/>stress limit per element,<br/>reaction of a free body"]
        B["<b>Sand</b><br/>height field"] --> C
        C --> D["<b>Wrench</b><br/>force and torque<br/>about the center of mass"]

The model
---------

A body is a :class:`BodyElements`: points, outward normals and areas of the patches its surface is sampled into
(:meth:`BodyElements.box` and :meth:`BodyElements.cylinder` sample the two shapes of the recorded data). One network,
shared by every element, gives a pressure against the normal and a traction against the sliding, and the wrench on the
body is the sum over its elements. That law gives the **limit**, the most the sand can oppose to a motion.

- A **prescribed** body, whose motion a controller or a rail dictates, receives the limit as it is.
- A **free** body, whose motion the sand changes, receives the **reaction**: the wrench, among those the limit allows,
  that leaves the body the least kinetic energy after the step (:func:`reaction_solve`). Mass and inertia enter in this
  solve and nowhere else, so the network does not depend on them.

The sand a body meets also depends on what the body did a moment ago. A :class:`ContactMemory` carries this as ten
numbers per body without parameters. Update it from the body's twist with :meth:`NeSC.advance` for one step, or with
:func:`scan_memory` for recorded episodes.

.. testcode::

    import torch

    from newton_neural.sand import BodyElements, ContactMemory, NeSC, SandSurface

    elements = BodyElements.box((0.12, 0.08, 0.05), spacing=0.02)
    nesc = NeSC()

    # One body pressed 1.5 cm into a flat 1 m x 0.6 m bed, moving down at 0.2 m/s.
    surface = SandSurface(torch.zeros(1, 25, 15), lower=(-0.5, -0.3), cell=0.04)
    pose = torch.tensor([[0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 1.0]])  # position and quaternion (x, y, z, w)
    twist = torch.tensor([[0.0, 0.0, -0.2, 0.0, 0.0, 0.0]])  # linear and angular velocity
    body = torch.zeros(1, dtype=torch.long)
    memory = nesc.advance(ContactMemory.at_rest((1,)), twist)  # the memory after seeing this step's twist
    wrench = nesc.wrench(elements, body, pose, twist, memory, surface)
    print(tuple(wrench.shape))

.. testoutput::

    (1, 6)

A row is a free body when its ``inverse_inertia`` (the inverse mass and the inverse principal moments) is positive, and
``external_wrench`` is the load on free bodies. Free and prescribed rows can share a batch.

Recording data
--------------

:class:`SandRecorder` records the training data with Newton's implicit MPM solver
(:class:`newton.solvers.SolverImplicitMPM`). Every tray holds a bed of sand and one :class:`SandBody`, a box or a
cylinder that is free if it has a ``mass`` and prescribed otherwise. Many trays share one sparse MPM grid, so one solver
call steps all of them. The body moves as a random **primitive** says (press, drag, twist, step, drop, loaded;
``PRIMITIVES``), and at every step the recorder stores the pose, the twist, the sand's top height, the applied load and
the wrench the sand exerts on the body, which is the label. The dataset is an ordinary
:class:`~newton_neural.data.TrajectoryDataset`: read it with :class:`~newton_neural.data.TrajectoryWindows`. Add your
own motion with a subclass of :class:`PrimitiveBase`.

Settings of the recorded sand
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

What the recorded sand does is what the model learns. :class:`SandTray` documents each setting. The main ones:

- **Friction.** The sand has a friction coefficient of ``0.6`` (a friction angle near 31 degrees, as for dry quartz
  sand) and a body slides on it with ``0.5``. Both are arguments of :class:`SandTray`. A trained model is specific to
  the material it saw, and the friction of the sand and the friction of the body change the force a lot: train at the
  material you will use the model with, and train again when you change it.
- **Collider basis.** Bodies couple to the sand through Newton's ``"pic27"`` collider basis.
- **Iterations.** The solver runs 25 iterations per step, where Newton's default is 250.

Training and evaluation
-----------------------

Train with :class:`LossWrench`, the mean squared error of the wrench with force and torque scaled to comparable size,
on windows of one frame (``TrajectoryWindows(dataset, 0, derive=...)``), where ``derive`` computes the memory of every
recorded frame once with :func:`scan_memory`. :func:`wrench_error` scores a prediction as the **pooled** error in
percent, the size of all misses over the size of all reference forces. :meth:`NeSC.save` and :meth:`NeSC.load` write
and read the model as a checkpoint.

Example
-------

:github:`sand_contact <newton_neural/examples/example_sand_contact.py>` records a small dataset with the MPM solver,
trains :class:`NeSC` on most of its trays, scores it on trays it never saw, and compares it with a one-parameter
baseline that pushes back in proportion to the depth of each element. It then replays one held-out tray in the viewer
with the recorded and the predicted force.

.. code-block:: console

    uv run --extra examples -m newton_neural.examples sand_contact

The default records 360 trays of two episodes and trains for 5,000 steps. It takes minutes on one recent data-center
GPU and needs about 21 GiB of GPU memory at its peak. A smaller GPU needs a smaller ``--world-count``, for example 144.
``--episode-count`` and ``--episode-frames`` set how much each tray records. See :doc:`examples`.

Train on the range of bodies and loads the model will be used with. A loaded body heavier than any the model trained on
can get an under-predicted force, and the error the example prints cannot show this, because the example trains on all
of its body types. The 5,000 steps are a starting point, not a tuned value.

Limitations
-----------

- **The sand surface is an input.** The model returns the force for the surface it is given. The library neither
  updates the surface under the body nor steps a robot on sand.
- **Height field.** Only the top of the sand is visible: overhangs, buried objects and loose sand under a body are
  not represented.
- **Bed-connected surface.** The surfaces of the recorded data are the top of the sand that is connected to the bed:
  a grain or a clump that the body threw up and that is still in flight is not part of them. A surface that you pass
  to the model is used as it is: the model does not filter it.
- **Recorded regime.** Accuracy degrades for bodies, speeds and depths far outside the recorded primitives and for
  sand unlike the simulated one. The MPM parameters above (friction, solver settings) are baked into the model.
- **Host synchronization.** :meth:`NeSC.wrench` selects the elements that touch the sand, which reads a count back
  to the host, so it cannot be captured in a CUDA graph as it is.
