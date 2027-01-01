.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Examples
========

Four self-contained examples of neural robot dynamics ship inside the package. Each script records a dataset from
MuJoCo Warp, trains a :class:`~newton_neural.models.FlashNeRD` model, and runs the trained model side by side against
MuJoCo Warp in Newton's viewer. No external downloads are required, and all hyperparameters live as top-level
constants so you can read or adapt them easily.

.. code-block:: console

    uv run -m newton_neural.examples                                # List available examples
    uv run --extra examples -m newton_neural.examples quickstart    # Run with the OpenGL viewer
    uv run -m newton_neural.examples quickstart --viewer null       # Run headless (no display or extra deps)

Available examples
------------------

.. list-table::
   :widths: 18 28 54
   :header-rows: 1

   * - Example
     - Robot / scene
     - What it demonstrates
   * - :github:`quickstart <newton_neural/examples/example_quickstart.py>`
     - Cartpole with three position-controlled joints
     - Complete Record → Train → Evaluate → Deploy pipeline in one file with an explicit PyTorch training loop.
   * - :github:`contact_probes <newton_neural/examples/example_contact_probes.py>`
     - Quadruped on flat ground
     - Fixed ground-plane contact sensing at known foot locations via
       :class:`~newton_neural.contacts.ContactInputProbes` (no collision detection). See :doc:`contact`.
   * - :github:`contact_set <newton_neural/examples/example_contact_set.py>`
     - Quadruped with randomized box platforms per world
     - General collision-detected contact sensing via
       :class:`~newton_neural.contacts.ContactInputSet`, captured together with collision detection in a single CUDA
       graph.
   * - :github:`coupling <newton_neural/examples/example_coupling.py>`
     - Two-link arm pushing a free box
     - Two-way coupling via :class:`~newton_neural.solvers.SolverNeRDMuJoCo`, where the model predicts free-space
       joint accelerations and MuJoCo Warp resolves arm-box contact. See :doc:`coupling`.

Start with ``quickstart``; the other three examples follow the same structure while varying one component. Each
script's module docstring explains its setup, visual success criteria, and verification command.

On the first run, an example records data and trains before launching the viewer; subsequent runs load the cached
checkpoint immediately. All examples also run on CPU, though recording and training are substantially slower without
a GPU.

For RL policy training examples built on ``newton-neural``, see
`Isaac Lab <https://github.com/isaac-sim/IsaacLab>`__.

NeDO examples
-------------

Nine more examples step a scene with :class:`~newton_neural.nedo.SolverNeDO` and its default optimizers. They train
nothing: the weights of the two optimizers are part of the package, so a scene starts at once. On a CUDA device each
example records one frame into a CUDA graph and replays it.

.. experimental::

   The examples with rigid bodies use :class:`~newton_neural.nedo.NeDORigidMaximal`. NeDO rigid is an experiment. It may
   change drastically at any time, and its performance is not guaranteed.

.. list-table::
   :widths: 24 76
   :header-rows: 1

   * - Example
     - Scene
   * - :github:`nedo_rigid_chain <newton_neural/examples/example_nedo_rigid_chain.py>`
     - Six links on revolute joints swing down from the horizontal. No contact.
   * - :github:`nedo_box_stack <newton_neural/examples/example_nedo_box_stack.py>`
     - Five free boxes fall onto each other and come to rest. Body-body contact with friction.
   * - :github:`nedo_chain_on_ground <newton_neural/examples/example_nedo_chain_on_ground.py>`
     - A free chain of six capsules on ball joints falls on the ground and settles.
   * - :github:`nedo_cloth_hang <newton_neural/examples/example_nedo_cloth_hang.py>`
     - A cloth of 1089 particles held along one edge swings down.
   * - :github:`nedo_cloth_sphere <newton_neural/examples/example_nedo_cloth_sphere.py>`
     - A cloth of 2401 particles drapes over a fixed sphere. Body-particle contact and self-contact.
   * - :github:`nedo_tet_drop <newton_neural/examples/example_nedo_tet_drop.py>`
     - Two tet blocks, a soft one and a stiff one, fall on the ground.
   * - :github:`nedo_cloth_on_boxes <newton_neural/examples/example_nedo_cloth_on_boxes.py>`
     - A cloth falls over two free boxes and a free ball; the bodies feel the cloth.
   * - :github:`nedo_box_on_soft <newton_neural/examples/example_nedo_box_on_soft.py>`
     - A rigid box falls on a soft tet block and comes to rest on it.
   * - :github:`nedo_grasp <newton_neural/examples/example_nedo_grasp.py>`
     - A driven gripper closes on a soft tet cube and lifts it.

The NeDO examples take Newton's standard example flags. They have no ``--train-steps``, ``--cache-dir`` or
``--world-count``. The cloth on boxes example also accepts ``--self-contact-detector``
and ``--particle-inference-backend``.

Inference in SolverNeDO
^^^^^^^^^^^^^^^^^^^^^^^

On CUDA with Triton, ``SolverNeDO(model)`` selects FP16 products for the G12 particle network
and TF32 products for the rigid network. On CPU or without Triton, both default to FP32.
Both networks keep residuals, layer normalization, neighbor sums, history and physical state in FP32.
Use ``particle_precision`` and ``rigid_precision`` to select the two network precisions independently.
Each option accepts ``"fp16"``, ``"bf16"``, ``"tf32"`` or ``"fp32"``. An omitted option inherits
``precision`` when supplied and otherwise uses that network's default. On CPU, TF32 resolves to FP32.
Read ``solver.particle_precision`` and ``solver.rigid_precision`` to check the resolved values.
``solver.precision`` reports the particle precision when the model has particles
and the rigid precision otherwise.

The default ``particle_inference_backend="auto"`` fuses the G12 encoders, graph block and output heads
when Triton is installed on CUDA devices with compute capability 8.0 or later. Fusion supports
``"fp16"``, ``"bf16"`` and ``"tf32"`` and up to 64 neighbors per node including the node itself.
Other configurations use PyTorch. Read ``solver.particle_inference_backend`` to see which backend ran.
Use ``particle_inference_backend="torch"`` to disable fusion without changing precision, or ``"fused"``
to require fusion.

The separate ``rigid_inference_backend="auto"`` setting selects fusion for the fully local
rigid model with 46 inputs and width 256 on CUDA SM80+ with Triton, in TF32 or FP16.
It uses PyTorch for other configurations, including the shared-scale rigid checkpoints.
Use ``rigid_inference_backend="torch"`` to disable rigid fusion or ``"fused"`` to require it.
Read ``solver.rigid_inference_backend`` to check the resolved backend. The fused rigid path
gathers joint neighbors from the graph built at initialization. It combines the two head
projections and computes separate radial transforms for translation and rotation.

.. code-block:: python

   from newton_neural.nedo import SolverNeDO

   solver = SolverNeDO(model, particle_precision="fp16", rigid_precision="fp32")
   unfused = SolverNeDO(model, particle_inference_backend="torch", rigid_inference_backend="torch")
   reference = SolverNeDO(model, precision="fp32", particle_inference_backend="torch", compile=False)

To compare both paths with the same collision detector, run the cloth on boxes example twice.

.. code-block:: console

   $ uv run -m newton_neural.examples nedo_cloth_on_boxes --particle-inference-backend fused --viewer null --num-frames 180 --test
   $ uv run -m newton_neural.examples nedo_cloth_on_boxes --particle-inference-backend torch --viewer null --num-frames 180 --test

In fused G12 TF32 inference, both encoders,
the neighbor projection and the narrow output projections use IEEE FP32 products. In PyTorch
BF16 inference, the two encoders retain FP32 weights and activations. In FP16, both backends
pad the 23 input channels to 32 and omit the three constant zero channels of the sender.
The ``compile`` option controls
``torch.compile`` on the PyTorch path. Both paths use the same G12 weights. The fused path
combines the graph block and both per-vertex heads in one kernel.
Warm up one step before recording a full ``solver.step`` with ``wp.ScopedCapture``.
One replay advances one time step.

``SolverNeDO(model)`` uses ``NeDODeformable()`` with the packaged G12 weights for particles.
To supply other weights trained with the G12 architecture, use

.. code-block:: python

   from newton_neural.nedo import NeDODeformable, SolverNeDO

   optimizer = NeDODeformable(checkpoint="my_g12.pt")
   solver = SolverNeDO(model, particle_optimizer=optimizer)

The checkpoint manifest identifies the optimizer with ``model`` and provides the network constructor
arguments in ``settings``. The optimizer validates these values before building ``NeDONetwork`` and
loading the state dictionary strictly. The filename and training metadata do not select the architecture.
Older particle checkpoints with a pooled scale head are incompatible. Each vertex has its own
step scale. Remove the ``scale_by`` argument from calls to ``NeDODeformable``.

G12 uses the weights from ``deformable_v2_h3_g12_1m`` at step 1,000,000.
It normalizes gradients over each vertex and its free neighbors. Its 23 inputs include
three history entries, the log of the gradient denominator and the previous log step scale.
Both heads use only local messages. A vertex receives encoded features from its closed
one-ring. G12 applies radial inverse hyperbolic sine to the direction and predicts an
absolute log step size in meters per vertex. It does not pool over an object or world.

Particle self-contact in SolverNeDO
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Self-contact is off by default. When you enable it, ``"auto"`` selects the hash grid from
`standalone NeDO <https://github.com/zhojyu/nedo/tree/7fdfb8c074c44d8257089f992e37cb431ed58933/nedo/collision>`_
on CUDA triangle meshes. CPU runs use Newton's triangle mesh BVH. If Triton is missing on CUDA,
both ``"auto"`` and ``"hash_grid"`` warn at construction and fall back to the BVH. Select ``"bvh"``
to use it directly. Read ``solver.particle_self_contact_detector`` to check the selected backend.
Without Triton, the default runs the networks in FP32 without CUDA compilation.

.. code-block:: python

   from newton_neural.nedo import SolverNeDO

   solver = SolverNeDO(
       model,
       particle_enable_self_contact=True,
       particle_self_contact_detector="auto",
   )

By default, ``SolverNeDO`` applies self-contact forces within 2 mm and detects vertex-triangle
and edge-edge candidates within 5 mm. Both detectors use the sum of ``particle_self_contact_margin``
(0.002 m) and ``particle_self_contact_gap`` (0.003 m). The gap extends detection only. You can set
either distance independently. Use a gap of 0.0 to disable the extra detection distance.

The selection applies to self-contact inside ``solver.step`` with or without a
solver-owned collision pipeline. Rigid contacts, body-particle contacts and direct calls to the Newton
pipeline keep their usual detectors.

Each scheduled query rebuilds two grid levels on the GPU. Large triangles and edges go
into a coarser grid so that they do not set the cell size for small primitives. Both levels
share a histogram. The vertex-triangle and edge-edge queries reuse the same candidate buffer.
If it fills, a tiled GPU scan repeats that query over all pairs. This can be slow on dense
meshes. It does not change the detection schedule or require a host readback.

For particle self-contact, each optimizer iteration recomputes separating planes at the
latest accepted positions. The candidate set and the displacement reference stay fixed
until the next detection scheduled by VBD. The solver clips each move along the proposed
segment to keep the particle inside its displacement bound. When ``rigid_soft_enable_dat``
is active, VBD retains its shared truncation reference for the two sides.

The kernels write directly to Newton's fixed contact rows. Each edge pair normally produces two
entries from one distance test. With an external edge filter, the grid checks each direction separately
so the filter can exclude just one direction. The detectors can disagree near a distance threshold
because they compute distances differently. Row order can vary between runs. If a row overflows,
the solver can keep different pairs.
Increase ``particle_vertex_contact_buffer_size`` or ``particle_edge_contact_buffer_size`` for dense contact.

If the solver rejects the first network output, try ``"fp32"`` for the affected network.
With ``particle_inference_backend="auto"``, setting ``particle_precision="fp32"`` selects PyTorch.
Changing only ``rigid_precision`` leaves the particle backend unchanged.
Both detectors read single-precision particle positions.

Run the same scene with each detector using the following commands.

.. code-block:: console

   $ uv run -m newton_neural.examples nedo_cloth_on_boxes --self-contact-detector bvh --viewer null --num-frames 180 --test
   $ uv run -m newton_neural.examples nedo_cloth_on_boxes --self-contact-detector hash_grid --viewer null --num-frames 180 --test

CLI options
-----------

Every example accepts Newton's standard example flags plus three library-specific options:

.. list-table::
   :widths: 26 74
   :header-rows: 1

   * - Option
     - Description
   * - ``--world-count``
     - Number of parallel worlds stepped side by side by each solver. Defaults: ``9`` (``quickstart``), ``16``
       (``contact_probes``), ``16`` (``contact_set``), ``4`` (``coupling``). Camera positions are tuned for the
       defaults.
   * - ``--train-steps``
     - Number of optimizer steps. Defaults: ``2000`` (``4000`` for ``coupling``).
   * - ``--cache-dir``
     - Directory for cached datasets and checkpoints.
   * - ``--viewer``
     - Viewer backend: ``gl`` (default), ``null`` (headless), ``usd``, ``rerun``, ``viser``, or ``rtx``.
   * - ``--num-frames``
     - Number of frames to simulate in headless mode (default: ``100``).
   * - ``--test``
     - Evaluate the example's numerical accuracy checks after the final frame and exit non-zero on failure.
   * - ``--device``
     - Target Warp device (e.g., ``cuda:0`` or ``cpu``).

For headless verification (e.g., in CI or on a server without a display), combine ``--viewer null`` and ``--test``:

.. code-block:: console

    uv run -m newton_neural.examples quickstart --viewer null --num-frames 200 --test

Caching behavior
----------------

Datasets and trained checkpoints are cached under ``$XDG_CACHE_HOME/newton-neural/examples`` (or
``~/.cache/newton-neural/examples`` if ``XDG_CACHE_HOME`` is unset) unless overridden with ``--cache-dir``. Each run
prints its active cache path:

.. code-block:: text

    <cache-dir>/<name>/dataset/
    <cache-dir>/<name>/flashnerd_<train-steps>_steps.pt

- If the checkpoint exists, recording and training are skipped.
- Changing ``--train-steps`` reuses the cached dataset and trains a new checkpoint.
- Editing constants in an example file does **not** invalidate the cache; delete ``<cache-dir>/<name>/`` manually to
  re-record and retrain.
- If a recording is interrupted before completion, the partial dataset remains on disk and subsequent runs fail with
  an error pointing to that directory until you delete it.

Viewer notes
------------

The interactive OpenGL viewer requires ``pyglet`` and ``imgui-bundle``, installed via the ``examples`` extra
(``uv run --extra examples``). Running with ``--viewer null`` needs no extra packages and no display.

Each example renders two separate viewer layers (``MuJoCo Warp`` and ``FlashNeRD``) sharing the same Newton model and
offset spatially so you can compare the reference and learned twins side by side. Interactive picking forces in the
viewer are not forwarded to the solvers because learned models do not accept external perturbation forces.
