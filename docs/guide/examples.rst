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
``--world-count``. The cloth on boxes example also accepts ``--self-contact-detector``.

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
       particle_self_contact_margin=0.005,
       particle_self_contact_gap=0.005,
   )

Both detectors find vertex-triangle and edge-edge pairs within the margin plus the gap. Only the margin
sets the force range. The selection applies to self-contact inside ``solver.step`` with or without a
solver-owned collision pipeline. Rigid contacts, body-particle contacts and direct calls to the Newton
pipeline keep their usual detectors.

The grid uses NeDO's Triton kernels to build the grid, pack the primitives and test distances.
Warp scans and sorts the grid. Newton still builds its mesh acceleration structures and filters at
setup. The grid rebuilds at each scheduled query. A large primitive increases the cell size for the
whole grid and can slow detection.

The kernels write directly to Newton's fixed contact rows. Each edge pair normally produces two
entries from one distance test. With an external edge filter, the grid checks each direction separately
so the filter can exclude just one direction. The detectors can disagree near a distance threshold
because they compute distances differently. Row order can vary between runs. If a row overflows,
the solver can keep different pairs.
Increase ``particle_vertex_contact_buffer_size`` or ``particle_edge_contact_buffer_size`` for dense contact.

If the solver rejects the first network output at the default TF32 precision, try ``precision="fp32"``
with either detector. This changes the network products. Both detectors read single-precision
particle positions.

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
