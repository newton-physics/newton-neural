# NeDO rigid training

This directory trains the rigid optimizer of `SolverNeDO`. It holds the A7 recipe of the rigid
study: 80 chain worlds (12 of them with a pulse load) and 42 asset worlds in one batch, a network
of 455,048 weights, Muon and AdamW.

## The class that trains

`nedo_rigid.NeDORigidTraining` derives from `newton_neural.nedo.NeDORigid`:

```text
torch.nn.Module, Registered
  NeuralDynamicsOptimizer
    LearnedOptimizer
      NeDORigid                  the rigid optimizer of SolverNeDO
        NeDORigidTraining        the same network with weights that train
```

The trainer uses the deployed `NeDONetwork` for every learned update. The loss is the physical step energy.

## Layout

- `train_rigid.py`: the training entry point.
- `run.sh`, `experiments/rigid/retrain_astra.sh`: the launchers of the recipe.
- `nedo_rigid/`: the trainable optimizer (`optimizer.py`), the differentiable rigid energy and
  solver (`energy.py`, `solver.py`), the world pools (`scenes.py`, `assets.py`), the CUDA graphs
  (`training_graph.py`).
- `multigpu.py`, `torchrun.sh`: data parallelism over the world batch on one node.
- `tests/`: unit tests.

## Run

The trainer needs one CUDA GPU per rank. Loading the recorded bank rebuilds Newton examples.
Use Newton’s examples extra to install the matching importers and scene dependencies. For the
synthetic tests alone, the root environment plus SciPy is sufficient.

```bash
cd nedo_training/rigid
NEIO_RANKS=1 NEIO_PYTHON=python uv run --with 'newton[examples]==1.8.0' \
    bash run.sh a7-uniform-dt NEW_OUTPUT TRAINING_BANK
```

`TRAINING_BANK` is the folder of recorded asset states (`*.npz` and `*.json`). It is not part of
this repository. `NEIO_RANKS` is the number of GPUs; the batch of 122 worlds is split over them.

The packaged network and the default recipe use width 192. Pass `--width 256` for the
wider A8 architecture. A resume reads the width from the saved training configuration.
The packaged weights remain at width 192.

Each save writes two files for each rank-0 step `N`:

- `weights_N.pt`: weights, configuration, optimizer state and step. It has the layout of the
  original trainer. `--resume` reads it, also when the original trainer wrote it.
- `nedo_rigid_N.pt`: the newton-neural checkpoint. `NeDORigid(checkpoint=...)` and `SolverNeDO`
  load it.

## Execution modes

| Option | Default | Effect |
| --- | --- | --- |
| `--graph-update` | on | One iteration of a pool (features, network, proposal, energy) and its weight gradient replay as two CUDA graphs. The kernels are those of the eager code. |
| `--compile-update` | off | With `--graph-update`: `torch.compile` fuses the kernels before the capture. Float32 rounds in another order. |
| `--graph-step` | on | The start of a time step, its end, the restart of a world and Newton's collision pass replay as CUDA graphs. |
| `--no-graph-update` | | The energy graphs of the original trainer (`--graph-energy`, `--graph-contacts`, `--graph-network`). |

The graphs are captured at the first update. A contact list that grows beyond the padded capacity
captures the update graphs again; the log has a `capture` event for each capture.

## Tests

```bash
cd nedo_training/rigid
uv run --with scipy python -m unittest discover -s tests -t .
```

`test_optimizer` covers the class hierarchy, the training proposal against the kernels that the
class inherits on one `SolverNeDO`, the checkpoint round trips and a solver step with an exported
file. `test_training_energy` covers each speed technique against the code it replaces: the packed
reset and the host sampling against the original loop with SciPy rotations, the update graphs and
the step graphs against the eager functions, the collision graph against the collision pipeline.
