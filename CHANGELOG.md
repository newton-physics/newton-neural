# Changelog

## [Unreleased]

<!-- towncrier release notes start -->

## [0.1.0] - 2026-12-09

### Added

- Add Apple Silicon macOS CPU and Windows x86-64 environments alongside Linux, with native CPU CI on all three operating systems and installation guidance for platform-specific dependencies.
- Add the first version of newton-neural, a library of neural robot dynamics for Newton, with the model interface `NeRDBase`, `FlashNeRD` as the first model family with its backbones, fixed and variable contact inputs that a model of any family may take, trajectory recording, training and evaluation for a model of any family, a `LossOneStep` that can be compiled and then checks its value against the eager one, the `SolverNeRD` solver and the `SolverNeRDMuJoCo` solver for two way coupling with MuJoCo Warp, and one set of deployment options (`precision`, `compile` and `use_cuda_graph`) wherever a model is deployed.

### Fixed

- Keep joint coordinates and body poses consistent when calling `SolverNeRD.reset()` on a non-default PyTorch CUDA stream.
- Keep trajectory writer staging buffers on the CPU when PyTorch's default device is CUDA.
- Reserve the output directory when a trajectory writer opens so overlapping recordings cannot overwrite each other.
- Reset MuJoCo joint state and neural history for the same worlds when calling `SolverNeRDMuJoCo.reset()` on a non-default CUDA stream.
- Support Newton 1.8.0 so the newton-neural wheel can install its simulation dependencies from PyPI.
