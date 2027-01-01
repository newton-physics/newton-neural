# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``GraphedWork`` (CUDA graph replay is tested in solver/simulation suites)."""

from __future__ import annotations

import gc
import inspect
import re
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

import torch
import warp as wp

from newton_neural._src.core.graph import GraphedWork
from newton_neural.tests.unittest_utils import add_function_test, get_cuda_test_devices

_COLLECTION_DURING_CAPTURE = """
import gc
import torch
import warp as wp
from newton_neural._src.core.graph import GraphedWork

device = wp.get_device("{device}")
x = torch.zeros(16, device="{device}")
inside = [False]


class Holder:
    # In a reference cycle with its GraphedWork, as a solver is: holder -> work -> bound method -> holder.
    def __init__(self, collects):
        self.collects = collects
        self.work = GraphedWork(self.advance, device, use_cuda_graph=False)

    def advance(self):
        x.copy_(x + 1.0)  # a temporary, which comes from the private pool during a capture
        if self.collects and inside[0]:
            [[i] for i in range(300000)]  # container allocations, at which an automatic collection is due


gc.disable()
dead = Holder(False)
dead.work.run()
with wp.ScopedCapture(device=device) as first:
    dead.work.run()  # its pool holds memory now
del dead, first  # garbage that only a collection frees
live = Holder(True)
live.work.run()
gc.set_threshold(100000)  # no collection before the work, one inside it
gc.enable()
with wp.ScopedCapture(device=device) as capture:
    inside[0] = True
    live.work.run()
    inside[0] = False
gc.collect()
wp.capture_launch(capture.graph)
assert float(x[0]) == 3.0, float(x[0])
"""
"""Program that lets Python collect a dead ``GraphedWork`` while another one records into a capture."""


class TestGraphedWork(unittest.TestCase):
    def test_private_torch_functions_exist(self) -> None:
        """Verify PyTorch still exposes the private CUDA memory-pool C++ helpers used during graph capture."""
        names = re.findall(r"torch\._C\.(\w+)", inspect.getsource(GraphedWork._allocating_from_pool))
        self.assertEqual(len(set(names)), 3)
        for name in names:
            self.assertTrue(hasattr(torch._C, name), f"torch._C.{name} is gone, which GraphedWork calls")

    def test_pool_failure_restores_gc(self) -> None:
        """Pool setup and teardown can each fail with collection enabled or disabled on entry."""
        work = GraphedWork(None, wp.get_device("cpu"))
        work._torch_device = torch.device("cuda:0")
        work._pool = Mock()
        helpers = ("_cuda_beginAllocateCurrentThreadToPool", "_cuda_endAllocateToPool", "_cuda_releasePool")
        self.addCleanup(gc.enable if gc.isenabled() else gc.disable)
        for enabled in (True, False):
            for failing in helpers:
                with self.subTest(enabled=enabled, failing=failing):
                    calls = {name: Mock() for name in helpers}
                    calls[failing].side_effect = RuntimeError(failing)
                    with patch.multiple(torch._C, **calls):
                        (gc.enable if enabled else gc.disable)()
                        with self.assertRaisesRegex(RuntimeError, failing), work._allocating_from_pool():
                            self.assertFalse(gc.isenabled())
                        self.assertEqual(gc.isenabled(), enabled)

    def test_cpu_runs_the_work_as_it_is(self) -> None:
        """Verify CPU execution runs eagerly, allows arbitrary new argument objects, and rejects CPU capture."""
        calls = []
        work = GraphedWork(lambda *arguments: calls.append(arguments), wp.get_device("cpu"))
        work.run(1, "state")
        work.run(2)
        self.assertEqual(calls, [(1, "state"), (2,)])
        with self.assertRaisesRegex(RuntimeError, "CPU"), wp.ScopedCapture(device="cpu"):
            work.run(3)
        self.assertEqual(len(calls), 2)
        # CPU path does not cache graphs, so distinct objects per call never hit _GRAPH_LIMIT.
        for _ in range(20):
            work.run(object())
        self.assertEqual(len(calls), 22)


def test_cached_and_external_capture(test: TestGraphedWork, device: torch.device) -> None:
    """An external capture records its own work even when the argument already has a cached graph."""
    target = wp.get_device(str(device))
    value = torch.zeros(1, device=device)
    calls = []

    def advance(x: torch.Tensor) -> None:
        calls.append(x)
        x.copy_(x + 1.0)

    work = GraphedWork(advance, target)
    work.run(value)  # warm up
    work.run(value)  # record and replay
    work.run(value)  # replay
    test.assertEqual(len(calls), 2)
    with wp.ScopedCapture(device=target) as capture:
        work.run(value)
    test.assertEqual(len(calls), 3)
    wp.capture_launch(capture.graph)
    work.run(value)
    wp.synchronize_device(target)
    test.assertEqual(len(calls), 3)
    test.assertEqual(float(value[0]), 5.0)


add_function_test(
    TestGraphedWork,
    "test_cached_and_external_capture",
    test_cached_and_external_capture,
    devices=get_cuda_test_devices(),
)


def test_collection_during_capture(test: TestGraphedWork, device: torch.device) -> None:
    """A dead instance in a reference cycle is not freed while another instance records: PyTorch aborts the
    process when a memory pool is destroyed during a capture. Runs in a process of its own, which an abort ends."""
    program = _COLLECTION_DURING_CAPTURE.format(device=device)
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=300, check=False)
    test.assertEqual(result.returncode, 0, result.stderr[-2000:])


add_function_test(
    TestGraphedWork, "test_collection_during_capture", test_collection_during_capture, devices=get_cuda_test_devices()
)


if __name__ == "__main__":
    unittest.main()
