# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Single-node data parallelism over the world batch of the rigid training."""

import os
from datetime import timedelta


def bind_gpu():
    # Warp and torch must see the same GPU even after Newton builds examples on CPU.
    local_rank = int(os.environ["LOCAL_RANK"])
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    device = devices.split(",")[local_rank] if devices else str(local_rank)
    os.environ["CUDA_VISIBLE_DEVICES"] = device


def initialize():
    import torch  # noqa: PLC0415 - bind the rank before CUDA initialization
    import torch.distributed as dist  # noqa: PLC0415

    torch.cuda.set_device(0)
    dist.init_process_group("nccl", device_id=torch.device("cuda:0"), timeout=timedelta(minutes=40))
    return dist.get_rank(), dist.get_world_size()


def shard(args, rank, size):
    """Give this rank its share of the worlds. Returns the number of worlds of all ranks."""
    if not args.assets:
        args.asset_names, args.asset_worlds = [], 0
    elif not args.asset_names or args.asset_worlds != len(args.asset_names):
        raise ValueError("expected one world per named asset")
    total = args.worlds + args.asset_worlds
    args.worlds = len(range(rank, args.worlds, size))
    args.pulse_worlds = len(range(rank, args.pulse_worlds, size))
    args.asset_names = args.asset_names[rank::size]
    args.asset_worlds = len(args.asset_names)
    return total


def synchronize(network, valid, worlds):
    """Reduce sums before the global mean. All ranks take the same skip decision."""
    import torch  # noqa: PLC0415 - bind the rank before CUDA initialization
    import torch.distributed as dist  # noqa: PLC0415

    params = list(network.parameters())
    if valid and any(p.grad is None for p in params):
        raise RuntimeError("baseline has an unused trainable parameter")
    # Reduce one contiguous buffer including the validity flag. An invalid rank
    # contributes zeros and makes the whole optimizer step skip on every rank.
    pieces = [p.grad.flatten() if valid else torch.zeros_like(p).flatten() for p in params]
    flat = torch.cat([*pieces, params[0].new_tensor([float(not valid)])])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    if flat[-1].item() or not flat[:-1].isfinite().all().item():
        return False
    grads = flat[:-1].div_(worlds).split([p.numel() for p in params])
    for p, g in zip(params, grads, strict=True):
        p.grad = g.view_as(p)
    return True
