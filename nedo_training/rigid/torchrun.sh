#!/usr/bin/env bash
set -eu
[[ "$1" == -u ]]
shift
exec "${NEIO_PYTHON:-python3}" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="${NEIO_RANKS:-8}" "$@"
