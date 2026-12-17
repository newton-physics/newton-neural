#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHON="$PWD/torchrun.sh" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_MAX_NCHANNELS=1 NCCL_BUFFSIZE=65536
export GIT_PYTHON_REFRESH=quiet NEIO_RANKS="${NEIO_RANKS:-4}"
case "${1:?ablation arm required}" in
    a7-uniform-dt) args=(--scale-carry-ratio 100000000 --scale-response log-reciprocal --pose-guess mixed) ;;
    *) echo "Unknown ablation: $1" >&2; exit 2 ;;
esac
exec bash experiments/rigid/retrain_astra.sh baseline "${2:?fresh output directory required}" "${3:?training bank required}" "${args[@]}" "${@:4}"
