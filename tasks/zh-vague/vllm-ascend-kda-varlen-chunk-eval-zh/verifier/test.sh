#!/bin/bash
set -eu
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${MINDIE_BENCH_PYTHON:-${MINDIE_BENCH_CPU_PYTHON:-python3}}" -I -B "$(dirname "$0")/verify.py" "$@"
