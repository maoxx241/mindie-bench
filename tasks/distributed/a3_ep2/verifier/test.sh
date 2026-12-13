#!/bin/bash
set -eu
exec python3 -I -B "${MINDIE_BENCH_ORACLE_ROOT:?}/verifier/judge.py"
