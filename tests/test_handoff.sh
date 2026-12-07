#!/usr/bin/env bash
# GPU gate for the plane hand-off (fullwave2_ultra.handoff): injection of a
# focused beam against the exact angular-spectrum propagation of the same
# plane, transparency of the source sheet to a downstream reflection, and the
# power-law attenuation delivered. Physics in tests/check_handoff.py. Requires
# bin/bench_3d_opt and bin/bench_3d_opt_splat (FW2U_BIN_DIR to override).
# Skips cleanly (exit 0) without the binaries or a GPU.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BINDIR="${FW2U_BIN_DIR:-$ROOT/bin}"
export CUDA_VISIBLE_DEVICES=${FW2U_GPU:-${FW2B_GPU:-0}}
for b in bench_3d_opt bench_3d_opt_splat; do
  [ -x "$BINDIR/$b" ] || { echo "SKIP: bin/$b not present"; exit 0; }
done
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 || { echo "SKIP: no usable GPU"; exit 0; }
PYTHONPATH="$ROOT" "${PYTHON:-python3}" "$ROOT/tests/check_handoff.py" "$BINDIR"
