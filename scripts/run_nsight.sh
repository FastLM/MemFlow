#!/usr/bin/env bash
# Nsight Compute / Systems profiling helpers for MemFlow.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUT_DIR="${OUT_DIR:-results/nsight}"
mkdir -p "$OUT_DIR"
APP=${APP:-"python -m memflow.examples.demo_decode --prompt-len 4096 --gen-len 128"}

echo "== ncu command =="
python - <<'PY'
from memflow.profiling.nsight import NsightConfig, suggest_ncu_command
print(suggest_ncu_command(NsightConfig(output="results/nsight/ncu_memflow")))
PY

if command -v ncu >/dev/null 2>&1; then
  echo "== running ncu =="
  ncu --set full --target-processes all -o "$OUT_DIR/ncu_memflow" $APP
else
  echo "ncu not found; printed command only."
fi

if command -v nsys >/dev/null 2>&1; then
  echo "== running nsys =="
  nsys profile -o "$OUT_DIR/nsys_memflow" --trace=cuda,nvtx --cuda-memory-usage=true $APP
else
  echo "nsys not found; skip."
fi
