#!/usr/bin/env bash
# Build MemFlow CUDA extension (requires CUDA toolkit + PyTorch with CUDA).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export MEMFLOW_BUILD_CUDA=1
# Example arches: A100=8.0, 4090=8.9, H100=9.0, B200=10.0 (CUDA >= 12.8)
DEFAULT_ARCHS="8.0;8.6;8.9;9.0"
if nvcc --list-gpu-code 2>/dev/null | grep -q '^sm_100$'; then
  DEFAULT_ARCHS="${DEFAULT_ARCHS};10.0"
fi
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$DEFAULT_ARCHS}"

python -m pip install -U pip setuptools wheel ninja
python -m pip install -e . --no-build-isolation

python - <<'PY'
import torch
from memflow import cuda_ext
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("extension_loaded", cuda_ext.extension_loaded())
print("cuda_available", cuda_ext.cuda_available())
if cuda_ext.extension_loaded() and torch.cuda.is_available():
    x = torch.softmax(torch.randn(2, 4, 64, device="cuda"), dim=-1)
    print("E_t", cuda_ext.attention_entropy(x, 64))
PY
