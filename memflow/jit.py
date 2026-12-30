"""JIT-compile ``memflow._C`` via ``torch.utils.cpp_extension.load``.

Example (no full ``pip install`` needed)::

    import memflow.jit
    memflow.jit.load()
    from memflow import cuda_ext
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Optional

_ROOT = Path(__file__).resolve().parents[1]
_CSRC = _ROOT / "csrc"


def load(verbose: bool = True) -> Any:
    """Compile and import the CUDA extension in-process. Returns the module."""
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, load as torch_load

    if CUDA_HOME is None:
        raise RuntimeError("CUDA_HOME not set / CUDA toolkit not found")
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")

    sources = [
        str(_CSRC / "cpp" / "bindings.cpp"),
        str(_CSRC / "cpp" / "aepd.cpp"),
        str(_CSRC / "cpp" / "block_manager.cpp"),
        str(_CSRC / "cpp" / "entropy_cpu.cpp"),
        str(_CSRC / "cpp" / "prefetch.cpp"),
        str(_CSRC / "cuda" / "entropy_kernel.cu"),
        str(_CSRC / "cuda" / "quantize_kernel.cu"),
        str(_CSRC / "cuda" / "kv_gather_kernel.cu"),
        str(_CSRC / "cuda" / "cusum_kernel.cu"),
        str(_CSRC / "cuda" / "pcrp_kernel.cu"),
    ]
    for s in sources:
        if not Path(s).exists():
            raise FileNotFoundError(s)

    mod = torch_load(
        name="memflow_C_jit",
        sources=sources,
        extra_include_paths=[str(_CSRC / "include")],
        extra_cflags=["-O3", "-std=c++17", "-DMEMFLOW_WITH_CUDA"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "-DMEMFLOW_WITH_CUDA",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
        ],
        verbose=verbose,
        with_cuda=True,
    )
    # Alias as memflow._C for cuda_ext
    sys.modules["memflow._C"] = mod
    import memflow.cuda_ext as cuda_ext

    cuda_ext._C = mod
    cuda_ext._LOAD_ERROR = None
    return mod


def try_load() -> Optional[Any]:
    try:
        return load(verbose=False)
    except Exception as exc:
        if os.environ.get("MEMFLOW_DEBUG_JIT"):
            print(f"memflow.jit.try_load failed: {exc}", file=sys.stderr)
        return None
