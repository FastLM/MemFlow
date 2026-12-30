"""Build MemFlow C++/CUDA extension.

CUDA build (default when toolkit + GPU present, or MEMFLOW_BUILD_CUDA=1)::

    MEMFLOW_BUILD_CUDA=1 pip install -e . --no-build-isolation

CPU-only C++ controllers (AEPD / PCRP / entropy reference)::

    MEMFLOW_BUILD_CPU=1 pip install -e . --no-build-isolation
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).parent.resolve()
CSRC = ROOT / "csrc"


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").lower() in {"1", "true", "yes"}


def _cuda_home_ok() -> bool:
    try:
        from torch.utils.cpp_extension import CUDA_HOME

        return CUDA_HOME is not None
    except Exception:
        return False


def _want_cuda() -> bool:
    if _env_flag("MEMFLOW_BUILD_CUDA"):
        return _cuda_home_ok()
    if _env_flag("MEMFLOW_BUILD_CPU"):
        return False
    try:
        import torch

        return torch.cuda.is_available() and _cuda_home_ok()
    except Exception:
        return False


def _want_cpu_ext() -> bool:
    if _env_flag("MEMFLOW_BUILD_CUDA") and _want_cuda():
        return False
    return _env_flag("MEMFLOW_BUILD_CPU") or _env_flag("MEMFLOW_BUILD_CXX")


def ext_modules():
    try:
        from torch.utils.cpp_extension import CppExtension, CUDAExtension
    except Exception as exc:
        print(f"NOTE: torch.cpp_extension unavailable ({exc}); skipping native ext.",
              file=sys.stderr)
        return []

    include_dirs = [str(CSRC / "include")]
    cxx_args = ["-O3", "-std=c++17"]

    if _want_cuda():
        sources = [
            str(CSRC / "cpp" / "bindings.cpp"),
            str(CSRC / "cpp" / "aepd.cpp"),
            str(CSRC / "cpp" / "block_manager.cpp"),
            str(CSRC / "cpp" / "entropy_cpu.cpp"),
            str(CSRC / "cpp" / "prefetch.cpp"),
            str(CSRC / "cuda" / "entropy_kernel.cu"),
            str(CSRC / "cuda" / "quantize_kernel.cu"),
            str(CSRC / "cuda" / "kv_gather_kernel.cu"),
            str(CSRC / "cuda" / "cusum_kernel.cu"),
            str(CSRC / "cuda" / "pcrp_kernel.cu"),
        ]
        nvcc_args = [
            "-O3",
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "-DMEMFLOW_WITH_CUDA",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
        ]
        print("Building MemFlow CUDA extension (memflow._C)", file=sys.stderr)
        return [
            CUDAExtension(
                name="memflow._C",
                sources=sources,
                include_dirs=include_dirs,
                extra_compile_args={
                    "cxx": cxx_args + ["-DMEMFLOW_WITH_CUDA"],
                    "nvcc": nvcc_args,
                },
            )
        ]

    if _want_cpu_ext():
        sources = [
            str(CSRC / "cpp" / "bindings.cpp"),
            str(CSRC / "cpp" / "aepd.cpp"),
            str(CSRC / "cpp" / "block_manager.cpp"),
            str(CSRC / "cpp" / "entropy_cpu.cpp"),
        ]
        print("Building MemFlow CPU C++ extension (memflow._C)", file=sys.stderr)
        return [
            CppExtension(
                name="memflow._C",
                sources=sources,
                include_dirs=include_dirs,
                extra_compile_args=cxx_args,
            )
        ]

    print(
        "NOTE: native extension not built. "
        "Set MEMFLOW_BUILD_CUDA=1 or MEMFLOW_BUILD_CPU=1 to enable.",
        file=sys.stderr,
    )
    return []


cmdclass = {}
if _want_cuda() or _want_cpu_ext():
    from torch.utils.cpp_extension import BuildExtension

    cmdclass["build_ext"] = BuildExtension.with_options(no_python_abi_suffix=True)


setup(
    name="memflow",
    version="0.2.0",
    description="MemFlow: GPU-oriented generation-phase–aware KV cache retention for scalable LLM inference",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(include=["memflow", "memflow.*"]),
    ext_modules=ext_modules(),
    cmdclass=cmdclass,
    python_requires=">=3.10",
    install_requires=["numpy>=1.24", "torch>=2.1"],
    extras_require={
        "dev": ["pytest>=7.4", "ruff>=0.4"],
        "transformers": ["transformers>=4.40", "accelerate>=0.28"],
        "cuda": ["ninja"],
        "figures": ["matplotlib>=3.7"],
    },
    entry_points={
        "console_scripts": [
            "memflow-demo=memflow.examples.demo_decode:main",
        ],
    },
)
