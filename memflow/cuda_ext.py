"""Python facade over the MemFlow CUDA/C++ extension (`memflow._C`).

When the extension is not built, CPU reference implementations from the
pure-Python package are used so demos/tests still run.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

_C = None
_LOAD_ERROR: Optional[BaseException] = None

try:
    from memflow import _C as _native  # type: ignore

    _C = _native
except Exception as exc:  # pragma: no cover - optional
    _LOAD_ERROR = exc
    _C = None


def cuda_available() -> bool:
    return (
        _C is not None
        and bool(getattr(_C, "with_cuda", False))
        and torch.cuda.is_available()
    )


def extension_loaded() -> bool:
    return _C is not None


def with_cuda_kernels() -> bool:
    return _C is not None and bool(getattr(_C, "with_cuda", False))


def load_error() -> Optional[BaseException]:
    return _LOAD_ERROR


# ---------------------------------------------------------------------------
# Entropy
# ---------------------------------------------------------------------------

def attention_entropy(
    attn_probs: Union[torch.Tensor, np.ndarray],
    step: int,
) -> float:
    """Macro entropy E_t = H̄_t / log(t). Uses CUDA kernel when available."""
    if isinstance(attn_probs, np.ndarray):
        attn_probs = torch.from_numpy(np.asarray(attn_probs))
    if _C is not None:
        if with_cuda_kernels() and torch.cuda.is_available() and not attn_probs.is_cuda:
            attn_probs = attn_probs.cuda()
        return float(_C.attention_entropy(attn_probs, int(step)))
    # Pure-Python fallback
    from memflow.phase import AttentionEntropyPhaseDetector

    return AttentionEntropyPhaseDetector.macro_entropy_from_attention(
        attn_probs.detach().float().cpu().numpy(), step=step
    )


def attention_entropy_from_logits(logits: torch.Tensor, step: int) -> float:
    if _C is None:
        probs = torch.softmax(logits.float(), dim=-1)
        return attention_entropy(probs, step)
    if not logits.is_cuda:
        logits = logits.cuda()
    return float(_C.attention_entropy_from_logits(logits, int(step)))


def quantize_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    bits: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    if _C is None:
        raise RuntimeError("memflow._C not built; cannot run CUDA quantize_kv")
    if not key.is_cuda:
        key = key.cuda()
        value = value.cuda()
    return _C.quantize_kv(key, value, int(bits))


def dequantize_kv(
    q_key: torch.Tensor,
    q_value: torch.Tensor,
    scale_k: torch.Tensor,
    scale_v: torch.Tensor,
    bits: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if _C is None:
        raise RuntimeError("memflow._C not built")
    return _C.dequantize_kv(q_key, q_value, scale_k, scale_v, int(bits))


def gather_kv_rows(src: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    if _C is None:
        return src[indices.long()]
    if not src.is_cuda:
        src = src.cuda()
        indices = indices.cuda()
    return _C.gather_kv_rows(src, indices)


# ---------------------------------------------------------------------------
# Native controllers
# ---------------------------------------------------------------------------

def make_aepd_controller(
    kappa: float = 0.15,
    delta0: float = 0.02,
    beta: float = 0.9,
) -> Any:
    if _C is None:
        return None
    params = _C.AepdParams()
    params.kappa = kappa
    params.delta0 = delta0
    params.beta = beta
    return _C.AepdController(params)


def make_block_manager(
    block_size: int = 16,
    num_gpu_blocks: int = 1024,
    m_max_tokens: int = 0,
) -> Any:
    if _C is None:
        return None
    params = _C.PcrpParams()
    if m_max_tokens > 0:
        params.m_max_tokens = m_max_tokens
    return _C.PhaseAwareBlockManager(block_size, num_gpu_blocks, params)


def make_prefetch_manager(
    queue_depth: int = 8,
    pcie_cap_frac: float = 0.30,
    chunk_bytes: int = 2 * 1024 * 1024,
) -> Any:
    if _C is None:
        return None
    return _C.AsyncPrefetchManager(queue_depth, pcie_cap_frac, chunk_bytes)


class CudaMemFlowStep:
    """One-shot decode step using native AEPD + entropy kernel.

    Example::

        step = CudaMemFlowStep()
        e_t, fired, phase = step(attn_probs, t)
    """

    def __init__(self, **aepd_kwargs: float) -> None:
        self.ctrl = make_aepd_controller(**aepd_kwargs)
        if self.ctrl is None:
            from memflow.phase import AttentionEntropyPhaseDetector
            from memflow.config import MemFlowConfig

            self._py = AttentionEntropyPhaseDetector(MemFlowConfig())
        else:
            self._py = None

    def __call__(
        self, attn_probs: torch.Tensor, step: int
    ) -> Tuple[float, bool, int]:
        e_t = attention_entropy(attn_probs, step)
        if self.ctrl is not None:
            fired = bool(self.ctrl.update(e_t, int(step)))
            phase = int(self.ctrl.phase())
            return e_t, fired, phase
        assert self._py is not None
        phase, fired = self._py.update(e_t, step)
        return e_t, fired, int(phase)
