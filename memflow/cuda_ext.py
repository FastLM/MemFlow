"""Python facade over the MemFlow CUDA/C++ extension (`memflow._C`).

When the extension is not built, CPU reference implementations from the
pure-Python package are used so demos/tests still run.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple, Union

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


_GPU_CONTROL_PLANE_SYMBOLS = (
    "attention_entropy_device",
    "aepd_state_new",
    "aepd_update_device",
    "pcrp_observe",
    "pcrp_score",
    "pcrp_age",
)


def has_gpu_control_plane() -> bool:
    """True when the device-side AEPD/PCRP kernels are built and a GPU is up."""
    return (
        cuda_available()
        and all(hasattr(_C, name) for name in _GPU_CONTROL_PLANE_SYMBOLS)
    )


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
    if not cuda_available():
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
    if not cuda_available():
        raise RuntimeError("memflow._C CUDA kernels not built; cannot run CUDA quantize_kv")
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
    if not cuda_available():
        raise RuntimeError("memflow._C CUDA kernels not built")
    return _C.dequantize_kv(q_key, q_value, scale_k, scale_v, int(bits))


def gather_kv_rows(src: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    if not cuda_available() or not src.is_cuda:
        return src[indices.long()]
    if not src.is_cuda:
        src = src.cuda()
        indices = indices.cuda()
    return _C.gather_kv_rows(src, indices)


# ---------------------------------------------------------------------------
# GPU control plane: device-side AEPD (CUSUM) + PCRP (score / aging)
# ---------------------------------------------------------------------------

def attention_entropy_device(
    attn_probs: Union[torch.Tensor, np.ndarray],
    step: int,
) -> torch.Tensor:
    """E_t as a CUDA float32[1] tensor WITHOUT host synchronization.

    Feeds the device CUSUM kernel directly so the decode loop stays on GPU.
    """
    if isinstance(attn_probs, np.ndarray):
        attn_probs = torch.from_numpy(np.asarray(attn_probs))
    if not (cuda_available() and hasattr(_C, "attention_entropy_device")):
        import math

        p = attn_probs.float().clamp_min(1e-12)
        h = -(p * p.log()).sum(-1).mean()
        return (h / math.log(max(step, 2))).clamp(0.0, 1.0).reshape(1)
    if not attn_probs.is_cuda:
        attn_probs = attn_probs.cuda()
    return _C.attention_entropy_device(attn_probs, int(step))


def aepd_state_new(window: int = 512) -> torch.Tensor:
    """Allocate zero-initialized device AEPD state (header + ring buffer)."""
    if _C is None or not hasattr(_C, "aepd_state_new"):
        raise RuntimeError("memflow._C GPU control plane not built")
    return _C.aepd_state_new(int(window))


def aepd_update_device(
    e_t: torch.Tensor,
    state: torch.Tensor,
    step: int,
    *,
    kappa: float = 0.15,
    delta0: float = 0.02,
    beta: float = 0.9,
    max_transitions: int = 2,
    sigma2_var_window: int = 128,
    refractory: int = 10,
    fire_on_rise: bool = False,
) -> None:
    """In-place device CUSUM update from a device entropy scalar (no sync)."""
    _C.aepd_update_device(
        e_t, state, int(step), float(kappa), float(delta0), float(beta),
        int(max_transitions), int(sigma2_var_window),
        int(refractory), bool(fire_on_rise),
    )


def pcrp_observe(
    mass: torch.Tensor,
    cum_attn: torch.Tensor,
    last_hit: torch.Tensor,
    step: int,
) -> None:
    """cum_attn += mass; refresh last_hit where mass > 1/N (device, no sync)."""
    _C.pcrp_observe(mass, cum_attn, last_hit, int(step))


def pcrp_score(
    cum_attn: torch.Tensor,
    last_hit: torch.Tensor,
    tier: torch.Tensor,
    is_sink: torch.Tensor,
    phase_dev: torch.Tensor,
    mu_tab: torch.Tensor,
    recency_gamma: float,
    sink_bonus: float,
    step: int,
    obs_steps: int = 0,
    recency_scale: float = 1.0,
) -> torch.Tensor:
    """score_φ(j,t) on device; the phase label is read from device memory."""
    return _C.pcrp_score(
        cum_attn, last_hit, tier, is_sink, phase_dev, mu_tab,
        float(recency_gamma), float(sink_bonus), int(step), int(obs_steps),
        float(recency_scale),
    )


def pcrp_age(
    order: torch.Tensor,
    k_max_dev: torch.Tensor,
    tier: torch.Tensor,
    tier_enter: torch.Tensor,
    phase_dev: torch.Tensor,
    step: int,
    hbm_to_cpu_tab: torch.Tensor,
    cpu_to_nvme_tab: torch.Tensor,
    age_limit_tab: torch.Tensor,
    cpu_dwell: int = 20,
) -> None:
    """Promote top-k_max to HBM; demote/age the rest per phase (device)."""
    _C.pcrp_age(
        order, k_max_dev, tier, tier_enter, phase_dev, int(step),
        hbm_to_cpu_tab, cpu_to_nvme_tab, age_limit_tab, int(cpu_dwell),
    )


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
