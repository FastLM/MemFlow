"""MemFlow hyperparameters and phase / tier schedules."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Dict


class GenerationPhase(IntEnum):
    """Autoregressive generation phases."""

    CONTEXT_SCAN = 1  # Phase I
    REASONING = 2  # Phase II
    SYNTHESIS = 3  # Phase III


class QuantTier(Enum):
    """KV residency / precision tiers: HBM(fp16) → CPU(int8) → NVMe(int4/int2)."""

    HBM_FP16 = "hbm_fp16"
    CPU_INT8 = "cpu_int8"
    NVME_INT4 = "nvme_int4"
    NVME_INT2 = "nvme_int2"
    EVICTED = "evicted"


class PrefetchPredictor(str, Enum):
    """PPM predictor family (shared prefetch API; LSTM-lite is default)."""

    LSTM_LITE = "lstm_lite"
    GRU_LITE = "gru_lite"
    MLP = "mlp"
    HMM = "hmm"
    THRESHOLD_CUSUM = "threshold_cusum"
    FIXED_W = "fixed_w"


@dataclass
class AgingRule:
    """Per-phase quantization-aging rule and HBM budget fraction."""

    hbm_budget_frac: float
    hbm_to_cpu: QuantTier
    cpu_to_nvme: QuantTier
    nvme_evict_steps_mul: float  # multiplied by prefetch horizon W


@dataclass
class MemFlowConfig:
    """Default MemFlow controller hyperparameters."""

    # AEPD: Ê_t = β Ê_{t-1} + (1-β) E_t; CUSUM threshold κ, drift δ₀
    aepd_kappa: float = 0.15
    aepd_delta0: float = 0.02
    aepd_beta: float = 0.9
    aepd_trailing_mean_window: int = 512
    aepd_max_transitions: int = 2  # I→II then II→III

    # PCRP: score_φ(j,t) = μ_φ · ā_j + (1-μ_φ) · r_j + σ · 1[sink(j)]
    mu: Dict[GenerationPhase, float] = field(
        default_factory=lambda: {
            GenerationPhase.CONTEXT_SCAN: 0.85,
            GenerationPhase.REASONING: 0.50,
            GenerationPhase.SYNTHESIS: 0.15,
        }
    )
    recency_gamma: float = 0.99
    sink_bonus: float = 5.0
    num_sink_tokens: int = 4
    # HBM budgets: M_I = M_max, M_II = 0.55 M_max, M_III = 0.25 M_max
    budget_frac: Dict[GenerationPhase, float] = field(
        default_factory=lambda: {
            GenerationPhase.CONTEXT_SCAN: 1.00,
            GenerationPhase.REASONING: 0.55,
            GenerationPhase.SYNTHESIS: 0.25,
        }
    )
    m_max_tokens: int | None = None

    # PPM: predictors over f_t = (Ê_t, ΔÊ_t, g_t, σ²_t), horizon W
    ppm_predictor: PrefetchPredictor = PrefetchPredictor.LSTM_LITE
    ppm_hidden: int = 32
    ppm_history: int = 50  # W_h
    ppm_horizon: int = 20  # W
    ppm_var_window: int = 128
    ppm_prefetch_k: int = 256
    ppm_pcie_cap_frac: float = 0.30
    ppm_transition_threshold: float = 0.5
    ppm_kappa_pf_frac: float = 0.6  # Threshold-CUSUM: κ_pf = 0.6 κ
    ppm_mlp_width: int = 64

    bytes_per_token_fp16: float = 1.0
    pcie_peak_gbps: float = 12.0
    nvme_peak_gbps: float = 7.0

    aging: Dict[GenerationPhase, AgingRule] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.aging:
            self.aging = {
                GenerationPhase.CONTEXT_SCAN: AgingRule(
                    hbm_budget_frac=1.0,
                    hbm_to_cpu=QuantTier.CPU_INT8,
                    cpu_to_nvme=QuantTier.NVME_INT4,
                    nvme_evict_steps_mul=3.0,
                ),
                GenerationPhase.REASONING: AgingRule(
                    hbm_budget_frac=0.55,
                    hbm_to_cpu=QuantTier.CPU_INT8,
                    cpu_to_nvme=QuantTier.NVME_INT4,
                    nvme_evict_steps_mul=2.0,
                ),
                GenerationPhase.SYNTHESIS: AgingRule(
                    hbm_budget_frac=0.25,
                    hbm_to_cpu=QuantTier.NVME_INT4,  # Phase III: fp16→int4
                    cpu_to_nvme=QuantTier.NVME_INT2,
                    nvme_evict_steps_mul=1.0,
                ),
            }
            for ph, rule in self.aging.items():
                self.budget_frac[ph] = rule.hbm_budget_frac

    def hbm_budget_tokens(self, phase: GenerationPhase, seq_len: int) -> int:
        """k_max = floor(M_φ / b_KV) in token slots."""
        m_max = self.m_max_tokens if self.m_max_tokens is not None else seq_len
        frac = self.budget_frac[phase]
        return max(1, int(m_max * frac))

    def nvme_evict_age(self, phase: GenerationPhase) -> int:
        return int(self.aging[phase].nvme_evict_steps_mul * self.ppm_horizon)
