"""Hyperparameters from MemFlow paper Table 8 (ATC '26)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Dict


class GenerationPhase(IntEnum):
    """Three generation phases (paper §3.2 / §5)."""

    CONTEXT_SCAN = 1  # Phase I
    REASONING = 2  # Phase II
    SYNTHESIS = 3  # Phase III


class QuantTier(Enum):
    """KV residency / precision tiers (paper Figure 4 / Table 1)."""

    HBM_FP16 = "hbm_fp16"
    CPU_INT8 = "cpu_int8"
    NVME_INT4 = "nvme_int4"
    NVME_INT2 = "nvme_int2"
    EVICTED = "evicted"


@dataclass
class AgingRule:
    """One row of Table 1: quantization-aging schedule per phase."""

    hbm_budget_frac: float
    hbm_to_cpu: QuantTier
    cpu_to_nvme: QuantTier
    nvme_evict_steps_mul: float  # multiplied by W


@dataclass
class MemFlowConfig:
    """Fixed hyperparameters (paper Table 8 + Table 1)."""

    # AEPD (§5.1 / Appendix C)
    aepd_kappa: float = 0.15
    aepd_delta0: float = 0.02
    aepd_beta: float = 0.9  # EMA + CUSUM leak
    aepd_trailing_mean_window: int = 512
    aepd_max_transitions: int = 2  # I→II then II→III

    # PCRP (§5.2)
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
    budget_frac: Dict[GenerationPhase, float] = field(
        default_factory=lambda: {
            GenerationPhase.CONTEXT_SCAN: 1.00,  # M_I = M_max
            GenerationPhase.REASONING: 0.55,  # M_II
            GenerationPhase.SYNTHESIS: 0.25,  # M_III
        }
    )
    # Max HBM token slots (set from model/hardware). None → use full resident.
    m_max_tokens: int | None = None

    # PPM (§5.3 / Appendix C)
    ppm_hidden: int = 32
    ppm_history: int = 50  # W_h
    ppm_horizon: int = 20  # W
    ppm_var_window: int = 128
    ppm_prefetch_k: int = 256
    ppm_pcie_cap_frac: float = 0.30
    ppm_transition_threshold: float = 0.5

    # Bytes / bandwidth (for accounting; device-specific)
    bytes_per_token_fp16: float = 1.0  # relative unit; set absolutely by caller
    pcie_peak_gbps: float = 12.0
    nvme_peak_gbps: float = 7.0

    # Aging schedule Table 1
    aging: Dict[GenerationPhase, AgingRule] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.aging:
            w = float(self.ppm_horizon)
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
            # keep budget_frac aligned with aging table
            for ph, rule in self.aging.items():
                self.budget_frac[ph] = rule.hbm_budget_frac
            _ = w  # W used via ppm_horizon in eviction age checks

    def hbm_budget_tokens(self, phase: GenerationPhase, seq_len: int) -> int:
        """Return k_max = floor(M_phi / b_KV) in token slots."""
        m_max = self.m_max_tokens if self.m_max_tokens is not None else seq_len
        frac = self.budget_frac[phase]
        return max(1, int(m_max * frac))

    def nvme_evict_age(self, phase: GenerationPhase) -> int:
        return int(self.aging[phase].nvme_evict_steps_mul * self.ppm_horizon)
