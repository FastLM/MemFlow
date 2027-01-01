"""MemFlow hyperparameters and phase / tier schedules."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Dict, List, Optional


class GenerationPhase(IntEnum):
    """Autoregressive generation phases."""

    CONTEXT_SCAN = 1  # Phase I
    REASONING = 2  # Phase II
    SYNTHESIS = 3  # Phase III


class QuantTier(Enum):
    """KV residency / precision tiers: HBM(fp16) → CPU(int8/int4) → NVMe(int4/int2)."""

    HBM_FP16 = "hbm_fp16"
    CPU_INT8 = "cpu_int8"
    CPU_INT4 = "cpu_int4"  # Phase III CPU tier
    NVME_INT4 = "nvme_int4"
    NVME_INT2 = "nvme_int2"
    EVICTED = "evicted"

    @property
    def bits(self) -> int:
        return _TIER_BITS[self]

    @property
    def location(self) -> str:
        return self.value.split("_")[0]

    @property
    def is_cold(self) -> bool:
        return self.location in ("cpu", "nvme")


_TIER_BITS = {
    QuantTier.HBM_FP16: 16,
    QuantTier.CPU_INT8: 8,
    QuantTier.CPU_INT4: 4,
    QuantTier.NVME_INT4: 4,
    QuantTier.NVME_INT2: 2,
    QuantTier.EVICTED: 0,
}


class PrefetchPredictor(str, Enum):
    """PPM predictor family (shared prefetch API; LSTM-lite is default)."""

    LSTM_LITE = "lstm_lite"
    GRU_LITE = "gru_lite"
    MLP = "mlp"
    HMM = "hmm"
    THRESHOLD_CUSUM = "threshold_cusum"
    FIXED_W = "fixed_w"
    ORACLE = "oracle"  # offline upper bound; needs MemFlowConfig.oracle_boundaries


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
    # Nominal values are ceilings. With aepd_adaptive, each episode sets
    # κ and δ₀ from its own warmup jitter, clipped into these ceilings.
    aepd_kappa: float = 0.15
    aepd_delta0: float = 0.02
    aepd_beta: float = 0.9
    aepd_trailing_mean_window: int = 64
    aepd_max_transitions: int = 2  # I→II then II→III
    # After a fire the baseline restarts and detection pauses while the EMA
    # settles, so one entropy drop cannot consume both transitions.
    aepd_refractory: int = 24
    # After the refractory, keep detection paused until the EMA has settled
    # onto the new entropy level, capped by this many extra steps.
    aepd_settle: int = 40
    # Phases advance on entropy drops; S⁺ is tracked but does not fire by default.
    aepd_fire_on_rise: bool = False
    aepd_adaptive: bool = True
    aepd_warmup: int = 32
    aepd_kappa_floor: float = 0.025
    aepd_delta_floor: float = 0.004
    aepd_kappa_mult: float = 4.0
    aepd_delta_mult: float = 0.5
    # Also advance phase when attention support shrinks or recency mass rises.
    # Entropy alone misses those retention-relevant shifts.
    # Off by default: on the recorded GPU traces a structure CUSUM fired on
    # nearly every episode and the extra phase changes lowered coverage.
    aepd_structure: bool = False
    aepd_structure_mult: float = 6.0

    # PCRP ranks by the latest attention mass. A causal keep-set cannot see
    # the next row, and on the recorded traces the previous row is the best
    # available predictor. Recency mixing stays available but is off: an
    # O(1) recency bonus previously outranked the tokens that carry mass.
    attn_ema_lambda: float = 0.0
    pcrp_use_ema: bool = True
    pcrp_rank_mass: bool = True
    pcrp_adaptive_mu: bool = True
    pcrp_recency_window: int = 64
    pcrp_recency_lo: float = 0.40
    pcrp_recency_hi: float = 0.65
    pcrp_adaptive_budget: bool = True
    # Residency is the support of the latest row at this coverage target,
    # inflated by a margin that rises when the previous keep-set missed
    # the target. M_max is only a cap. Phase does not apply a fixed cut.
    pcrp_kstar_target: float = 0.98
    pcrp_kstar_scale: float = 1.0
    pcrp_kstar_ema: float = 0.80
    pcrp_margin_feedback: bool = True
    pcrp_margin_max: float = 1.8
    # 0 lets residency follow measured support. A positive floor holds a
    # minimum fraction of M_max.
    pcrp_budget_floor_frac: float = 0.0
    # Tokens at the tail reserved before score ranking. 0 disables the reserve.
    pcrp_recent_reserve: int = 0
    pcrp_phase_scale: Dict[GenerationPhase, float] = field(
        default_factory=lambda: {
            GenerationPhase.CONTEXT_SCAN: 1.00,
            GenerationPhase.REASONING: 0.97,
            GenerationPhase.SYNTHESIS: 0.94,
        }
    )
    mu: Dict[GenerationPhase, float] = field(
        default_factory=lambda: {
            GenerationPhase.CONTEXT_SCAN: 0.85,
            GenerationPhase.REASONING: 0.50,
            GenerationPhase.SYNTHESIS: 0.15,
        }
    )
    # Exponent rate in r_j = exp(-gamma * (t - tau_j)). -ln(0.97) gives
    # r_j = 0.97^(t - tau_j), a soft recency window of roughly 200 steps.
    recency_gamma: float = -math.log(0.97)  # ~0.0305
    # Off by default: forcing sinks into HBM displaced tokens with more
    # attention mass. A positive bonus still pins the prefix when requested.
    sink_bonus: float = 0.0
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
    # M_max = frac × Full-KV bytes, clipped by free HBM. The GPU controller
    # uses this whenever m_max_tokens is None; the CPU reference uses it only
    # when ``auto_m_max`` is set.
    m_max_fullkv_frac: float = 0.45
    m_max_free_hbm_frac: float = 0.90
    auto_m_max: bool = False
    iso_peak_bytes: Optional[float] = None  # hard cap on peak HBM KV bytes
    # Dwell time on the CPU tier before CPU→NVMe, in units of W.
    cpu_dwell_mul: float = 1.0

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
    ppm_enabled: bool = True
    ppm_step_ms: float = 5.0  # nominal decode step used for the per-step DMA cap
    oracle_boundaries: List[int] = field(default_factory=list)

    bytes_per_token_fp16: float = 1.0
    pcie_peak_gbps: float = 12.0  # GB/s
    nvme_peak_gbps: float = 7.0  # GB/s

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
                    # Keep the Phase I recoverability window. Shortening it
                    # on later phases permanently dropped tokens that still
                    # received attention after a boundary.
                    nvme_evict_steps_mul=3.0,
                ),
                GenerationPhase.SYNTHESIS: AgingRule(
                    hbm_budget_frac=0.25,
                    hbm_to_cpu=QuantTier.CPU_INT4,
                    cpu_to_nvme=QuantTier.NVME_INT2,
                    nvme_evict_steps_mul=3.0,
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

    def cpu_dwell(self) -> int:
        return max(1, int(self.cpu_dwell_mul * self.ppm_horizon))

    def resolve_m_max(
        self,
        seq_len: int,
        bytes_per_token: Optional[float] = None,
        free_hbm_bytes: Optional[float] = None,
    ) -> int:
        """M_max in tokens: explicit or frac × Full-KV, clipped by caps."""
        b = max(bytes_per_token or self.bytes_per_token_fp16, 1.0)
        if self.m_max_tokens is not None:
            m = int(self.m_max_tokens)
        else:
            m = int(self.m_max_fullkv_frac * seq_len)
        if free_hbm_bytes is not None:
            m = min(m, int(free_hbm_bytes * self.m_max_free_hbm_frac / b))
        if self.iso_peak_bytes is not None:
            m = min(m, int(self.iso_peak_bytes / b))
        return max(1, m)

    def prefetch_cap_bytes(self) -> float:
        """Per-step prefetch allowance: B_pf ≤ 0.3 · B_PCIe over one step."""
        return self.ppm_pcie_cap_frac * self.pcie_peak_gbps * 1e9 * self.ppm_step_ms * 1e-3

    def miss_cost_ms(self, tier: QuantTier, num_tokens: int = 1) -> float:
        """Tier- and size-specific reload cost c_miss (ms)."""
        nbytes = num_tokens * self.bytes_per_token_fp16 * tier.bits / 16.0
        if tier.location == "cpu":
            return nbytes / (self.pcie_peak_gbps * 1e9) * 1e3
        if tier.location == "nvme":
            return nbytes * (1.0 / self.nvme_peak_gbps + 1.0 / self.pcie_peak_gbps) / 1e9 * 1e3
        return 0.0

    def ablation(self, variant: str) -> "MemFlowConfig":
        """Return a copy with one component disabled.

        Variants: ``full``, ``no_aepd`` (static μ=0.5, 0.4·M_max),
        ``no_aging`` (binary retain/evict), ``no_ppm``, ``fixed_w``,
        ``no_phase3`` (only the I→II contraction), ``oracle``.
        """
        cfg = copy.deepcopy(self)
        if variant == "full":
            pass
        elif variant == "no_aepd":
            # Keep the support-tracking budget, but freeze the phase label
            # so the ablation isolates detection from retention scoring.
            cfg.aepd_max_transitions = 0
            cfg.aepd_structure = False
            cfg.pcrp_adaptive_mu = False
            mu_i = cfg.mu[GenerationPhase.CONTEXT_SCAN]
            for ph in GenerationPhase:
                cfg.mu[ph] = mu_i
                cfg.budget_frac[ph] = 1.0
                cfg.aging[ph].hbm_budget_frac = 1.0
            cfg.ppm_enabled = False
        elif variant == "no_aging":
            for ph in GenerationPhase:
                cfg.aging[ph].hbm_to_cpu = QuantTier.EVICTED
                cfg.aging[ph].cpu_to_nvme = QuantTier.EVICTED
        elif variant == "no_ppm":
            cfg.ppm_enabled = False
        elif variant == "fixed_w":
            cfg.ppm_predictor = PrefetchPredictor.FIXED_W
        elif variant == "no_phase3":
            cfg.aepd_max_transitions = 1
        elif variant == "oracle":
            cfg.ppm_predictor = PrefetchPredictor.ORACLE
        else:
            raise ValueError(f"unknown ablation variant: {variant}")
        return cfg
