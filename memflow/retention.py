"""Phase-Conditioned Retention Policy (PCRP) — paper §5.2 / Algorithm 1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from memflow.config import (
    AgingRule,
    GenerationPhase,
    MemFlowConfig,
    QuantTier,
)


@dataclass
class TokenMeta:
    """Per-token bookkeeping for scoring and aging."""

    token_id: int
    cum_attn: float = 0.0  # ā_j^{(t)} numerator; divide by t when scoring
    last_hit: int = 0  # τ_j
    tier: QuantTier = QuantTier.HBM_FP16
    tier_enter_step: int = 0
    is_sink: bool = False


@dataclass
class EvictionDecision:
    """Result of one PCRP step."""

    kept_hbm: List[int]
    demoted: List[Tuple[int, QuantTier]]  # token → new tier
    evicted: List[int]
    scores: Dict[int, float] = field(default_factory=dict)
    budget: int = 0


class PhaseConditionedRetentionPolicy:
    """Phase-specific eviction score + quantization aging (Eq. 6, Alg. 1, Table 1).

    score_φ(j, t) = μ_φ · ā_j^{(t)} + (1 − μ_φ) · r_j^{(t)} + σ · 1[sink(j)]
    where ā is time-averaged attention and r_j = exp(−γ (t − τ_j)).
    """

    def __init__(self, config: Optional[MemFlowConfig] = None) -> None:
        self.cfg = config or MemFlowConfig()
        self.tokens: Dict[int, TokenMeta] = {}
        self._t: int = 0

    def reset(self) -> None:
        self.tokens.clear()
        self._t = 0

    def register_tokens(
        self,
        token_ids: Sequence[int],
        step: int = 0,
        *,
        as_sink_prefix: bool = True,
    ) -> None:
        """Register prompt / newly generated tokens into the resident set."""
        n_sink = self.cfg.num_sink_tokens
        for i, tid in enumerate(token_ids):
            if tid in self.tokens:
                continue
            is_sink = as_sink_prefix and (tid < n_sink or i < n_sink)
            # Prefer absolute position for sink detection when ids are positions
            if as_sink_prefix and tid < n_sink:
                is_sink = True
            self.tokens[tid] = TokenMeta(
                token_id=tid,
                last_hit=step,
                tier=QuantTier.HBM_FP16,
                tier_enter_step=step,
                is_sink=is_sink,
            )

    def observe_attention(
        self,
        attn_mass: Dict[int, float] | np.ndarray,
        step: int,
    ) -> None:
        """Accumulate attention mass into ā_j and refresh last-hit times.

        Args:
            attn_mass: mapping token_id → attention mass, or a dense vector
                indexed by position ``0 .. t-1``.
            step: current decode step t.
        """
        self._t = step
        if isinstance(attn_mass, np.ndarray):
            for j, mass in enumerate(attn_mass.tolist()):
                meta = self.tokens.get(j)
                if meta is None:
                    continue
                meta.cum_attn += float(mass)
                if mass > 0:
                    meta.last_hit = step
            return

        for j, mass in attn_mass.items():
            meta = self.tokens.get(j)
            if meta is None:
                continue
            m = float(mass)
            meta.cum_attn += m
            if m > 0:
                meta.last_hit = step

    def score(
        self,
        token_id: int,
        phase: GenerationPhase,
        step: int,
    ) -> float:
        """Eq. (6) for a single token."""
        meta = self.tokens[token_id]
        mu = self.cfg.mu[phase]
        t = max(step, 1)
        a_bar = meta.cum_attn / t
        r = float(np.exp(-self.cfg.recency_gamma * (step - meta.last_hit)))
        sink = self.cfg.sink_bonus if meta.is_sink else 0.0
        return mu * a_bar + (1.0 - mu) * r + sink

    def scores_for(
        self,
        resident: Iterable[int],
        phase: GenerationPhase,
        step: int,
    ) -> Dict[int, float]:
        return {j: self.score(j, phase, step) for j in resident}

    def _next_tier(self, current: QuantTier, rule: AgingRule) -> QuantTier:
        if current == QuantTier.HBM_FP16:
            return rule.hbm_to_cpu
        if current in (QuantTier.CPU_INT8, QuantTier.NVME_INT4):
            # From CPU: go to nvme tier specified; from NVME_INT4 in Phase III → int2
            if current == QuantTier.CPU_INT8:
                return rule.cpu_to_nvme
            if current == QuantTier.NVME_INT4:
                return (
                    QuantTier.NVME_INT2
                    if rule.cpu_to_nvme == QuantTier.NVME_INT2
                    else QuantTier.EVICTED
                )
        if current == QuantTier.NVME_INT2:
            return QuantTier.EVICTED
        return QuantTier.EVICTED

    def evict(
        self,
        phase: GenerationPhase,
        step: int,
        *,
        seq_len: Optional[int] = None,
        resident: Optional[Set[int]] = None,
    ) -> EvictionDecision:
        """Algorithm 1: score, sort, demote beyond k_max, age-evict from NVMe."""
        if resident is None:
            resident = {
                tid
                for tid, m in self.tokens.items()
                if m.tier != QuantTier.EVICTED
            }
        else:
            resident = set(resident)

        n = seq_len if seq_len is not None else max(len(resident), step)
        k_max = self.cfg.hbm_budget_tokens(phase, n)
        rule = self.cfg.aging[phase]
        age_limit = self.cfg.nvme_evict_age(phase)

        score_map = self.scores_for(resident, phase, step)
        ranked = sorted(resident, key=lambda j: score_map[j], reverse=True)

        kept_hbm: List[int] = []
        demoted: List[Tuple[int, QuantTier]] = []
        evicted: List[int] = []

        # Top-k stay / return to HBM fp16
        for j in ranked[:k_max]:
            meta = self.tokens[j]
            if meta.tier != QuantTier.HBM_FP16:
                meta.tier = QuantTier.HBM_FP16
                meta.tier_enter_step = step
            kept_hbm.append(j)

        # Rank > k_max: quantize / promote to next colder tier
        for j in ranked[k_max:]:
            meta = self.tokens[j]
            new_tier = self._next_tier(meta.tier, rule)
            if new_tier != meta.tier:
                meta.tier = new_tier
                meta.tier_enter_step = step
            demoted.append((j, meta.tier))

            # Permanent eviction if aged out on NVMe
            on_nvme = meta.tier in (
                QuantTier.NVME_INT4,
                QuantTier.NVME_INT2,
            )
            if on_nvme and (step - meta.tier_enter_step) > age_limit:
                meta.tier = QuantTier.EVICTED
                evicted.append(j)

        return EvictionDecision(
            kept_hbm=kept_hbm,
            demoted=demoted,
            evicted=evicted,
            scores=score_map,
            budget=k_max,
        )

    def hbm_set(self) -> Set[int]:
        return {
            tid
            for tid, m in self.tokens.items()
            if m.tier == QuantTier.HBM_FP16
        }

    def cold_set(self) -> Set[int]:
        return {
            tid
            for tid, m in self.tokens.items()
            if m.tier
            in (
                QuantTier.CPU_INT8,
                QuantTier.NVME_INT4,
                QuantTier.NVME_INT2,
            )
        }

    def footprint_bytes(self, bytes_fp16: Optional[float] = None) -> Dict[str, float]:
        """Approximate resident bytes by tier (fp16 / int8 / int4 / int2)."""
        b = bytes_fp16 if bytes_fp16 is not None else self.cfg.bytes_per_token_fp16
        scale = {
            QuantTier.HBM_FP16: 1.0,
            QuantTier.CPU_INT8: 0.5,
            QuantTier.NVME_INT4: 0.25,
            QuantTier.NVME_INT2: 0.125,
            QuantTier.EVICTED: 0.0,
        }
        out = {t.value: 0.0 for t in QuantTier}
        for m in self.tokens.values():
            out[m.tier.value] += b * scale[m.tier]
        return out
