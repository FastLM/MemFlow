"""Phase-Conditioned Retention Policy (PCRP)."""

from __future__ import annotations

import math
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
    cum_attn: float = 0.0  # Σ_{t'≤t} α_{t',j}; ā_j = cum_attn / t
    attn_ema: float = 0.0  # h_j = λ h_j + (1-λ) α_{t,j}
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
    promoted: List[Tuple[int, QuantTier]] = field(default_factory=list)  # (token, from)


class PhaseConditionedRetentionPolicy:
    """Phase-specific eviction score and quantization aging.

    score_φ(j, t) = μ_φ · h_j^{(t)} + (1 − μ_φ) · r̃_j^{(t)} + σ · 1[sink(j)]
    where h_j is the attention-history feature (EMA, or ā_j)
          r_j^{(t)} = exp(−γ (t − τ_j))
          r̃_j = r_j · (Σ h / Σ r) so recency cannot dwarf attention mass

    Eviction: sort resident tokens by score, keep top k_max = ⌊M_φ / b_KV⌋ on
    HBM (cold tokens may be re-promoted). Tokens beyond k_max move to the CPU
    tier, then to NVMe after ``cpu_dwell`` steps, and are evicted once older
    than the phase age limit. Cold precision is re-derived at each boundary.
    """

    def __init__(self, config: Optional[MemFlowConfig] = None) -> None:
        self.cfg = config or MemFlowConfig()
        self.tokens: Dict[int, TokenMeta] = {}
        self._t: int = 0
        self.clock_origin: int = 0  # step at which observation starts
        self._last_mass: Optional[np.ndarray] = None
        self.last_mu: float = 1.0
        self.last_budget: int = 0
        self.last_recency_scale: float = 1.0
        self._ks_ema: Optional[float] = None
        self._margin: float = 1.0
        self._prev_hbm: Optional[Set[int]] = None

    def reset(self) -> None:
        self.tokens.clear()
        self._t = 0
        self.clock_origin = 0
        self._last_mass = None
        self.last_mu = 1.0
        self.last_budget = 0
        self.last_recency_scale = 1.0
        self._ks_ema = None
        self._margin = 1.0
        self._prev_hbm = None

    def register_tokens(
        self,
        token_ids: Sequence[int],
        step: int = 0,
        *,
        as_sink_prefix: bool = True,
    ) -> None:
        """Register prompt / newly generated tokens into the resident set."""
        n_sink = self.cfg.num_sink_tokens
        for tid in token_ids:
            if tid in self.tokens:
                continue
            is_sink = as_sink_prefix and tid < n_sink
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
        """Accumulate attention into ā_j and refresh last-hit times τ_j.

        τ_j is refreshed only when token j receives *above-uniform* mass
        (> 1/N over the provided distribution). Softmax attention is
        strictly positive, so a ``mass > 0`` test would refresh every token
        every step, freezing r_j at a constant and degenerating the PCRP
        score to H2O-style cumulative-attention ranking.
        """
        self._t = step
        lam = float(self.cfg.attn_ema_lambda)
        if isinstance(attn_mass, np.ndarray):
            self._last_mass = np.asarray(attn_mass, dtype=np.float64)
            hit_thresh = 1.0 / max(int(attn_mass.shape[0]), 1)
            for j, mass in enumerate(attn_mass.tolist()):
                meta = self.tokens.get(j)
                if meta is None:
                    continue
                m = float(mass)
                meta.cum_attn += m
                meta.attn_ema = lam * meta.attn_ema + (1.0 - lam) * m
                if m > hit_thresh:
                    meta.last_hit = step
            return

        hit_thresh = 1.0 / max(len(attn_mass), 1)
        dense = np.zeros(max(attn_mass) + 1 if attn_mass else 0, dtype=np.float64)
        for j, mass in attn_mass.items():
            meta = self.tokens.get(j)
            m = float(mass)
            if 0 <= int(j) < dense.shape[0]:
                dense[int(j)] = m
            if meta is None:
                continue
            meta.cum_attn += m
            meta.attn_ema = lam * meta.attn_ema + (1.0 - lam) * m
            if m > hit_thresh:
                meta.last_hit = step
        self._last_mass = dense

    def history_of(self, token_id: int, step: int) -> float:
        meta = self.tokens[token_id]
        t = max(step - self.clock_origin, 1)
        return meta.attn_ema if self.cfg.pcrp_use_ema else meta.cum_attn / t

    def recency_mass_scale(
        self,
        step: int,
        resident: Optional[Iterable[int]] = None,
    ) -> float:
        """Scale raw recency so Σ r̃ equals Σ h over the ranked tokens.

        Attention mass is O(1/N) while r_j is O(1). Adding them directly
        lets a small recency weight outrank the tokens that carry attention.
        """
        ids = (
            list(resident)
            if resident is not None
            else [t for t, m in self.tokens.items() if m.tier != QuantTier.EVICTED]
        )
        hist = 0.0
        rec = 0.0
        for j in ids:
            meta = self.tokens[j]
            hist += self.history_of(j, step)
            rec += math.exp(-self.cfg.recency_gamma * max(0, step - meta.last_hit))
        self.last_recency_scale = 0.0 if rec <= 1e-12 else hist / rec
        return self.last_recency_scale

    def score(
        self,
        token_id: int,
        phase: GenerationPhase,
        step: int,
        *,
        recency_scale: Optional[float] = None,
    ) -> float:
        """score_φ(j,t) = μ · h_j + (1−μ) · r̃_j + σ · 1[sink(j)]."""
        meta = self.tokens[token_id]
        mu = self.effective_mu(phase)
        a_bar = self.history_of(token_id, step)
        sink = self.cfg.sink_bonus if meta.is_sink else 0.0
        if self.cfg.pcrp_rank_mass:
            return a_bar + sink
        scale = self.recency_mass_scale(step) if recency_scale is None else recency_scale
        r = math.exp(-self.cfg.recency_gamma * max(0, step - meta.last_hit)) * scale
        return mu * a_bar + (1.0 - mu) * r + sink

    def effective_mu(self, phase: GenerationPhase) -> float:
        """Phase μ, held near 1 while attention is not recency-dominated."""
        mu = float(self.cfg.mu[phase])
        if not self.cfg.pcrp_adaptive_mu or self._last_mass is None:
            self.last_mu = mu
            return mu
        mass = self._last_mass
        w = min(int(self.cfg.pcrp_recency_window), int(mass.shape[0]))
        rec = float(mass[-w:].sum()) if w else 0.0
        lo, hi = self.cfg.pcrp_recency_lo, self.cfg.pcrp_recency_hi
        blend = float(np.clip((rec - lo) / max(hi - lo, 1e-6), 0.0, 1.0))
        mu_eff = (1.0 - blend) * 1.0 + blend * mu
        self.last_mu = mu_eff
        return mu_eff

    def attention_support(self, mass: Optional[np.ndarray] = None) -> Tuple[float, float, int]:
        """Return (recency mass, k*/t, k*) for the current attention row."""
        a = self._last_mass if mass is None else np.asarray(mass, dtype=np.float64)
        if a is None or a.size == 0:
            return 0.0, 1.0, 1
        total = float(a.sum())
        if total > 0:
            a = a / total
        w = min(int(self.cfg.pcrp_recency_window), int(a.size))
        rec = float(a[-w:].sum()) if w else 0.0
        order = np.sort(a)[::-1]
        c = np.cumsum(order)
        k = int(np.searchsorted(c, self.cfg.pcrp_kstar_target) + 1)
        k = max(1, min(k, int(a.size)))
        return rec, k / float(a.size), k

    def kstar_need(self, mass: Optional[np.ndarray] = None) -> int:
        """Causal token count for the configured coverage target, scaled."""
        _, _, k = self.attention_support(mass)
        return max(1, int(math.ceil(self.cfg.pcrp_kstar_scale * k)))

    def budget_for(self, phase: GenerationPhase, seq_len: int) -> int:
        """Track attention support, capped by M_max. Phase only changes the scale."""
        m_max = self.cfg.m_max_tokens if self.cfg.m_max_tokens is not None else seq_len
        phase_k = max(1, int(m_max * self.cfg.budget_frac[phase]))
        if not self.cfg.pcrp_adaptive_budget or self._last_mass is None:
            self.last_budget = phase_k
            return phase_k
        _, _, kstar = self.attention_support()
        beta = float(self.cfg.pcrp_kstar_ema)
        self._ks_ema = float(kstar) if self._ks_ema is None else beta * self._ks_ema + (1.0 - beta) * kstar
        self._update_margin()
        scale = float(self.cfg.pcrp_kstar_scale) * self._margin
        need = int(math.ceil(scale * self._ks_ema))
        floor_frac = float(self.cfg.pcrp_budget_floor_frac)
        floor = 1 if floor_frac <= 0 else max(1, int(floor_frac * m_max))
        k = min(int(m_max), max(floor, need))
        self.last_budget = k
        return k

    def _update_margin(self) -> None:
        """Raise the support margin when the previous keep-set missed the target."""
        if not self.cfg.pcrp_margin_feedback or self._last_mass is None or not self._prev_hbm:
            return
        mass = self._last_mass
        covered = 0.0
        for tid in self._prev_hbm:
            if 0 <= tid < mass.shape[0]:
                covered += float(mass[tid])
        target = float(self.cfg.pcrp_kstar_target)
        if covered < target:
            self._margin = min(float(self.cfg.pcrp_margin_max), self._margin * target / max(covered, 1e-3))
        else:
            self._margin = max(1.0, self._margin * 0.995)

    def on_phase_change(self) -> None:
        """Drop the previous regime's support estimate after a phase fire."""
        self._ks_ema = None
        self._margin = 1.0

    def scores_for(
        self,
        resident: Iterable[int],
        phase: GenerationPhase,
        step: int,
    ) -> Dict[int, float]:
        ids = list(resident)
        scale = self.recency_mass_scale(step, ids)
        return {j: self.score(j, phase, step, recency_scale=scale) for j in ids}

    def _next_tier(self, current: QuantTier, rule: AgingRule) -> QuantTier:
        if current == QuantTier.HBM_FP16:
            return rule.hbm_to_cpu
        if current.location == "cpu":
            return rule.cpu_to_nvme
        return QuantTier.EVICTED

    @staticmethod
    def _rederive(current: QuantTier, rule: AgingRule) -> QuantTier:
        """Precision of the same tier under the current phase (never higher)."""
        target = rule.hbm_to_cpu if current.location == "cpu" else rule.cpu_to_nvme
        if target.location == current.location and target.bits < current.bits:
            return target
        return current

    def evict(
        self,
        phase: GenerationPhase,
        step: int,
        *,
        seq_len: Optional[int] = None,
        resident: Optional[Set[int]] = None,
    ) -> EvictionDecision:
        """Score, sort, demote beyond k_max, age-evict from NVMe."""
        if resident is None:
            resident = {t for t, m in self.tokens.items() if m.tier != QuantTier.EVICTED}
        else:
            resident = set(resident)

        n = seq_len if seq_len is not None else max(len(resident), step)
        k_max = self.budget_for(phase, n)
        rule = self.cfg.aging[phase]
        age_limit = self.cfg.nvme_evict_age(phase)
        dwell = self.cfg.cpu_dwell()

        score_map = self.scores_for(resident, phase, step)
        ranked = sorted(resident, key=lambda j: (score_map[j], j), reverse=True)
        reserve = int(self.cfg.pcrp_recent_reserve)
        if reserve > 0 and ranked:
            newest = sorted(resident)[-min(reserve, k_max, len(resident)) :]
            ranked = newest[::-1] + [j for j in ranked if j not in set(newest)]

        kept_hbm: List[int] = []
        demoted: List[Tuple[int, QuantTier]] = []
        evicted: List[int] = []
        promoted: List[Tuple[int, QuantTier]] = []

        for j in ranked[:k_max]:
            meta = self.tokens[j]
            if meta.tier != QuantTier.HBM_FP16:
                promoted.append((j, meta.tier))
                meta.tier = QuantTier.HBM_FP16
                meta.tier_enter_step = step
            kept_hbm.append(j)

        for j in ranked[k_max:]:
            meta = self.tokens[j]
            age = step - meta.tier_enter_step
            new_tier = meta.tier
            if meta.tier == QuantTier.HBM_FP16 or (
                meta.tier.location == "cpu" and age >= dwell
            ):
                new_tier = self._next_tier(meta.tier, rule)
                meta.tier_enter_step = step
            elif meta.tier.location == "nvme" and age > age_limit:
                new_tier = QuantTier.EVICTED
            else:
                new_tier = self._rederive(meta.tier, rule)
            meta.tier = new_tier
            demoted.append((j, new_tier))
            if new_tier == QuantTier.EVICTED:
                evicted.append(j)

        self._prev_hbm = set(kept_hbm)
        return EvictionDecision(
            kept_hbm=kept_hbm,
            demoted=demoted,
            evicted=evicted,
            scores=score_map,
            budget=k_max,
            promoted=promoted,
        )

    def hbm_set(self) -> Set[int]:
        return {tid for tid, m in self.tokens.items() if m.tier == QuantTier.HBM_FP16}

    def cold_set(self) -> Set[int]:
        return {tid for tid, m in self.tokens.items() if m.tier.is_cold}

    def footprint_bytes(self, bytes_fp16: Optional[float] = None) -> Dict[str, float]:
        """Approximate resident bytes by tier (fp16 / int8 / int4 / int2)."""
        b = bytes_fp16 if bytes_fp16 is not None else self.cfg.bytes_per_token_fp16
        out = {t.value: 0.0 for t in QuantTier}
        for m in self.tokens.values():
            out[m.tier.value] += b * m.tier.bits / 16.0
        return out
