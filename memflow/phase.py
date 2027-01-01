"""Attention Entropy Phase Detector (AEPD)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple
from collections import deque

import numpy as np

from memflow.config import GenerationPhase, MemFlowConfig


@dataclass
class PhaseEvent:
    """Recorded phase transition."""

    step: int
    from_phase: GenerationPhase
    to_phase: GenerationPhase
    cusum: float
    entropy: float


@dataclass
class AEPDState:
    ema_entropy: float = 0.0
    s_plus: float = 0.0
    s_minus: float = 0.0
    g: float = 0.0  # g_t = max(0, g_{t-1} + |ΔÊ_t| - δ₀)
    phase: GenerationPhase = GenerationPhase.CONTEXT_SCAN
    transitions: int = 0
    last_fire_step: int = -1
    history: Deque[float] = field(default_factory=lambda: deque(maxlen=512))
    baseline: Deque[float] = field(default_factory=lambda: deque(maxlen=512))
    baseline_sum: float = 0.0
    delta: float = 0.0  # signed ΔÊ_t
    score: float = 0.0  # CUSUM score compared against κ
    cooldown: int = 0
    settle_left: int = 0
    kappa: float = 0.15
    delta0: float = 0.02
    thresholds_ready: bool = False
    warmup_ema: List[float] = field(default_factory=list)
    steps_seen: int = 0
    recency_ema: float = 0.0
    support_ema: float = 0.0
    recency_base: float = 0.0
    support_base: float = 0.0
    recency_sd: float = 0.01
    support_sd: float = 0.01
    s_recency: float = 0.0
    s_support: float = 0.0
    structure_ready: bool = False
    warmup_recency: List[float] = field(default_factory=list)
    warmup_support: List[float] = field(default_factory=list)


class AttentionEntropyPhaseDetector:
    """Classify generation phase via CUSUM on normalized attention entropy.

    Macro entropy:
        H^{(ℓ,h)}_t = -Σ_j α^{(ℓ,h)}_{t,j} log α^{(ℓ,h)}_{t,j}
        H̄_t = (L H)^{-1} Σ_{ℓ,h} H^{(ℓ,h)}_t
        E_t = H̄_t / log(t) ∈ [0, 1]

    EMA:
        Ê_t = β Ê_{t-1} + (1 - β) E_t

    Two-sided Page CUSUM with leak β (residual z_t = Ê_t - μ̂_t):
        S⁺_t = max{0, β S⁺_{t-1} + (z_t - δ₀)}
        S⁻_t = max{0, β S⁻_{t-1} - (z_t + δ₀)}
        fire if max(S⁻, g_t) > κ (S⁺ included only with aepd_fire_on_rise)

    After a fire the baseline μ̂_t restarts at the raw E_t and detection
    pauses for ``aepd_refractory`` steps, so one drop fires once.

    One-sided score for PPM features:
        g_t = max(0, g_{t-1} + |Ê_t - Ê_{t-1}| - δ₀)
    """

    def __init__(self, config: Optional[MemFlowConfig] = None) -> None:
        self.cfg = config or MemFlowConfig()
        self.state = AEPDState(
            history=deque(maxlen=max(self.cfg.ppm_var_window, 2)),
            baseline=deque(maxlen=self.cfg.aepd_trailing_mean_window),
            kappa=self.cfg.aepd_kappa,
            delta0=self.cfg.aepd_delta0,
            thresholds_ready=not self.cfg.aepd_adaptive,
        )
        self.events: List[PhaseEvent] = []
        self._initialized = False

    def reset(self) -> None:
        self.state = AEPDState(
            history=deque(maxlen=max(self.cfg.ppm_var_window, 2)),
            baseline=deque(maxlen=self.cfg.aepd_trailing_mean_window),
            kappa=self.cfg.aepd_kappa,
            delta0=self.cfg.aepd_delta0,
            thresholds_ready=not self.cfg.aepd_adaptive,
        )
        self.events.clear()
        self._initialized = False

    @property
    def phase(self) -> GenerationPhase:
        return self.state.phase

    @staticmethod
    def macro_entropy_from_attention(
        attn_probs: np.ndarray,
        step: int,
    ) -> float:
        """E_t = mean_{ℓ,h}[-Σ_j α log α] / log(t).

        Args:
            attn_probs: (L, H, t), (H, t), or (t,) attention masses.
            step: decode step t (≥ 2 for meaningful log t).
        """
        a = np.asarray(attn_probs, dtype=np.float64)
        if a.ndim == 1:
            a = a[None, None, :]
        elif a.ndim == 2:
            a = a[None, :, :]
        a = np.clip(a, 1e-12, 1.0)
        a = a / a.sum(axis=-1, keepdims=True)
        ent = -(a * np.log(a)).sum(axis=-1)  # (L, H)
        h_bar = float(ent.mean())
        denom = np.log(max(step, 2))
        return float(np.clip(h_bar / denom, 0.0, 1.0))

    @staticmethod
    def macro_entropy_from_per_head(
        head_entropies: np.ndarray,
        step: int,
    ) -> float:
        """E_t from pre-reduced per-head entropies H^{(ℓ,h)}_t."""
        h_bar = float(np.mean(head_entropies))
        denom = np.log(max(step, 2))
        return float(np.clip(h_bar / denom, 0.0, 1.0))

    def _push_baseline(self, x: float) -> None:
        st = self.state
        if len(st.baseline) == st.baseline.maxlen:
            st.baseline_sum -= st.baseline[0]
        st.baseline.append(x)
        st.baseline_sum += x

    def update(self, e_t: float, step: int) -> Tuple[GenerationPhase, bool]:
        """Ingest E_t at decode step t; return (phase, fired). O(1) scalar work."""
        cfg = self.cfg
        st = self.state
        e_t = float(np.clip(e_t, 0.0, 1.0))

        if not self._initialized:
            st.ema_entropy = e_t
            st.history.append(e_t)
            self._push_baseline(e_t)
            st.warmup_ema.append(e_t)
            st.steps_seen = 1
            self._initialized = True
            return st.phase, False

        # Ê_t = β Ê_{t-1} + (1 - β) E_t
        beta = cfg.aepd_beta
        prev_ema = st.ema_entropy
        st.ema_entropy = beta * prev_ema + (1.0 - beta) * e_t
        st.history.append(st.ema_entropy)
        st.delta = st.ema_entropy - prev_ema
        st.steps_seen += 1
        self._maybe_calibrate()

        if st.cooldown > 0 or st.settle_left > 0:
            # Let the EMA settle onto the new level before re-arming.
            if st.cooldown > 0:
                st.cooldown -= 1
            if st.settle_left > 0:
                st.settle_left -= 1
            self._push_baseline(e_t)
            settled = abs(st.ema_entropy - e_t) <= max(st.delta0, 1e-3)
            if st.cooldown == 0 and (settled or st.settle_left == 0):
                st.settle_left = 0
            elif st.cooldown == 0 and not settled:
                st.settle_left = max(st.settle_left, 1)
            return st.phase, False

        # z_t = Ê_t - μ̂_t
        self._push_baseline(st.ema_entropy)
        z_t = st.ema_entropy - st.baseline_sum / len(st.baseline)

        d0 = st.delta0
        st.s_plus = max(0.0, beta * st.s_plus + (z_t - d0))
        st.s_minus = max(0.0, beta * st.s_minus - (z_t + d0))
        move = abs(st.delta) if cfg.aepd_fire_on_rise else max(0.0, -st.delta)
        st.g = max(0.0, st.g + move - d0)

        score = max(st.s_minus, st.g)
        if cfg.aepd_fire_on_rise:
            score = max(score, st.s_plus)
        st.score = score
        fired = False
        limit = min(cfg.aepd_max_transitions, 2)
        # Adaptive mode waits until warmup has set this episode's κ / δ₀.
        armed = (not cfg.aepd_adaptive) or st.thresholds_ready
        if armed and score > st.kappa and st.transitions < limit:
            fired = True
            from_phase = st.phase
            st.phase = GenerationPhase(min(3, int(st.phase) + 1))
            st.transitions += 1
            st.last_fire_step = step
            st.s_plus = st.s_minus = st.g = st.score = 0.0
            st.baseline.clear()
            st.baseline_sum = 0.0
            self._push_baseline(e_t)
            st.cooldown = cfg.aepd_refractory
            st.settle_left = cfg.aepd_settle
            self.events.append(
                PhaseEvent(
                    step=step,
                    from_phase=from_phase,
                    to_phase=st.phase,
                    cusum=score,
                    entropy=st.ema_entropy,
                )
            )

        return st.phase, fired

    def observe_structure(
        self,
        recency: float,
        support: float,
        step: int,
    ) -> Tuple[GenerationPhase, bool]:
        """Advance phase when recency rises or attention support shrinks.

        ``support`` is k*/t for the configured coverage target. Thresholds
        come from this episode's warmup jitter, so a quiet trace does not
        inherit another trace's scale.
        """
        cfg = self.cfg
        st = self.state
        if not cfg.aepd_structure or not self._initialized:
            return st.phase, False
        recency = float(recency)
        support = float(support)
        beta = cfg.aepd_beta
        if not st.structure_ready and not st.warmup_recency:
            st.recency_ema = recency
            st.support_ema = support
        else:
            st.recency_ema = beta * st.recency_ema + (1.0 - beta) * recency
            st.support_ema = beta * st.support_ema + (1.0 - beta) * support

        if not st.structure_ready:
            st.warmup_recency.append(st.recency_ema)
            st.warmup_support.append(st.support_ema)
            if len(st.warmup_recency) < cfg.aepd_warmup:
                return st.phase, False
            st.recency_base = float(np.mean(st.warmup_recency))
            st.support_base = float(np.mean(st.warmup_support))
            st.recency_sd = float(max(np.std(st.warmup_recency), 1e-3))
            st.support_sd = float(max(np.std(st.warmup_support), 1e-3))
            st.structure_ready = True
            return st.phase, False

        if st.cooldown > 0 or st.settle_left > 0:
            return st.phase, False

        # Positive CUSUM on a recency rise or a support drop, in warmup-sd units.
        st.s_recency = max(0.0, beta * st.s_recency + (st.recency_ema - st.recency_base) / st.recency_sd - 0.25)
        st.s_support = max(0.0, beta * st.s_support + (st.support_base - st.support_ema) / st.support_sd - 0.25)
        score = max(st.s_recency, st.s_support)
        st.score = max(st.score, score)
        limit = min(cfg.aepd_max_transitions, 2)
        if score > cfg.aepd_structure_mult and st.transitions < limit:
            from_phase = st.phase
            st.phase = GenerationPhase(min(3, int(st.phase) + 1))
            st.transitions += 1
            st.last_fire_step = step
            st.s_plus = st.s_minus = st.g = st.score = 0.0
            st.s_recency = st.s_support = 0.0
            st.recency_base = st.recency_ema
            st.support_base = st.support_ema
            st.baseline.clear()
            st.baseline_sum = 0.0
            self._push_baseline(st.ema_entropy)
            st.cooldown = cfg.aepd_refractory
            st.settle_left = cfg.aepd_settle
            self.events.append(
                PhaseEvent(
                    step=step,
                    from_phase=from_phase,
                    to_phase=st.phase,
                    cusum=score,
                    entropy=st.ema_entropy,
                )
            )
            return st.phase, True
        return st.phase, False

    def _maybe_calibrate(self) -> None:
        """Set this episode's κ and δ₀ from warmup EMA jitter."""
        cfg = self.cfg
        st = self.state
        if not cfg.aepd_adaptive or st.thresholds_ready:
            return
        st.warmup_ema.append(st.ema_entropy)
        if len(st.warmup_ema) < cfg.aepd_warmup:
            return
        arr = np.asarray(st.warmup_ema, dtype=np.float64)
        level_sd = float(np.std(arr))
        diff_sd = float(np.std(np.diff(arr))) if len(arr) > 2 else level_sd
        st.delta0 = float(np.clip(
            cfg.aepd_delta_mult * max(diff_sd, 1e-4),
            cfg.aepd_delta_floor,
            cfg.aepd_delta0,
        ))
        st.kappa = float(np.clip(
            cfg.aepd_kappa_mult * max(level_sd, diff_sd, 1e-4),
            cfg.aepd_kappa_floor,
            cfg.aepd_kappa,
        ))
        st.thresholds_ready = True

    @property
    def kappa(self) -> float:
        return float(self.state.kappa)

    def feature_vector(self) -> np.ndarray:
        """PPM input f_t = (Ê_t, ΔÊ_t, g_t, σ²_t).

        The third feature is the CUSUM score AEPD compares against κ, so
        Threshold-CUSUM (κ_pf = 0.6κ) fires ahead of the hard boundary.
        """
        hist = list(self.state.history)[-self.cfg.ppm_var_window :]
        sigma2 = float(np.var(hist)) if len(hist) > 1 else 0.0
        st = self.state
        return np.array([st.ema_entropy, st.delta, st.score, sigma2], dtype=np.float32)
