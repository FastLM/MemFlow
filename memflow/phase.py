"""Attention Entropy Phase Detector (AEPD) — paper §5.1 / Appendix C."""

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
    g: float = 0.0  # one-sided score (Eq. 5)
    phase: GenerationPhase = GenerationPhase.CONTEXT_SCAN
    transitions: int = 0
    last_fire_step: int = -1
    history: Deque[float] = field(default_factory=lambda: deque(maxlen=512))


class AttentionEntropyPhaseDetector:
    """Classify generation phase via rolling CUSUM on normalized attention entropy.

    Macro entropy signal (Def. 1):
        E_t = H_bar_t / log(t)  ∈ [0, 1]

    Controller (Appendix C, two-sided Page CUSUM with leak β):
        z_t = Ê_t − μ̂_t
        S⁺_t = max{0, β S⁺_{t−1} + (z_t − δ₀)}
        S⁻_t = max{0, β S⁻_{t−1} − (z_t + δ₀)}
        fire if max(S⁺, S⁻) > κ

    Also maintains the one-sided g_t of Eq. (5) for PPM features.
    """

    def __init__(self, config: Optional[MemFlowConfig] = None) -> None:
        self.cfg = config or MemFlowConfig()
        self.state = AEPDState(history=deque(maxlen=self.cfg.aepd_trailing_mean_window))
        self.events: List[PhaseEvent] = []
        self._initialized = False

    def reset(self) -> None:
        self.state = AEPDState(history=deque(maxlen=self.cfg.aepd_trailing_mean_window))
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
        """Compute E_t from attention probabilities.

        Args:
            attn_probs: array of shape (L, H, t) or (H, t) or (t,) with
                attention mass over past keys at decode step ``step``
                (1-indexed length of prefix including current query).
            step: decode step t (≥ 2 for meaningful log t).
        """
        a = np.asarray(attn_probs, dtype=np.float64)
        if a.ndim == 1:
            a = a[None, None, :]
        elif a.ndim == 2:
            a = a[None, :, :]
        # Numerical safety: clamp and renormalize last dim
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
        """E_t from pre-reduced per-head entropies H^{(ℓ,h)}_t (kernel path)."""
        h_bar = float(np.mean(head_entropies))
        denom = np.log(max(step, 2))
        return float(np.clip(h_bar / denom, 0.0, 1.0))

    def update(self, e_t: float, step: int) -> Tuple[GenerationPhase, bool]:
        """Ingest E_t at decode step t; return (phase, fired).

        O(1) scalar updates per step as specified in §5.1 / §5.4.
        """
        cfg = self.cfg
        st = self.state
        e_t = float(np.clip(e_t, 0.0, 1.0))

        if not self._initialized:
            st.ema_entropy = e_t
            st.history.append(e_t)
            self._initialized = True
            return st.phase, False

        # EMA (Eq. 4)
        beta = cfg.aepd_beta
        prev_ema = st.ema_entropy
        st.ema_entropy = beta * st.ema_entropy + (1.0 - beta) * e_t
        st.history.append(st.ema_entropy)

        # Trailing mean residual (Appendix C)
        mu_hat = float(np.mean(st.history))
        z_t = st.ema_entropy - mu_hat

        # Two-sided Page CUSUM with leak β (Eq. 12)
        d0 = cfg.aepd_delta0
        st.s_plus = max(0.0, beta * st.s_plus + (z_t - d0))
        st.s_minus = max(0.0, beta * st.s_minus - (z_t + d0))

        # One-sided g_t (Eq. 5) for PPM feature vector
        delta_ema = abs(st.ema_entropy - prev_ema)
        st.g = max(0.0, st.g + delta_ema - d0)

        fired = False
        score = max(st.s_plus, st.s_minus, st.g)
        if score > cfg.aepd_kappa and st.transitions < cfg.aepd_max_transitions:
            fired = True
            from_phase = st.phase
            if st.phase == GenerationPhase.CONTEXT_SCAN:
                st.phase = GenerationPhase.REASONING
            elif st.phase == GenerationPhase.REASONING:
                st.phase = GenerationPhase.SYNTHESIS
            st.transitions += 1
            st.last_fire_step = step
            # Reset accumulators
            st.s_plus = 0.0
            st.s_minus = 0.0
            st.g = 0.0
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

    def feature_vector(self) -> np.ndarray:
        """f_t = (Ê_t, ΔÊ_t, g_t, σ²_t) for PPM (§5.3)."""
        hist = list(self.state.history)
        if len(hist) < 2:
            delta = 0.0
        else:
            delta = hist[-1] - hist[-2]
        var_w = min(len(hist), self.cfg.ppm_var_window)
        sigma2 = float(np.var(hist[-var_w:])) if var_w > 1 else 0.0
        return np.array(
            [self.state.ema_entropy, delta, self.state.g, sigma2],
            dtype=np.float32,
        )
