"""Proactive Prefetch Manager (PPM)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from memflow.config import GenerationPhase, MemFlowConfig
from memflow.predictors import (
    LSTMLite,
    PredictorKind,
    TransitionPredictor,
    build_predictor,
)
from memflow.retention import PhaseConditionedRetentionPolicy

# Re-export for backward compatibility
__all__ = [
    "LSTMLite",
    "PrefetchOrder",
    "ProactivePrefetchManager",
    "PredictorKind",
]


@dataclass
class PrefetchOrder:
    """DMA / staging request issued by PPM."""

    step: int
    predicted_phase: GenerationPhase
    token_ids: List[int]
    probability: float
    bytes_estimate: float = 0.0
    predictor: str = "lstm_lite"


@dataclass
class PPMState:
    staging: Set[int] = field(default_factory=set)
    last_order: Optional[PrefetchOrder] = None


class ProactivePrefetchManager:
    """Forecast phase transitions W steps ahead and pre-warm cold KV blocks.

    Prefetch candidate set under predicted next phase φ̂_{t+W}:
        F_t = top-K_{j ∉ HBM} score_{φ̂_{t+W}}(j, t+W)

    Predictors share this API (LSTM-lite default; also GRU-lite, MLP-W_h,
    HMM, Threshold-CUSUM, Fixed-W). Prefetch only promotes to a staging
    buffer; PCRP owns live HBM eviction. Bandwidth cap: B_pf ≤ 0.3 B_PCIe.
    """

    NEXT_PHASE = {
        GenerationPhase.CONTEXT_SCAN: GenerationPhase.REASONING,
        GenerationPhase.REASONING: GenerationPhase.SYNTHESIS,
        GenerationPhase.SYNTHESIS: GenerationPhase.SYNTHESIS,
    }

    def __init__(
        self,
        config: Optional[MemFlowConfig] = None,
        predictor: Optional[TransitionPredictor] = None,
        device: str = "cpu",
        *,
        model: Optional[torch.nn.Module] = None,  # legacy: wrap as LSTM-lite
    ) -> None:
        self.cfg = config or MemFlowConfig()
        self.device = device
        if predictor is not None:
            self.predictor = predictor
        else:
            kind = PredictorKind(self.cfg.ppm_predictor)
            self.predictor = build_predictor(kind, self.cfg, device=device)
            if model is not None and hasattr(self.predictor, "model"):
                self.predictor.model = model.to(device)  # type: ignore[attr-defined]
                self.predictor._trained = True  # type: ignore[attr-defined]
        self.state = PPMState()

    @property
    def _trained(self) -> bool:
        return bool(getattr(self.predictor, "_trained", not self.predictor.trainable))

    def reset(self) -> None:
        self.predictor.reset()
        self.state = PPMState()

    def on_prefill(self, prompt_len: int) -> None:
        self.predictor.on_prefill(prompt_len)

    def on_phase_fire(self, step: int, phase: GenerationPhase) -> None:
        self.predictor.on_phase_fire(step, phase)

    def load_weights(self, path: str) -> None:
        if not hasattr(self.predictor, "load_state_dict"):
            raise TypeError(f"{type(self.predictor).__name__} has no learned weights")
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.predictor.load_state_dict(ckpt)  # type: ignore[attr-defined]

    def save_weights(self, path: str) -> None:
        if not hasattr(self.predictor, "state_dict"):
            raise TypeError(f"{type(self.predictor).__name__} has no learned weights")
        torch.save(self.predictor.state_dict(), path)  # type: ignore[attr-defined]

    def push_features(self, f_t: np.ndarray, step: int = 0) -> None:
        self.predictor.push(f_t, step)

    def transition_probability(self) -> float:
        """P(phase transition within next W steps)."""
        return self.predictor.probability()

    def maybe_prefetch(
        self,
        step: int,
        current_phase: GenerationPhase,
        pcrp: PhaseConditionedRetentionPolicy,
        *,
        force: bool = False,
    ) -> Optional[PrefetchOrder]:
        """Issue prefetch if predicted transition probability exceeds threshold."""
        if not self.cfg.ppm_enabled and not force:
            return None
        prob = self.transition_probability()
        if not force and prob < self.cfg.ppm_transition_threshold:
            if self.state.staging and prob < 0.25:
                self.state.staging.clear()
            return None

        next_phase = self.NEXT_PHASE[current_phase]
        if next_phase == current_phase or (
            not force and int(current_phase) > self.cfg.aepd_max_transitions
        ):
            return None

        hbm = pcrp.hbm_set()
        cold = pcrp.cold_set()
        if not cold:
            return None

        t_future = step + self.cfg.ppm_horizon
        scores = {
            j: pcrp.score(j, next_phase, t_future) for j in cold if j not in hbm
        }
        if not scores:
            return None

        k = self.cfg.ppm_prefetch_k
        ranked = sorted(scores, key=scores.get, reverse=True)[:k]

        # B_pf ≤ 0.3·B_PCIe per step; already-staged tokens cost nothing.
        cap = self.cfg.prefetch_cap_bytes()
        kept: List[int] = []
        moved = 0.0
        for j in ranked:
            if j in self.state.staging:
                kept.append(j)
                continue
            cost = self.cfg.bytes_per_token_fp16 * pcrp.tokens[j].tier.bits / 16.0
            if moved + cost > cap and (kept or moved > 0):
                break
            moved += cost
            kept.append(j)
        ranked = kept

        self.state.staging = set(ranked)
        order = PrefetchOrder(
            step=step,
            predicted_phase=next_phase,
            token_ids=ranked,
            probability=prob,
            bytes_estimate=moved,
            predictor=PredictorKind(self.cfg.ppm_predictor).value,
        )
        self.state.last_order = order
        return order

    def commit_staging_to_hbm(
        self,
        pcrp: PhaseConditionedRetentionPolicy,
        step: int,
        promoted: Optional[Sequence[int]] = None,
    ) -> List[int]:
        """Consume staging at a real transition.

        With ``promoted`` (the tokens PCRP chose for HBM) this only reports
        which of them were already staged, so the budget stays intact.
        Without it, staged cold tokens are promoted directly.
        """
        from memflow.config import QuantTier

        if promoted is not None:
            hits = [t for t in promoted if t in self.state.staging]
            self.state.staging.clear()
            return hits
        out: List[int] = []
        for tid in sorted(self.state.staging):
            meta = pcrp.tokens.get(tid)
            if meta is None or not meta.tier.is_cold:
                continue
            meta.tier = QuantTier.HBM_FP16
            meta.tier_enter_step = step
            out.append(tid)
        self.state.staging.clear()
        return out

    def release_staging(self) -> None:
        self.state.staging.clear()

    def fit(
        self,
        episodes: Sequence[Tuple[np.ndarray, np.ndarray]],
        *,
        epochs: int = 20,
        lr: float = 1e-3,
        batch_size: int = 32,
    ) -> Dict[str, float]:
        """Train / calibrate the active predictor on labeled episodes."""
        return self.predictor.fit(
            episodes, epochs=epochs, lr=lr, batch_size=batch_size
        )

    @staticmethod
    def build_labels(
        transition_steps: Sequence[int],
        T: int,
        horizon: int,
    ) -> np.ndarray:
        """Binary label: 1 if any transition falls in (t, t+horizon]."""
        labels = np.zeros(T, dtype=np.float32)
        for t in range(T):
            for ts in transition_steps:
                if t < ts <= t + horizon:
                    labels[t] = 1.0
                    break
        return labels
