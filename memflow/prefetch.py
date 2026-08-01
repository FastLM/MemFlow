"""Proactive Prefetch Manager (PPM) — paper §5.3 / Appendix C."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn

from memflow.config import GenerationPhase, MemFlowConfig
from memflow.retention import PhaseConditionedRetentionPolicy


class LSTMLite(nn.Module):
    """1-layer LSTM, hidden=32, input feature dim=4 (§5.3)."""

    def __init__(self, input_dim: int = 4, hidden: int = 32) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        out, _ = self.lstm(x)
        logits = self.head(out[:, -1, :])  # (B, 1)
        return logits.squeeze(-1)


@dataclass
class PrefetchOrder:
    """DMA / staging request issued by PPM."""

    step: int
    predicted_phase: GenerationPhase
    token_ids: List[int]
    probability: float
    bytes_estimate: float = 0.0


@dataclass
class PPMState:
    features: Deque[np.ndarray] = field(default_factory=deque)
    staging: Set[int] = field(default_factory=set)
    last_order: Optional[PrefetchOrder] = None


class ProactivePrefetchManager:
    """Forecast phase transitions W steps ahead and pre-warm cold KV blocks.

    Prefetch candidate set (§5.3):
        F_t = top-K_{j ∉ HBM} score_{φ̂_{t+W}}(j, t+W)

    Prefetch only promotes to a staging buffer; PCRP owns live HBM eviction.
    False-alarm transitions release staging without modifying the resident set.
    """

    NEXT_PHASE = {
        GenerationPhase.CONTEXT_SCAN: GenerationPhase.REASONING,
        GenerationPhase.REASONING: GenerationPhase.SYNTHESIS,
        GenerationPhase.SYNTHESIS: GenerationPhase.SYNTHESIS,
    }

    def __init__(
        self,
        config: Optional[MemFlowConfig] = None,
        model: Optional[LSTMLite] = None,
        device: str = "cpu",
    ) -> None:
        self.cfg = config or MemFlowConfig()
        self.device = device
        self.model = model or LSTMLite(hidden=self.cfg.ppm_hidden)
        self.model.to(device)
        self.model.eval()
        self.state = PPMState(
            features=deque(maxlen=self.cfg.ppm_history),
        )
        self._trained = model is not None

    def reset(self) -> None:
        self.state = PPMState(features=deque(maxlen=self.cfg.ppm_history))

    def load_weights(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt)
        self.model.eval()
        self._trained = True

    def save_weights(self, path: str) -> None:
        torch.save(self.model.state_dict(), path)

    def push_features(self, f_t: np.ndarray) -> None:
        self.state.features.append(np.asarray(f_t, dtype=np.float32))

    @torch.no_grad()
    def transition_probability(self) -> float:
        """P(phase transition within next W steps)."""
        hist = list(self.state.features)
        if len(hist) < 2:
            return 0.0
        # Pad to W_h if needed
        wh = self.cfg.ppm_history
        if len(hist) < wh:
            pad = [hist[0]] * (wh - len(hist))
            hist = pad + hist
        else:
            hist = hist[-wh:]
        x = torch.from_numpy(np.stack(hist, axis=0)).unsqueeze(0).to(self.device)
        if self._trained:
            logit = self.model(x)
            return float(torch.sigmoid(logit).item())
        # Untrained heuristic fallback: high |ΔÊ| + CUSUM g
        f = hist[-1]
        # f = (Ê, ΔÊ, g, σ²)
        score = abs(float(f[1])) * 8.0 + float(f[2]) / max(self.cfg.aepd_kappa, 1e-3)
        return float(1.0 / (1.0 + np.exp(-score + 1.0)))

    def maybe_prefetch(
        self,
        step: int,
        current_phase: GenerationPhase,
        pcrp: PhaseConditionedRetentionPolicy,
        *,
        force: bool = False,
    ) -> Optional[PrefetchOrder]:
        """Issue prefetch if predicted transition probability exceeds threshold."""
        prob = self.transition_probability()
        if not force and prob < self.cfg.ppm_transition_threshold:
            # False-alarm / idle: clear staging
            if self.state.staging and prob < 0.25:
                self.state.staging.clear()
            return None

        next_phase = self.NEXT_PHASE[current_phase]
        if next_phase == current_phase:
            return None

        hbm = pcrp.hbm_set()
        cold = pcrp.cold_set()
        if not cold:
            return None

        # Project scores under next phase at t+W
        t_future = step + self.cfg.ppm_horizon
        scores = {
            j: pcrp.score(j, next_phase, t_future) for j in cold if j not in hbm
        }
        if not scores:
            return None

        k = self.cfg.ppm_prefetch_k
        ranked = sorted(scores, key=scores.get, reverse=True)[:k]

        # Bandwidth cap: B_pf ≤ 0.3 B_PCIe (token-unit proxy)
        b_tok = self.cfg.bytes_per_token_fp16
        max_bytes = self.cfg.ppm_pcie_cap_frac * self.cfg.pcie_peak_gbps * 1e9 / 8.0
        # Per-step budget roughly max_bytes / decode_hz; use token count proxy
        max_tokens = max(1, int(max_bytes / max(b_tok, 1.0) / 1000.0))
        ranked = ranked[: min(len(ranked), max_tokens, k)]

        self.state.staging = set(ranked)
        order = PrefetchOrder(
            step=step,
            predicted_phase=next_phase,
            token_ids=ranked,
            probability=prob,
            bytes_estimate=len(ranked) * b_tok,
        )
        self.state.last_order = order
        return order

    def commit_staging_to_hbm(
        self,
        pcrp: PhaseConditionedRetentionPolicy,
        step: int,
    ) -> List[int]:
        """Promote staged tokens into HBM when a real transition commits."""
        from memflow.config import QuantTier

        promoted: List[int] = []
        for tid in list(self.state.staging):
            meta = pcrp.tokens.get(tid)
            if meta is None:
                continue
            meta.tier = QuantTier.HBM_FP16
            meta.tier_enter_step = step
            promoted.append(tid)
        self.state.staging.clear()
        return promoted

    def release_staging(self) -> None:
        self.state.staging.clear()

    # ---- offline calibration (§5.3 / Appendix C) ----

    def fit(
        self,
        episodes: Sequence[Tuple[np.ndarray, np.ndarray]],
        *,
        epochs: int = 20,
        lr: float = 1e-3,
        batch_size: int = 32,
    ) -> Dict[str, float]:
        """Train LSTM-lite on calibration episodes.

        Each episode is (features[T, 4], labels[T]) where label[t]=1 if a
        phase transition occurs in (t, t+W].
        """
        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr)
        loss_fn = nn.BCEWithLogitsLoss()

        xs: List[torch.Tensor] = []
        ys: List[torch.Tensor] = []
        wh = self.cfg.ppm_history
        for feats, labels in episodes:
            T = feats.shape[0]
            for t in range(wh - 1, T):
                xs.append(torch.from_numpy(feats[t - wh + 1 : t + 1]))
                ys.append(torch.tensor(float(labels[t])))

        if not xs:
            self.model.eval()
            return {"loss": float("nan"), "n": 0}

        X = torch.stack(xs).to(self.device)
        Y = torch.stack(ys).to(self.device)
        n = X.shape[0]
        last_loss = 0.0
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad()
                logits = self.model(X[idx])
                loss = loss_fn(logits, Y[idx])
                loss.backward()
                opt.step()
                last_loss = float(loss.item())

        self.model.eval()
        self._trained = True
        return {"loss": last_loss, "n": float(n)}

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
