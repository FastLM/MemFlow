"""PPM transition predictors sharing one prefetch API.

Predictors estimate P(phase transition within next W steps) from
f_t = (Ê_t, ΔÊ_t, g_t, σ²_t) over a rolling window of length W_h.

Family:
  - LSTM-lite / GRU-lite: 1-layer recurrent, hidden 32 (default: LSTM)
  - MLP-W_h: two-layer MLP (width 64) over the flattened window
  - HMM: two-state Gaussian HMM on (Ê_t, g_t); forward-filtered leave prob
  - Threshold-CUSUM: fire when g_t > κ_pf (κ_pf = 0.6 κ), no learned weights
  - Fixed-W: prefetch as if a transition is exactly W steps after the last
    hard CUSUM fire (or after prefill for the first transition)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from enum import Enum
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from memflow.config import GenerationPhase, MemFlowConfig


class PredictorKind(str, Enum):
    LSTM_LITE = "lstm_lite"
    GRU_LITE = "gru_lite"
    MLP = "mlp"
    HMM = "hmm"
    THRESHOLD_CUSUM = "threshold_cusum"
    FIXED_W = "fixed_w"
    ORACLE = "oracle"


class TransitionPredictor(ABC):
    """Common interface for all PPM predictors."""

    trainable: bool = False

    def __init__(self, cfg: MemFlowConfig) -> None:
        self.cfg = cfg
        self._features: Deque[np.ndarray] = deque(maxlen=cfg.ppm_history)
        self._steps: Deque[int] = deque(maxlen=cfg.ppm_history)

    def reset(self) -> None:
        self._features.clear()
        self._steps.clear()

    def push(self, f_t: np.ndarray, step: int) -> None:
        self._features.append(np.asarray(f_t, dtype=np.float32))
        self._steps.append(int(step))

    def on_phase_fire(self, step: int, phase: GenerationPhase) -> None:
        """Notify of a hard AEPD boundary (used by Fixed-W)."""

    def on_prefill(self, prompt_len: int) -> None:
        """Mark prefill end as the origin for the first Fixed-W countdown."""

    @abstractmethod
    def probability(self) -> float:
        """P(transition in (t, t+W])."""

    def fit(
        self,
        episodes: Sequence[Tuple[np.ndarray, np.ndarray]],
        *,
        epochs: int = 20,
        lr: float = 1e-3,
        batch_size: int = 32,
    ) -> Dict[str, float]:
        return {"loss": float("nan"), "n": 0.0}

    def _padded_window(self) -> Optional[np.ndarray]:
        hist = list(self._features)
        if len(hist) < 2:
            return None
        wh = self.cfg.ppm_history
        if len(hist) < wh:
            hist = [hist[0]] * (wh - len(hist)) + hist
        else:
            hist = hist[-wh:]
        return np.stack(hist, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Neural predictors
# ---------------------------------------------------------------------------


class LSTMLite(nn.Module):
    """1-layer LSTM, hidden=32, input dim=4."""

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
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class GRULite(nn.Module):
    """1-layer GRU, hidden=32, input dim=4."""

    def __init__(self, input_dim: int = 4, hidden: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class MLPWindow(nn.Module):
    """Two-layer MLP (width 64) over flattened W_h × 4 features."""

    def __init__(self, window: int = 50, input_dim: int = 4, width: int = 64) -> None:
        super().__init__()
        in_dim = window * input_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) → flatten
        b = x.shape[0]
        return self.net(x.reshape(b, -1)).squeeze(-1)


class _TorchPredictor(TransitionPredictor):
    trainable = True

    def __init__(
        self,
        cfg: MemFlowConfig,
        model: nn.Module,
        device: str = "cpu",
    ) -> None:
        super().__init__(cfg)
        self.device = device
        self.model = model.to(device)
        self.model.eval()
        self._trained = False

    def probability(self) -> float:
        win = self._padded_window()
        if win is None:
            return 0.0
        x = torch.from_numpy(win).unsqueeze(0).to(self.device)
        if self._trained:
            with torch.no_grad():
                logit = self.model(x)
            return float(torch.sigmoid(logit).item())
        # Untrained fallback: |ΔÊ| + g / κ
        f = win[-1]
        score = abs(float(f[1])) * 8.0 + float(f[2]) / max(self.cfg.aepd_kappa, 1e-3)
        return float(1.0 / (1.0 + np.exp(-score + 1.0)))

    def fit(
        self,
        episodes: Sequence[Tuple[np.ndarray, np.ndarray]],
        *,
        epochs: int = 20,
        lr: float = 1e-3,
        batch_size: int = 32,
    ) -> Dict[str, float]:
        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr)
        wh = self.cfg.ppm_history
        xs: List[torch.Tensor] = []
        ys: List[torch.Tensor] = []
        for feats, labels in episodes:
            T = feats.shape[0]
            padded = np.concatenate([np.repeat(feats[:1], wh - 1, axis=0), feats]).astype(np.float32)
            for t in range(1, T):
                xs.append(torch.from_numpy(padded[t : t + wh]))
                ys.append(torch.tensor(float(labels[t])))
        if not xs:
            self.model.eval()
            return {"loss": float("nan"), "n": 0.0}
        X = torch.stack(xs).to(self.device)
        Y = torch.stack(ys).to(self.device)
        n = X.shape[0]
        pos = float(Y.sum().item())
        weight = min(10.0, max(1.0, (n - pos) / max(pos, 1.0)))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=self.device))
        last_loss = 0.0
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad()
                loss = loss_fn(self.model(X[idx]), Y[idx])
                loss.backward()
                opt.step()
                last_loss = float(loss.item())
        self.model.eval()
        self._trained = True
        return {"loss": last_loss, "n": float(n)}

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, state) -> None:
        self.model.load_state_dict(state)
        self.model.eval()
        self._trained = True


class LSTMLitePredictor(_TorchPredictor):
    def __init__(self, cfg: MemFlowConfig, device: str = "cpu") -> None:
        super().__init__(cfg, LSTMLite(hidden=cfg.ppm_hidden), device)


class GRULitePredictor(_TorchPredictor):
    def __init__(self, cfg: MemFlowConfig, device: str = "cpu") -> None:
        super().__init__(cfg, GRULite(hidden=cfg.ppm_hidden), device)


class MLPPredictor(_TorchPredictor):
    def __init__(self, cfg: MemFlowConfig, device: str = "cpu") -> None:
        model = MLPWindow(
            window=cfg.ppm_history,
            input_dim=4,
            width=cfg.ppm_mlp_width,
        )
        super().__init__(cfg, model, device)


# ---------------------------------------------------------------------------
# HMM: two-state Gaussian on (Ê_t, g_t)
# ---------------------------------------------------------------------------


class GaussianHMMPredictor(TransitionPredictor):
    """Two-state Gaussian HMM; P(leave current phase within W) via forward filter.

    States {stay, leave}. Observations o_t = (Ê_t, g_t). Fit with Baum–Welch
    on calibration episodes (no LLM weight updates).
    """

    trainable = True

    def __init__(self, cfg: MemFlowConfig) -> None:
        super().__init__(cfg)
        # Emission: N(μ, Σ) per state; 2-D obs
        self.pi = np.array([0.9, 0.1], dtype=np.float64)
        self.A = np.array([[0.95, 0.05], [0.20, 0.80]], dtype=np.float64)
        self.means = np.array([[0.70, 0.02], [0.40, 0.12]], dtype=np.float64)
        self.covs = np.array(
            [[[0.04, 0.0], [0.0, 0.01]], [[0.05, 0.0], [0.0, 0.02]]],
            dtype=np.float64,
        )
        self._trained = False

    def _obs(self, f: np.ndarray) -> np.ndarray:
        return np.array([float(f[0]), float(f[2])], dtype=np.float64)

    def _emit_log(self, o: np.ndarray) -> np.ndarray:
        out = np.zeros(2, dtype=np.float64)
        for s in range(2):
            diff = o - self.means[s]
            try:
                inv = np.linalg.inv(self.covs[s] + 1e-6 * np.eye(2))
                det = max(np.linalg.det(self.covs[s] + 1e-6 * np.eye(2)), 1e-12)
            except np.linalg.LinAlgError:
                inv = np.eye(2)
                det = 1.0
            out[s] = -0.5 * (diff @ inv @ diff + np.log(det) + 2 * np.log(2 * np.pi))
        return out

    def _forward(self, obs: np.ndarray) -> np.ndarray:
        """Return filtered P(state | o_1..o_t) for last step, shape (2,)."""
        T = obs.shape[0]
        alpha = np.zeros((T, 2), dtype=np.float64)
        log_e0 = self._emit_log(obs[0])
        alpha[0] = self.pi * np.exp(log_e0 - log_e0.max())
        alpha[0] /= max(alpha[0].sum(), 1e-12)
        for t in range(1, T):
            log_e = self._emit_log(obs[t])
            e = np.exp(log_e - log_e.max())
            alpha[t] = (alpha[t - 1] @ self.A) * e
            alpha[t] /= max(alpha[t].sum(), 1e-12)
        return alpha[-1]

    def probability(self) -> float:
        hist = list(self._features)
        if len(hist) < 2:
            return 0.0
        obs = np.stack([self._obs(f) for f in hist], axis=0)
        filt = self._forward(obs)
        # State 1 = "leave / transition-imminent"
        p_leave = float(filt[1])
        if self._trained:
            # Fitted labels already mean "transition within W".
            return float(np.clip(p_leave, 0.0, 1.0))
        # Approximate leave-within-W via geometric: 1 - (1 - A_{0→1})^W * P(stay)
        a01 = float(self.A[0, 1])
        p_within = 1.0 - ((1.0 - a01) ** self.cfg.ppm_horizon) * float(filt[0])
        return float(np.clip(max(p_leave, p_within), 0.0, 1.0))

    def fit(
        self,
        episodes: Sequence[Tuple[np.ndarray, np.ndarray]],
        *,
        epochs: int = 10,
        lr: float = 1e-3,
        batch_size: int = 32,
    ) -> Dict[str, float]:
        # Simplified Baum–Welch using labeled windows: label=1 → leave state
        stay_obs: List[np.ndarray] = []
        leave_obs: List[np.ndarray] = []
        for feats, labels in episodes:
            for t in range(feats.shape[0]):
                o = self._obs(feats[t])
                if labels[t] >= 0.5:
                    leave_obs.append(o)
                else:
                    stay_obs.append(o)
        if stay_obs:
            S = np.stack(stay_obs, axis=0)
            self.means[0] = S.mean(axis=0)
            self.covs[0] = np.cov(S.T) + 1e-4 * np.eye(2) if S.shape[0] > 1 else np.eye(2) * 0.05
        if leave_obs:
            L = np.stack(leave_obs, axis=0)
            self.means[1] = L.mean(axis=0)
            self.covs[1] = np.cov(L.T) + 1e-4 * np.eye(2) if L.shape[0] > 1 else np.eye(2) * 0.05
            # Transition rates from label frequency
            p_leave = len(leave_obs) / max(len(stay_obs) + len(leave_obs), 1)
            counts = np.ones((2, 2))
            for _, labels in episodes:
                y = (np.asarray(labels) >= 0.5).astype(int)
                np.add.at(counts, (y[:-1], y[1:]), 1)
            self.A = counts / counts.sum(axis=1, keepdims=True)
            self.pi = np.array([1.0 - p_leave, p_leave])
        self._trained = True
        n = float(len(stay_obs) + len(leave_obs))
        return {"loss": 0.0, "n": n}


# ---------------------------------------------------------------------------
# Rule-based predictors
# ---------------------------------------------------------------------------


class ThresholdCUSUMPredictor(TransitionPredictor):
    """Fire when g_t > κ_pf, κ_pf = 0.6 κ (earlier than AEPD hard boundary)."""

    trainable = False

    def probability(self) -> float:
        if not self._features:
            return 0.0
        g_t = float(self._features[-1][2])
        kappa_pf = self.cfg.ppm_kappa_pf_frac * self.cfg.aepd_kappa
        # Soft score around threshold for staging bandwidth control
        if g_t > kappa_pf:
            return 1.0
        return float(np.clip(g_t / max(kappa_pf, 1e-6), 0.0, 1.0))


class FixedWPredictor(TransitionPredictor):
    """Always treat a transition as exactly W steps after last hard CUSUM fire.

    For the first transition, countdown starts at prefill end.
    """

    trainable = False

    def __init__(self, cfg: MemFlowConfig) -> None:
        super().__init__(cfg)
        self._anchor_step: Optional[int] = None
        self._current_step: int = 0

    def reset(self) -> None:
        super().reset()
        self._anchor_step = None
        self._current_step = 0

    def on_prefill(self, prompt_len: int) -> None:
        self._anchor_step = int(prompt_len)

    def on_phase_fire(self, step: int, phase: GenerationPhase) -> None:
        self._anchor_step = int(step)

    def push(self, f_t: np.ndarray, step: int) -> None:
        super().push(f_t, step)
        self._current_step = int(step)
        if self._anchor_step is None:
            self._anchor_step = int(step)

    def probability(self) -> float:
        if self._anchor_step is None:
            return 0.0
        # Fire when we are within the W-step window approaching the deadline
        # deadline = anchor + W; probability high when t ∈ (deadline - W, deadline]
        # i.e. always prefetch for the next W steps after an anchor (paper Fixed-W)
        elapsed = self._current_step - self._anchor_step
        W = self.cfg.ppm_horizon
        if 0 <= elapsed < W:
            # Closer to deadline → higher probability
            return float(0.5 + 0.5 * (elapsed / max(W, 1)))
        if elapsed == W:
            return 1.0
        # Past deadline without a new fire: keep mild pressure then decay
        if W < elapsed <= 2 * W:
            return 0.75
        return 0.0


class OraclePredictor(TransitionPredictor):
    """Offline upper bound: knows the boundaries in ``cfg.oracle_boundaries``."""

    trainable = False

    def probability(self) -> float:
        if not self._steps:
            return 0.0
        t = self._steps[-1]
        W = self.cfg.ppm_horizon
        return 1.0 if any(t < b <= t + W for b in self.cfg.oracle_boundaries) else 0.0


def build_predictor(
    kind: PredictorKind | str,
    cfg: MemFlowConfig,
    device: str = "cpu",
) -> TransitionPredictor:
    kind = PredictorKind(kind)
    if kind == PredictorKind.LSTM_LITE:
        return LSTMLitePredictor(cfg, device=device)
    if kind == PredictorKind.GRU_LITE:
        return GRULitePredictor(cfg, device=device)
    if kind == PredictorKind.MLP:
        return MLPPredictor(cfg, device=device)
    if kind == PredictorKind.HMM:
        return GaussianHMMPredictor(cfg)
    if kind == PredictorKind.THRESHOLD_CUSUM:
        return ThresholdCUSUMPredictor(cfg)
    if kind == PredictorKind.FIXED_W:
        return FixedWPredictor(cfg)
    if kind == PredictorKind.ORACLE:
        return OraclePredictor(cfg)
    raise ValueError(f"unknown predictor: {kind}")
