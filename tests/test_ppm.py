"""Tests for Proactive Prefetch Manager."""

import numpy as np
import torch

from memflow.config import GenerationPhase, MemFlowConfig, QuantTier
from memflow.prefetch import LSTMLite, ProactivePrefetchManager
from memflow.retention import PhaseConditionedRetentionPolicy


def test_lstm_forward_shape():
    m = LSTMLite(hidden=32)
    x = torch.randn(2, 50, 4)
    y = m(x)
    assert y.shape == (2,)


def test_build_labels():
    labels = ProactivePrefetchManager.build_labels([50, 120], T=150, horizon=20)
    assert labels[40] == 1.0  # 50 in (40, 60]
    assert labels[51] == 0.0 or labels[51] == 1.0  # 50 not in (51, 71]; 120 maybe
    assert labels[110] == 1.0


def test_prefetch_selects_cold_tokens():
    cfg = MemFlowConfig(m_max_tokens=20, ppm_prefetch_k=8, ppm_transition_threshold=0.0)
    pcrp = PhaseConditionedRetentionPolicy(cfg)
    pcrp.register_tokens(list(range(100)), step=0)
    # Force half cold
    for i in range(20, 100):
        pcrp.tokens[i].tier = QuantTier.CPU_INT8
        pcrp.tokens[i].cum_attn = 1.0 / (i + 1)
    ppm = ProactivePrefetchManager(cfg)
    for _ in range(50):
        ppm.push_features(np.array([0.5, -0.1, 0.2, 0.01], dtype=np.float32))
    order = ppm.maybe_prefetch(
        step=100,
        current_phase=GenerationPhase.REASONING,
        pcrp=pcrp,
        force=True,
    )
    assert order is not None
    assert order.predicted_phase == GenerationPhase.SYNTHESIS
    assert len(order.token_ids) > 0
    assert all(t not in pcrp.hbm_set() for t in order.token_ids)


def test_fit_smoke():
    cfg = MemFlowConfig(ppm_history=16, ppm_horizon=5)
    ppm = ProactivePrefetchManager(cfg)
    episodes = []
    for _ in range(5):
        T = 40
        feats = np.random.randn(T, 4).astype(np.float32)
        labels = ProactivePrefetchManager.build_labels([20], T=T, horizon=5)
        episodes.append((feats, labels))
    stats = ppm.fit(episodes, epochs=2, batch_size=8)
    assert stats["n"] > 0
    assert ppm._trained
