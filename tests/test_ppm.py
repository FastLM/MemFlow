"""Tests for Proactive Prefetch Manager and predictor family."""

import numpy as np
import pytest
import torch

from memflow.config import GenerationPhase, MemFlowConfig, PrefetchPredictor, QuantTier
from memflow.predictors import (
    GRULite,
    LSTMLite,
    MLPWindow,
    build_predictor,
)
from memflow.prefetch import ProactivePrefetchManager
from memflow.retention import PhaseConditionedRetentionPolicy


def _cold_pcrp(m_max: int = 20) -> PhaseConditionedRetentionPolicy:
    cfg = MemFlowConfig(m_max_tokens=m_max, ppm_prefetch_k=8, ppm_transition_threshold=0.0)
    pcrp = PhaseConditionedRetentionPolicy(cfg)
    pcrp.register_tokens(list(range(100)), step=0)
    for i in range(20, 100):
        pcrp.tokens[i].tier = QuantTier.CPU_INT8
        pcrp.tokens[i].cum_attn = 1.0 / (i + 1)
    return pcrp


def test_lstm_forward_shape():
    m = LSTMLite(hidden=32)
    y = m(torch.randn(2, 50, 4))
    assert y.shape == (2,)


def test_gru_forward_shape():
    m = GRULite(hidden=32)
    y = m(torch.randn(2, 50, 4))
    assert y.shape == (2,)


def test_mlp_forward_shape():
    m = MLPWindow(window=16, width=64)
    y = m(torch.randn(2, 16, 4))
    assert y.shape == (2,)


def test_build_labels():
    labels = ProactivePrefetchManager.build_labels([50, 120], T=150, horizon=20)
    assert labels[40] == 1.0
    assert labels[110] == 1.0


@pytest.mark.parametrize(
    "kind",
    [
        PrefetchPredictor.LSTM_LITE,
        PrefetchPredictor.GRU_LITE,
        PrefetchPredictor.MLP,
        PrefetchPredictor.HMM,
        PrefetchPredictor.THRESHOLD_CUSUM,
        PrefetchPredictor.FIXED_W,
    ],
)
def test_all_predictors_prefetch_api(kind):
    cfg = MemFlowConfig(
        m_max_tokens=20,
        ppm_prefetch_k=8,
        ppm_transition_threshold=0.0,
        ppm_predictor=kind,
        ppm_history=16,
    )
    pcrp = _cold_pcrp()
    ppm = ProactivePrefetchManager(cfg)
    ppm.on_prefill(64)
    for t in range(50):
        f = np.array([0.5, -0.1, 0.2, 0.01], dtype=np.float32)
        if kind == PrefetchPredictor.THRESHOLD_CUSUM:
            f[2] = 0.2  # > κ_pf = 0.6 * 0.15 = 0.09
        ppm.push_features(f, step=64 + t)
    order = ppm.maybe_prefetch(
        step=120,
        current_phase=GenerationPhase.REASONING,
        pcrp=pcrp,
        force=True,
    )
    assert order is not None
    assert order.predicted_phase == GenerationPhase.SYNTHESIS
    assert len(order.token_ids) > 0
    assert all(t not in pcrp.hbm_set() for t in order.token_ids)


def test_threshold_cusum_fires_early():
    cfg = MemFlowConfig(
        ppm_predictor=PrefetchPredictor.THRESHOLD_CUSUM,
        aepd_kappa=0.15,
        ppm_kappa_pf_frac=0.6,
    )
    pred = build_predictor(PrefetchPredictor.THRESHOLD_CUSUM, cfg)
    # Below κ_pf
    pred.push(np.array([0.5, 0.0, 0.05, 0.0], dtype=np.float32), 10)
    assert pred.probability() < 1.0
    # Above κ_pf = 0.09
    pred.push(np.array([0.5, 0.0, 0.12, 0.0], dtype=np.float32), 11)
    assert pred.probability() == 1.0


def test_fixed_w_countdown():
    cfg = MemFlowConfig(ppm_predictor=PrefetchPredictor.FIXED_W, ppm_horizon=20)
    pred = build_predictor(PrefetchPredictor.FIXED_W, cfg)
    pred.on_prefill(100)
    pred.push(np.zeros(4, dtype=np.float32), 105)
    p_mid = pred.probability()
    pred.push(np.zeros(4, dtype=np.float32), 120)
    p_end = pred.probability()
    assert p_end >= p_mid > 0.0


def test_fit_lstm_and_gru():
    for kind in (PrefetchPredictor.LSTM_LITE, PrefetchPredictor.GRU_LITE, PrefetchPredictor.MLP):
        cfg = MemFlowConfig(ppm_history=16, ppm_horizon=5, ppm_predictor=kind)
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


def test_fit_hmm():
    cfg = MemFlowConfig(ppm_predictor=PrefetchPredictor.HMM, ppm_horizon=5)
    ppm = ProactivePrefetchManager(cfg)
    episodes = []
    for _ in range(5):
        T = 40
        feats = np.random.randn(T, 4).astype(np.float32)
        labels = ProactivePrefetchManager.build_labels([20], T=T, horizon=5)
        episodes.append((feats, labels))
    stats = ppm.fit(episodes)
    assert stats["n"] > 0
