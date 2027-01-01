"""Tests for Attention Entropy Phase Detector."""

import numpy as np

from memflow.config import GenerationPhase, MemFlowConfig
from memflow.phase import AttentionEntropyPhaseDetector


def test_macro_entropy_uniform():
    t = 100
    attn = np.ones(t) / t
    e = AttentionEntropyPhaseDetector.macro_entropy_from_attention(attn, step=t)
    assert 0.95 <= e <= 1.0


def test_macro_entropy_spike():
    t = 100
    attn = np.zeros(t)
    attn[0] = 1.0
    e = AttentionEntropyPhaseDetector.macro_entropy_from_attention(attn, step=t)
    assert e < 0.05


def test_cusum_detects_transitions():
    cfg = MemFlowConfig(aepd_kappa=0.08, aepd_delta0=0.01)
    det = AttentionEntropyPhaseDetector(cfg)
    # Phase I: high entropy
    for t in range(2, 80):
        det.update(0.85 + 0.01 * np.sin(t / 5), step=t)
    assert det.phase == GenerationPhase.CONTEXT_SCAN
    # Abrupt drop → Phase II
    for t in range(80, 120):
        det.update(0.50, step=t)
    assert det.state.transitions >= 1
    # Further drop → Phase III
    for t in range(120, 200):
        det.update(0.25 - 0.001 * (t - 120), step=t)
    assert det.phase == GenerationPhase.SYNTHESIS
    assert det.state.transitions == 2


def test_max_two_transitions():
    cfg = MemFlowConfig(aepd_kappa=0.05, aepd_delta0=0.005)
    det = AttentionEntropyPhaseDetector(cfg)
    for t in range(2, 500):
        # Oscillate hard to try to over-fire
        det.update(0.9 if (t // 30) % 2 == 0 else 0.2, step=t)
    assert det.state.transitions <= 2


def test_adaptive_thresholds_follow_warmup_jitter():
    cfg = MemFlowConfig(aepd_adaptive=True, aepd_warmup=16)
    quiet = AttentionEntropyPhaseDetector(cfg)
    for t in range(2, 40):
        quiet.update(0.42 + 0.002 * np.sin(t), step=t)
    noisy = AttentionEntropyPhaseDetector(cfg)
    for t in range(2, 40):
        noisy.update(0.42 + 0.04 * np.sin(t), step=t)
    assert quiet.state.thresholds_ready and noisy.state.thresholds_ready
    assert quiet.kappa < noisy.kappa
    assert cfg.aepd_kappa_floor <= quiet.kappa <= cfg.aepd_kappa


def test_feature_vector_shape():
    det = AttentionEntropyPhaseDetector()
    det.update(0.8, step=2)
    det.update(0.7, step=3)
    f = det.feature_vector()
    assert f.shape == (4,)
    assert f.dtype == np.float32
