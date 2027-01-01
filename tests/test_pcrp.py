"""Tests for Phase-Conditioned Retention Policy."""

import numpy as np

from memflow.config import GenerationPhase, MemFlowConfig, QuantTier
from memflow.retention import PhaseConditionedRetentionPolicy


def _setup(n: int = 200, m_max: int = 100) -> PhaseConditionedRetentionPolicy:
    cfg = MemFlowConfig(m_max_tokens=m_max)
    p = PhaseConditionedRetentionPolicy(cfg)
    p.register_tokens(list(range(n)), step=0)
    # Give early tokens high cumulative attention
    mass = np.zeros(n)
    mass[:50] = 1.0 / 50
    p.observe_attention(mass, step=10)
    return p


def test_phase_budgets():
    p = _setup(m_max=100)
    p.cfg.pcrp_adaptive_budget = False
    d1 = p.evict(GenerationPhase.CONTEXT_SCAN, step=20, seq_len=200)
    d2 = p.evict(GenerationPhase.REASONING, step=20, seq_len=200)
    d3 = p.evict(GenerationPhase.SYNTHESIS, step=20, seq_len=200)
    assert d1.budget == 100
    assert d2.budget == 55
    assert d3.budget == 25
    assert len(d1.kept_hbm) == 100
    assert len(d3.kept_hbm) == 25
    p.cfg.pcrp_adaptive_budget = True
    d2a = p.evict(GenerationPhase.REASONING, step=20, seq_len=200)
    assert d2a.budget >= 55


def test_sink_protection():
    # Phase III budget = 0.25 * M_max; need M_max >= 16 to keep 4 sinks.
    cfg = MemFlowConfig(m_max_tokens=16, sink_bonus=100.0, num_sink_tokens=4)
    p = PhaseConditionedRetentionPolicy(cfg)
    p.register_tokens(list(range(50)), step=0)
    # Only late tokens get attention
    mass = {i: 1.0 for i in range(40, 50)}
    p.observe_attention(mass, step=5)
    d = p.evict(GenerationPhase.SYNTHESIS, step=5, seq_len=50)
    for s in range(4):
        assert s in d.kept_hbm


def test_mu_phase_ordering():
    """Phase I weights history more; Phase III weights recency more."""
    cfg = MemFlowConfig()
    assert cfg.mu[GenerationPhase.CONTEXT_SCAN] > cfg.mu[GenerationPhase.REASONING]
    assert cfg.mu[GenerationPhase.REASONING] > cfg.mu[GenerationPhase.SYNTHESIS]


def test_aging_demotes_beyond_budget():
    p = _setup(n=100, m_max=20)
    d = p.evict(GenerationPhase.SYNTHESIS, step=30, seq_len=100)
    assert len(d.demoted) >= 1
    # Tokens beyond budget should not be HBM
    for tid, tier in d.demoted:
        assert tier != QuantTier.HBM_FP16 or tid in d.kept_hbm


def test_score_recency():
    cfg = MemFlowConfig(m_max_tokens=50, pcrp_adaptive_mu=False)
    p = PhaseConditionedRetentionPolicy(cfg)
    p.register_tokens([0, 1], step=0)
    p.tokens[0].attn_ema = 1.0
    p.tokens[0].last_hit = 0
    p.tokens[1].attn_ema = 0.0
    p.tokens[1].last_hit = 100
    scale = p.recency_mass_scale(100)
    # Recency is rescaled onto the history mass, so a raw O(1) bonus
    # cannot swamp an attention mass of order 1.
    assert 0.0 < scale < 1.0
    s_hist = p.score(0, GenerationPhase.CONTEXT_SCAN, step=100, recency_scale=scale)
    s_recent = p.score(1, GenerationPhase.SYNTHESIS, step=100, recency_scale=scale)
    stale = p.score(1, GenerationPhase.CONTEXT_SCAN, step=100, recency_scale=scale)
    assert s_hist > 0.0
    # Phase III weights the just-hit token; Phase I does not let that
    # recency beat a token that holds the history mass.
    assert s_recent > stale
    assert s_hist > p.score(1, GenerationPhase.CONTEXT_SCAN, step=100, recency_scale=scale)
