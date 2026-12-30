"""DuoAttention composition and beam shared-phase tests."""

import numpy as np
import torch

from memflow.config import GenerationPhase, MemFlowConfig
from memflow.controller import MemFlowController
from memflow.retention import PhaseConditionedRetentionPolicy
from memflow.serving.beam import BeamMemFlowController
from memflow.serving.duo_attention import (
    DuoAttentionConfig,
    DuoHeadClassifier,
    compose_duo_scores,
    duo_budgets,
    select_duo_resident,
)


def test_duo_classifier_split():
    clf = DuoHeadClassifier(num_kv_heads=8, retrieval_frac=0.25)
    assert len(clf.retrieval) == 2
    assert len(clf.streaming) == 6


def test_duo_budgets_and_select():
    cfg = MemFlowConfig(m_max_tokens=200)
    duo = DuoAttentionConfig()
    budgets = duo_budgets(cfg, duo, GenerationPhase.SYNTHESIS, seq_len=1000)
    assert budgets.retrieval_k >= budgets.streaming_k or budgets.retrieval_k > 0

    pcrp = PhaseConditionedRetentionPolicy(cfg)
    pcrp.register_tokens(list(range(200)), step=0)
    for i in range(200):
        pcrp.tokens[i].cum_attn = 1.0 / (i + 1)
    scores = compose_duo_scores(pcrp, GenerationPhase.SYNTHESIS, step=50)
    keep = select_duo_resident(scores, budgets, seq_len=200, duo_cfg=duo)
    assert len(keep) > 0
    assert set(range(duo.num_sinks)).issubset(keep)


def test_duo_head_attn_blend():
    cfg = MemFlowConfig(m_max_tokens=64)
    pcrp = PhaseConditionedRetentionPolicy(cfg)
    pcrp.register_tokens(list(range(64)), step=0)
    clf = DuoHeadClassifier(8, retrieval_frac=0.25)
    head_attn = np.random.default_rng(0).random((8, 64)).astype(np.float64)
    head_attn /= head_attn.sum(axis=1, keepdims=True)
    scores = compose_duo_scores(
        pcrp,
        GenerationPhase.REASONING,
        32,
        head_attn=head_attn,
        classifier=clf,
    )
    assert "retrieval" in scores and "streaming" in scores


def test_beam_shared_phase():
    cfg = MemFlowConfig(m_max_tokens=128)
    beam = BeamMemFlowController(
        cfg, beam_width=4, num_layers=2, num_kv_heads=4, head_dim=16
    )
    beam.prefill(list(range(64)))
    attns = [torch.softmax(torch.randn(2, 4, 64), dim=-1) for _ in range(4)]
    logits = torch.randn(4, 100)
    res = beam.step_with_attentions(attns, logits, step=65)
    assert res.phase in GenerationPhase
    assert len(res.beams) == 4
    assert res.hbm_tokens_total > 0
    # All beams forced to shared phase
    for ctrl in beam.beams:
        assert ctrl.cache.phase == beam.phase


def test_beam_footprint_ratio():
    cfg = MemFlowConfig(m_max_tokens=100)
    greedy = MemFlowController(cfg, num_layers=2, num_kv_heads=2, head_dim=8)
    # Flat schedule keeps greedy in the same phase as the beams.
    greedy.run_synthetic_episode(64, 40, seed=0, entropy_schedule=[0.8] * 40)
    greedy_hbm = len(greedy.cache.pcrp.hbm_set())

    beam = BeamMemFlowController(
        cfg, beam_width=4, num_layers=2, num_kv_heads=2, head_dim=8
    )
    beam.prefill(list(range(64)))
    for t in range(10):
        attns = [
            torch.softmax(torch.randn(2, 2, 64 + t), dim=-1) for _ in range(4)
        ]
        logits = torch.randn(4, 50)
        beam.step_with_attentions(attns, logits, step=65 + t)
    # Shared-prefix accounting: effective ≪ naïve 4× sum
    naive = sum(len(b.cache.pcrp.hbm_set()) for b in beam.beams)
    effective = beam.effective_hbm_tokens()
    assert effective <= naive
    assert effective < 4 * max(greedy_hbm, 1)
    ratio = beam.footprint_ratio_vs_greedy(max(greedy_hbm, 1))
    assert ratio < 4.0
