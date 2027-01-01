"""End-to-end controller / cache tests."""

from memflow.config import GenerationPhase, MemFlowConfig, QuantTier
from memflow.controller import MemFlowController
from memflow.tiers import bytes_per_token_kv


def test_bytes_per_token_llama3_8b():
    # LLaMA-3-8B: 32 layers, 8 KV heads, dim 128, bf16 → 2*32*8*128*2 = 131072
    b = bytes_per_token_kv(32, 8, 128, 2)
    assert b == 131072


def test_synthetic_episode_runs():
    cfg = MemFlowConfig(m_max_tokens=512)
    ctrl = MemFlowController(
        cfg, num_layers=4, num_kv_heads=4, head_dim=32
    )
    traces = ctrl.run_synthetic_episode(prompt_len=256, gen_len=200, seed=1)
    assert len(traces) == 200
    assert traces[-1].hbm_tokens <= traces[-1].budget
    assert traces[-1].budget <= cfg.m_max_tokens
    # Footprint keys present
    assert QuantTier.HBM_FP16.value in traces[-1].footprint


def test_phase_budget_contracts():
    cfg = MemFlowConfig(m_max_tokens=400)
    ctrl = MemFlowController(
        cfg, num_layers=2, num_kv_heads=2, head_dim=16
    )
    traces = ctrl.run_synthetic_episode(prompt_len=400, gen_len=500, seed=2)
    # Phase III may keep more than 25% of M_max when the current
    # attention support still needs those tokens.
    if traces[-1].phase == GenerationPhase.SYNTHESIS:
        assert 100 <= traces[-1].budget <= 400
        assert traces[-1].hbm_tokens <= traces[-1].budget


def test_retained_mask():
    cfg = MemFlowConfig(m_max_tokens=32)
    ctrl = MemFlowController(cfg, num_layers=2, num_kv_heads=2, head_dim=8)
    ctrl.run_synthetic_episode(64, 40, seed=0)
    mask = ctrl.attention_mask_over_prefix(64)
    assert mask[: cfg.num_sink_tokens].all()
    assert int(mask.sum()) >= cfg.num_sink_tokens
