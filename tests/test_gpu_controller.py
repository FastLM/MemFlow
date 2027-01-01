"""Tests for the tensorized controller (CPU always, CUDA when available)."""

import numpy as np
import pytest
import torch

from memflow import cuda_ext
from memflow.config import GenerationPhase, MemFlowConfig, PrefetchPredictor, QuantTier
from memflow.gpu import GpuMemFlowController, pack_kv, unpack_kv
from memflow.phase import AttentionEntropyPhaseDetector
from memflow.retention import PhaseConditionedRetentionPolicy
from memflow.tiers import TierStore

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _ctrl(device="cpu", **kw):
    cfg = MemFlowConfig(**{"m_max_tokens": 40, "ppm_horizon": 5, **kw})
    return GpuMemFlowController(cfg, num_layers=2, num_kv_heads=2, head_dim=8, device=device)


def _attn(t, g):
    return torch.softmax(torch.randn(2, 2, t, generator=g) * 2, -1)


def _entropy(i):
    return 0.9 if i < 30 else 0.6 if i < 70 else 0.3


@pytest.mark.parametrize("bits,tol", [(8, 0.02), (4, 0.3), (2, 1.2)])
def test_pack_roundtrip(bits, tol):
    x = torch.randn(10, 4, 7)
    q, s = pack_kv(x, bits)
    assert q.shape[1] == -(-28 * bits // 8)
    assert (unpack_kv(q, s, bits, 7).float() - x).abs().mean() < tol


def test_single_drop_fires_once():
    det = AttentionEntropyPhaseDetector()
    for t in range(300):
        det.update(0.9 if t < 100 else 0.5, t)
    assert det.state.transitions == 1


def test_aging_respects_lifetimes():
    cfg = MemFlowConfig(m_max_tokens=4, ppm_horizon=5)
    p = PhaseConditionedRetentionPolicy(cfg)
    p.register_tokens(range(10))
    # Ranking follows attention mass, so give the kept prefix the mass.
    for tid in range(4):
        p.tokens[tid].attn_ema = 1.0
    ph = GenerationPhase.REASONING
    p.evict(ph, 0)
    assert p.tokens[9].tier == QuantTier.CPU_INT8
    p.evict(ph, 4)
    assert p.tokens[9].tier == QuantTier.CPU_INT8
    p.evict(ph, 5)
    assert p.tokens[9].tier == QuantTier.NVME_INT4
    # Phase II keeps the Phase I NVMe window: 3 * W = 15 steps after entry.
    p.evict(ph, 20)
    assert p.tokens[9].tier == QuantTier.NVME_INT4
    assert 9 in p.evict(ph, 21).evicted


def test_tier_store_roundtrip():
    store, k = TierStore(), torch.randn(2, 2, 16)
    store.put_fp16(0, k, k)
    store.quantize_to(0, QuantTier.CPU_INT8)
    store.quantize_to(0, QuantTier.CPU_INT4)
    store.quantize_to(0, QuantTier.HBM_FP16)
    assert (store.dequantize(0)[0].float() - k).abs().mean() < 0.3


@pytest.mark.parametrize("device", DEVICES)
def test_budget_and_phases(device):
    g = torch.Generator().manual_seed(0)
    c = _ctrl(device, ppm_predictor=PrefetchPredictor.THRESHOLD_CUSUM)
    c.on_prefill(100)
    for i in range(100):
        tr = c.on_decode_step(101 + i, _attn(101 + i, g), entropy=_entropy(i))
        assert tr.hbm_tokens <= tr.budget
    assert c.phase == GenerationPhase.SYNTHESIS
    assert len(c.events) == 2 and c.events[1].step > 170
    assert tr.tier_counts["cpu_int8"] == 0 and tr.tier_counts["nvme_int4"] == 0
    assert tr.hbm_tokens <= tr.budget


def test_matches_reference_policy():
    g = torch.Generator().manual_seed(1)
    c = _ctrl(ppm_enabled=False)
    c.on_prefill(100)
    ref = PhaseConditionedRetentionPolicy(c.cfg)
    ref.clock_origin = 100
    for j in range(100):
        ref.register_tokens([j], step=j + 1)
    for i in range(60):
        t = 101 + i
        ph = GenerationPhase(1 + i // 20)
        a = _attn(t, g)
        c.on_decode_step(t, a, phase=ph)
        ref.register_tokens([t - 1], step=t, as_sink_prefix=False)
        ref.observe_attention(a.mean((0, 1)).numpy(), t)
        ref.evict(ph, t, seq_len=t)
        assert len(set(c.retained_positions()) ^ ref.hbm_set()) <= 2
    assert c.traces[-1].footprint == pytest.approx(ref.footprint_bytes(), rel=0.05)


@pytest.mark.parametrize("device", DEVICES)
def test_data_plane_bounded_and_correct(device):
    g = torch.Generator().manual_seed(2)
    K, V = torch.randn(180, 2, 2, 8, generator=g), torch.randn(180, 2, 2, 8, generator=g)
    c = _ctrl(device, ppm_predictor=PrefetchPredictor.ORACLE, oracle_boundaries=[140])
    c.on_prefill(100, keys=K[:100], values=V[:100])
    hits = 0
    for i in range(80):
        t = 101 + i
        ph = GenerationPhase.CONTEXT_SCAN if t < 140 else GenerationPhase.REASONING
        a = torch.zeros(t)
        a[4:8] = 0.02
        if t == 138:
            a[70:100] = 0.02  # demand for cold tokens inside the prefetch window
        a[0] = 1 - a.sum()
        tr = c.on_decode_step(t, a, new_key=K[t - 1], new_value=V[t - 1], phase=ph)
        hits += tr.prefetch_hits
        assert sorted(c._slot) == c.retained_positions()
    pos, k, v = c.materialize_hbm()
    pos = pos.cpu()
    assert (k.float().cpu() - K[pos]).abs().mean() < 0.2
    assert (v.float().cpu() - V[pos]).abs().mean() < 0.2
    assert hits > 0


def test_auto_budget_and_ablations():
    cfg = MemFlowConfig()
    assert cfg.resolve_m_max(1000) == 450
    assert cfg.resolve_m_max(1000, 10.0, free_hbm_bytes=1000.0) == 90
    assert MemFlowConfig(iso_peak_bytes=500).resolve_m_max(1000, 10.0) == 50
    assert cfg.ablation("no_aepd").aepd_max_transitions == 0
    assert cfg.mu[GenerationPhase.CONTEXT_SCAN] == 0.85
    c = _ctrl()
    c = GpuMemFlowController(c.cfg.ablation("no_aging"), num_layers=1, num_kv_heads=1, head_dim=8, device="cpu")
    c.on_prefill(100)
    tr = c.on_decode_step(100, np.full(100, 0.01))
    assert tr.tier_counts["evicted"] == 60


@pytest.mark.skipif(not cuda_ext.has_gpu_control_plane(), reason="CUDA kernels unavailable")
def test_kernels_match_torch_path():
    runs = []
    for use in (True, False):
        g = torch.Generator().manual_seed(3)
        c = GpuMemFlowController(MemFlowConfig(m_max_tokens=40, ppm_horizon=5), device="cuda", use_kernels=use)
        c.on_prefill(100)
        for i in range(100):
            c.on_decode_step(101 + i, _attn(101 + i, g), entropy=_entropy(i))
        runs.append(c)
    assert [e.step for e in runs[0].events] == [e.step for e in runs[1].events]
    assert len(set(runs[0].retained_positions()) ^ set(runs[1].retained_positions())) <= 2
