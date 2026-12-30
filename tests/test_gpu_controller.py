"""GPU control-plane tests — device AEPD / PCRP kernels + GpuMemFlowController.

All GPU tests skip unless the CUDA extension is built and a device is
present; the CPU-only tests validate the fallback behavior.
"""

import numpy as np
import pytest
import torch

import memflow
from memflow import cuda_ext
from memflow.config import GenerationPhase, MemFlowConfig, QuantTier
from memflow.phase import AttentionEntropyPhaseDetector
from memflow.retention import PhaseConditionedRetentionPolicy

requires_gpu_cp = pytest.mark.skipif(
    not cuda_ext.has_gpu_control_plane(),
    reason="GPU control plane not available (MEMFLOW_BUILD_CUDA=1 + CUDA device)",
)


def test_gpu_controller_importable():
    assert hasattr(memflow, "GpuMemFlowController")


def test_gpu_controller_requires_cuda():
    if cuda_ext.has_gpu_control_plane():
        pytest.skip("GPU present; constructor should succeed")
    with pytest.raises(RuntimeError, match="GPU control plane unavailable"):
        memflow.GpuMemFlowController(num_layers=2, num_kv_heads=2, head_dim=8)


@requires_gpu_cp
def test_device_cusum_matches_python_aepd():
    """Device CUSUM phase sequence == Python AEPD on the same entropy stream."""
    rng = np.random.default_rng(0)
    cfg = MemFlowConfig()
    py_aepd = AttentionEntropyPhaseDetector(cfg)
    state = cuda_ext.aepd_state_new(cfg.aepd_trailing_mean_window)

    # Three-regime entropy trajectory: high → plateau → decay.
    e_stream = (
        [0.85] * 60
        + [0.55 + 0.05 * np.sin(i / 3.0) for i in range(60)]
        + list(np.linspace(0.5, 0.25, 60))
    )
    py_phases, dev_phases = [], []
    for i, e in enumerate(e_stream):
        step = 100 + i
        py_phase, _ = py_aepd.update(float(e), step)
        e_t = torch.tensor([float(e)], dtype=torch.float32, device="cuda")
        cuda_ext.aepd_update_device(
            e_t, state, step,
            kappa=cfg.aepd_kappa, delta0=cfg.aepd_delta0, beta=cfg.aepd_beta,
            max_transitions=cfg.aepd_max_transitions,
            sigma2_var_window=cfg.ppm_var_window,
        )
        py_phases.append(int(py_phase))
        dev_phases.append(int(state[8].item()))
    assert dev_phases == py_phases
    assert int(state[9].item()) == py_aepd.state.transitions


@requires_gpu_cp
def test_device_score_matches_python_pcrp():
    """GPU score_φ == Python PCRP score for the same token state."""
    cfg = MemFlowConfig()
    pcrp = PhaseConditionedRetentionPolicy(cfg)
    n, step = 64, 40
    pcrp.register_tokens(list(range(n)), step=0, as_sink_prefix=True)
    rng = np.random.default_rng(1)
    for t in range(1, step + 1):
        mass = rng.random(n)
        mass /= mass.sum()
        pcrp.observe_attention(mass.astype(np.float64), t)

    cum = torch.tensor(
        [pcrp.tokens[j].cum_attn for j in range(n)],
        dtype=torch.float32, device="cuda")
    last = torch.tensor(
        [pcrp.tokens[j].last_hit for j in range(n)],
        dtype=torch.int32, device="cuda")
    tier = torch.zeros(n, dtype=torch.int32, device="cuda")
    sink = torch.tensor(
        [1 if pcrp.tokens[j].is_sink else 0 for j in range(n)],
        dtype=torch.uint8, device="cuda")
    mu_tab = torch.tensor([0.85, 0.50, 0.15], dtype=torch.float32, device="cuda")

    for phase_id, phase in ((1, GenerationPhase.CONTEXT_SCAN),
                            (2, GenerationPhase.REASONING),
                            (3, GenerationPhase.SYNTHESIS)):
        phase_dev = torch.tensor([float(phase_id)], device="cuda")
        got = cuda_ext.pcrp_score(
            cum, last, tier, sink, phase_dev, mu_tab,
            cfg.recency_gamma, cfg.sink_bonus, step).cpu().numpy()
        want = np.array([pcrp.score(j, phase, step) for j in range(n)])
        assert np.allclose(got, want, atol=1e-5), phase


@requires_gpu_cp
def test_device_aging_budget_contracts():
    """After aging, HBM-resident count == phase budget (device k_max)."""
    from memflow.gpu import _TIER_ID

    n = 128
    cum = torch.rand(n, device="cuda") * 0.01
    last = torch.zeros(n, dtype=torch.int32, device="cuda")
    tier = torch.zeros(n, dtype=torch.int32, device="cuda")  # all HBM
    enter = torch.zeros(n, dtype=torch.int32, device="cuda")
    sink = torch.zeros(n, dtype=torch.uint8, device="cuda")
    mu_tab = torch.tensor([0.85, 0.50, 0.15], dtype=torch.float32, device="cuda")
    phase_dev = torch.tensor([3.0], device="cuda")  # Phase III: 0.25 × M_max
    m_max = 64

    scores = cuda_ext.pcrp_score(cum, last, tier, sink, phase_dev, mu_tab,
                                 0.0305, 5.0, 10)
    order = torch.argsort(scores, descending=True)
    k_max = torch.tensor([int(0.25 * m_max)], dtype=torch.int32, device="cuda")
    h2c = torch.tensor([1, 1, 2], dtype=torch.int32, device="cuda")
    c2n = torch.tensor([2, 2, 3], dtype=torch.int32, device="cuda")
    alim = torch.tensor([60, 40, 20], dtype=torch.int32, device="cuda")
    cuda_ext.pcrp_age(order, k_max, tier, enter, phase_dev, 10, h2c, c2n, alim)
    hbm = int((tier == _TIER_ID[QuantTier.HBM_FP16]).sum())
    assert hbm == 16  # 0.25 × 64


@requires_gpu_cp
def test_gpu_controller_synthetic_episode():
    ctrl = memflow.GpuMemFlowController(
        MemFlowConfig(m_max_tokens=256),
        num_layers=2, num_kv_heads=2, head_dim=16,
    )
    traces = ctrl.run_synthetic_episode(prompt_len=256, gen_len=300, seed=0)
    assert len(traces) == 300
    summary = ctrl.summary()
    assert summary["hbm_tokens"] <= 256
    # Tier census accounts every alive token.
    total_tokens = sum(
        summary[t.value] / (ctrl.cfg.bytes_per_token_fp16 * scale)
        for t, scale in (
            (QuantTier.HBM_FP16, 1.0),
            (QuantTier.CPU_INT8, 0.5),
            (QuantTier.NVME_INT4, 0.25),
            (QuantTier.NVME_INT2, 0.125),
        )
        if summary.get(t.value, 0.0) > 0
    )
    assert total_tokens <= 256 + 300
    keep = ctrl.retained_positions()
    assert len(keep) == int(summary["hbm_tokens"])
    mask = ctrl.attention_mask_over_prefix(256)
    assert mask[: ctrl.cfg.num_sink_tokens].all()


@requires_gpu_cp
def test_entropy_device_scalar_no_sync():
    attn = torch.softmax(torch.randn(2, 4, 128, device="cuda"), dim=-1)
    e_t = cuda_ext.attention_entropy_device(attn, 128)
    assert e_t.is_cuda and e_t.numel() == 1
    ref = cuda_ext.attention_entropy(attn, 128)
    assert abs(float(e_t.item()) - ref) < 1e-4
