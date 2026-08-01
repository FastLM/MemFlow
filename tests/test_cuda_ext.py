"""Native extension tests — CPU C++ always; CUDA kernels when available."""

import numpy as np
import pytest
import torch

from memflow import cuda_ext
from memflow.phase import AttentionEntropyPhaseDetector


requires_ext = pytest.mark.skipif(
    not cuda_ext.extension_loaded(),
    reason="memflow._C not built (MEMFLOW_BUILD_CPU=1 or MEMFLOW_BUILD_CUDA=1)",
)
requires_cuda = pytest.mark.skipif(
    not cuda_ext.cuda_available(),
    reason="CUDA kernels / GPU not available",
)


@requires_ext
def test_entropy_matches_python_reference():
    rng = np.random.default_rng(0)
    L, H, S = 4, 8, 128
    logits = rng.standard_normal((L, H, S))
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    attn = e / e.sum(axis=-1, keepdims=True)
    step = 128
    ref = AttentionEntropyPhaseDetector.macro_entropy_from_attention(attn, step)
    got = cuda_ext.attention_entropy(
        torch.from_numpy(attn.astype(np.float32)), step
    )
    assert abs(got - ref) < 1e-3


@requires_ext
def test_aepd_controller_native():
    ctrl = cuda_ext.make_aepd_controller(kappa=0.08, delta0=0.01)
    assert ctrl is not None
    for t in range(2, 100):
        ctrl.update(0.85, t)
    for t in range(100, 160):
        ctrl.update(0.4, t)
    assert int(ctrl.transitions()) >= 1


@requires_ext
def test_block_manager_native():
    bm = cuda_ext.make_block_manager(
        block_size=16, num_gpu_blocks=64, m_max_tokens=64
    )
    ids = list(range(128))
    bm.allocate(ids)
    mass = torch.ones(128) / 128
    bm.observe_attention(mass, step=10)
    phase = cuda_ext._C.Phase.SYNTHESIS
    result = bm.evict(phase, 10, 128)
    assert result.budget == 16
    assert len(result.kept_hbm) == 16


@requires_cuda
def test_entropy_gpu():
    attn = torch.softmax(torch.randn(2, 4, 64, device="cuda"), dim=-1)
    e = cuda_ext.attention_entropy(attn, 64)
    assert 0.0 <= e <= 1.0


@requires_cuda
def test_entropy_from_logits():
    logits = torch.randn(2, 4, 64, device="cuda", dtype=torch.float32)
    e = cuda_ext.attention_entropy_from_logits(logits, step=64)
    assert 0.0 <= e <= 1.0


@requires_cuda
def test_quantize_roundtrip():
    k = torch.randn(8, 16, device="cuda")
    v = torch.randn(8, 16, device="cuda")
    qk, qv, sk, sv, bits = cuda_ext.quantize_kv(k, v, bits=8)
    assert bits == 8
    dk, dv = cuda_ext.dequantize_kv(qk, qv, sk, sv, bits=8)
    assert torch.mean((dk - k).abs()) < 0.05


@requires_cuda
def test_gather_rows():
    src = torch.arange(20, dtype=torch.float32, device="cuda").view(10, 2)
    idx = torch.tensor([0, 3, 7], dtype=torch.int32, device="cuda")
    out = cuda_ext.gather_kv_rows(src, idx)
    assert out.shape == (3, 2)
    assert torch.allclose(out, src[idx.long()])


@requires_ext
def test_cuda_memflow_step_cpu():
    step = cuda_ext.CudaMemFlowStep()
    attn = torch.softmax(torch.randn(2, 4, 32), dim=-1)
    e, fired, phase = step(attn, 32)
    assert 0 <= e <= 1
    assert phase in (1, 2, 3)
