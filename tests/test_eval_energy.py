"""Smoke tests for benchmarks, energy, and BW-Sweep."""

import json
from pathlib import Path

from memflow.eval.baselines import BaselineKind
from memflow.eval.metrics import rouge_l, token_f1
from memflow.eval.runner import BenchmarkRunner, save_results
from memflow.energy.accounting import account_request, from_preset
from memflow.energy.cluster import ClusterEnergySimulator
from memflow.profiling.bw_sweep import BWSweepConfig, run_bw_sweep
from memflow.profiling.roofline import gqa_traffic_ratio


def test_metrics():
    assert token_f1("the cat sat", "the cat sat") == 1.0
    assert rouge_l("a b c d", "a b c e") > 0.5


def test_synthetic_benchmarks(tmp_path: Path):
    runner = BenchmarkRunner(method=BaselineKind.MEMFLOW, gen_len=32, prompt_tokens=256)
    results = runner.evaluate_synthetic(seed=0)
    assert "longbench" in results and results["longbench"].n > 0
    assert results["ruler"].aggregate >= 0.0
    out = tmp_path / "bench.json"
    save_results(results, out)
    assert out.exists()
    json.loads(out.read_text())


def test_baselines_run():
    for kind in (BaselineKind.H2O, BaselineKind.STREAMING_LLM, BaselineKind.QUEST):
        runner = BenchmarkRunner(method=kind, gen_len=16, prompt_tokens=128)
        r = runner.evaluate_synthetic(seed=1)
        assert r["longbench"].n > 0


def test_energy_presets():
    m = from_preset("memflow")
    f = from_preset("full_kv")
    assert m.total_mj_per_tok < f.total_mj_per_tok
    assert m.usd_per_1m_tok < f.usd_per_1m_tok


def test_account_request():
    e = account_request(
        method="test",
        gen_tokens=128,
        gpu_energy_j=10.0,
        dram_bytes=1e8,
        pcie_bytes=5e7,
        nvme_bytes=2e7,
        gpu_seconds=0.3,
    )
    assert e.total_mj_per_tok > 0
    assert e.usd_per_1m_tok > 0


def test_cluster_compare():
    reports = ClusterEnergySimulator().compare_all()
    methods = {r.method for r in reports}
    assert "memflow" in methods and "no_ppm" in methods
    mem = next(r for r in reports if r.method == "memflow")
    nop = next(r for r in reports if r.method == "no_ppm")
    assert mem.energy.total_mj_per_tok < nop.energy.total_mj_per_tok


def test_roofline_rho():
    # LLaMA-3-8B: d=4096, g=4, B=8, S=32768 → ρ ≈ 16
    rho = gqa_traffic_ratio(32768, 8, hidden_size=4096, num_q_heads=32, num_kv_heads=8)
    assert 15.0 < rho < 17.0


def test_bw_sweep_cpu():
    cfg = BWSweepConfig(
        device="cpu",
        seq_lens=[256, 512],
        batches=[1],
        T_end=20,
        T_warm=2,
    )
    res = run_bw_sweep(cfg)
    assert len(res.points) == 2
    assert res.points[0].bytes_per_step > 0
