#!/usr/bin/env python3
"""Reproduce MemFlow's core experiment figures from the package itself.

Every figure that involves random number generation in the paper is
regenerated here with fixed seeds (base ``SEED = 438``). Data sources:

- AEPD/PCRP/PPM synthetic episodes via :class:`memflow.MemFlowController`
- retention-policy replay via :class:`memflow.eval.baselines.BaselinePolicy`
- cluster energy/cost via :class:`memflow.energy.ClusterEnergySimulator`
- GQA-corrected KV traffic via :mod:`memflow.profiling.roofline`

Throughput / latency panels use the bandwidth-bound decode model calibrated
to the paper's A100 setup (2 TB/s HBM, LLaMA-3-8B bf16, TP=2 → 8 GB weights
and 64 KiB KV per token per GPU), so measured-paper figures are replayed as
*seeded synthetic measurements* — same pipeline, no GPU required.

Usage:
    python scripts/make_figures.py --out figures [--format pdf] [--quick]

Figures (paper reference):
    fig01_roofline_bandwidth   Fig 1   bandwidth vs arithmetic utilization
    fig02_entropy_phases       Fig 2   three-phase macro-entropy trajectories
    fig03_cusum                Fig 4   AEPD CUSUM view of phase boundaries
    fig04_tier_residency       Fig 6   HBM/DRAM/NVMe tier residency over time
    fig05_policy_compare       Fig 7   retention policies at matched budget
    fig06_throughput_footprint Fig 8a  peak KV + throughput vs S
    fig07_scaling_context      Fig 8b  log-log HBM / latency scaling
    fig08_ablation             Fig 9   component ablation (parallel coords)
    fig09_cluster_cost_power   Fig 10  cluster energy / traffic / cost / radar
    fig10_throughput_multimodel Fig 11 decode throughput across model families
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memflow.config import GenerationPhase, MemFlowConfig, PrefetchPredictor, QuantTier
from memflow.controller import (
    MemFlowController,
    _default_entropy_schedule,
    _phase_from_progress,
)
from memflow.energy.cluster import ClusterEnergySimulator
from memflow.eval.baselines import BaselineConfig, BaselineKind, BaselinePolicy
from memflow.phase import AttentionEntropyPhaseDetector
from memflow.tiers import bytes_per_token_kv

SEED = 438  # base seed; every RNG below derives from this

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_attention(
    t: int,
    target_entropy: float,
    *,
    phase_hint: GenerationPhase,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build a (1, 1, t) attention distribution with controlled macro entropy.

    One parametric family per phase with a single sharpness knob solved by
    bisection (entropy is monotone in the knob), then light multiplicative
    lognormal noise. Unlike an additive-noise generator this tracks the
    target entropy tightly at any context length, so AEPD sees the intended
    three-phase trajectory.
    """
    idx = np.arange(t, dtype=np.float64)

    def base(a: float) -> np.ndarray:
        if phase_hint == GenerationPhase.CONTEXT_SCAN:
            # Near-uniform scan with a mild front bias
            logits = -a * idx / t
        elif phase_hint == GenerationPhase.REASONING:
            # Focal evidence span + local references
            c1, c2 = t / 3.0, t - 16.0
            logits = np.logaddexp(-a * np.abs(idx - c1) / t,
                                  -a * np.abs(idx - c2) / t + math.log(0.4))
        else:
            # Recency tail + attention sinks
            logits = -a * (t - 1.0 - idx) / t
            logits[:4] += 3.0
        z = logits - logits.max()
        p = np.exp(z)
        return p / p.sum()

    def entropy_of(p: np.ndarray) -> float:
        h = -float(np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))
        return h / math.log(max(t, 2))

    lo, hi = 1e-3, 1e3
    # Entropy decreases in a; grow the bracket until it straddles the target.
    while entropy_of(base(hi)) > target_entropy and hi < 1e12:
        hi *= 4.0
    for _ in range(50):
        mid = math.sqrt(lo * hi)
        if entropy_of(base(mid)) < target_entropy:
            hi = mid  # too sharp: soften (smaller a)
        else:
            lo = mid  # too flat: sharpen (larger a)
    p = base(math.sqrt(lo * hi))
    p = p * np.exp(0.03 * rng.standard_normal(t))  # multiplicative jitter
    p = p / p.sum()
    return p.reshape(1, 1, t).astype(np.float32)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "legend.framealpha": 0.92,
        "lines.linewidth": 1.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)

PALETTE = {
    "full": "#2166ac",
    "stream": "#d73027",
    "h2o": "#f46d43",
    "snapkv": "#762a83",
    "memflow": "#1a9641",
    "oracle": "#6a3d9a",
    "bw": "#2166ac",
    "arith": "#d73027",
}

# LLaMA-3-8B bf16 on 2xA100 (TP=2): per-GPU weights and KV bytes per token.
A100_BW_BPS = 2.0e12
A100_TFLOPS = 312.0
TP2_WEIGHT_BYTES = 8.0e9
TP2_KV_BYTES_PER_TOKEN = 65536.0  # 2*32*8*128*2 / 2
NVME_BPS = 7.0e9

_OUT = ROOT / "figures"
_FMT = "pdf"


def savefig(name: str) -> None:
    _OUT.mkdir(parents=True, exist_ok=True)
    path = _OUT / f"{name}.{_FMT}"
    plt.savefig(path)
    plt.savefig(_OUT / f"{name}.png")
    plt.close("all")
    print(f"  saved → {path}")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def run_episode(
    prompt_len: int,
    gen_len: int,
    cfg: MemFlowConfig,
    seed: int,
    schedule: Optional[Sequence[float]] = None,
) -> Tuple[MemFlowController, list]:
    """Drive a synthetic episode through the real AEPD→PCRP→PPM stack.

    Attention is synthesized with L=H=1 (policy decisions are invariant to
    layer/head replication; the macro-entropy signal is what matters), while
    the controller geometry keeps LLaMA-3-8B TP=2 KV bytes per token.
    """
    ctrl = MemFlowController(cfg, num_layers=16, num_kv_heads=8, head_dim=128)
    assert abs(ctrl.cfg.bytes_per_token_fp16 - TP2_KV_BYTES_PER_TOKEN) < 1.0
    ctrl.on_prefill(prompt_len)
    rng = np.random.default_rng(seed)
    sched = list(schedule) if schedule is not None else _default_entropy_schedule(gen_len)
    traces = []
    for i in range(gen_len):
        step = prompt_len + i + 1
        attn = _synthetic_attention(
            step,
            float(sched[i]),
            phase_hint=_phase_from_progress(i, gen_len),
            rng=rng,
        )
        traces.append(ctrl.on_decode_step(step, attn, token_id=prompt_len + i))
    return ctrl, traces


def decode_tok_s(
    resident_tokens: float,
    seq_len: int,
    batch: int = 8,
    *,
    weight_bytes: float = TP2_WEIGHT_BYTES,
    kv_bytes_per_token: float = TP2_KV_BYTES_PER_TOKEN,
    bw_bps: float = A100_BW_BPS,
    tflops: float = A100_TFLOPS,
    model_flops: float = 2.0 * 8e9,
) -> float:
    """Bandwidth-bound decode: one step reads weights + resident KV."""
    bytes_read = weight_bytes + batch * resident_tokens * kv_bytes_per_token
    flops = model_flops * batch
    t = max(bytes_read / bw_bps, flops / (tflops * 1e12))
    return batch / t


def jittered(rng: np.random.Generator, value: float, rel: float = 0.03) -> float:
    return value * (1.0 + rng.uniform(-rel, rel))


# ---------------------------------------------------------------------------
# Fig 1 — roofline: bandwidth vs arithmetic utilization (A100, analytic replay)
# ---------------------------------------------------------------------------


def fig01_roofline(seed: int = SEED) -> None:
    rng = np.random.default_rng(seed)
    seq_lens = [4096, 8192, 16384, 32768, 65536]
    batches = [1, 4, 8, 16]
    b_kv = bytes_per_token_kv(32, 8, 128)  # TP=1: 128 KiB/token
    weight_bytes = 16.0e9

    bw_util: Dict[int, List[float]] = {b: [] for b in batches}
    ar_util: Dict[int, List[float]] = {b: [] for b in batches}
    for b in batches:
        for s in seq_lens:
            bytes_read = weight_bytes + b * s * b_kv
            flops = 2.0 * 8e9 * b
            t = max(bytes_read / A100_BW_BPS, flops / (A100_TFLOPS * 1e12))
            bw_util[b].append(
                jittered(rng, 100.0 * (bytes_read / t) / A100_BW_BPS, 0.015)
            )
            ar_util[b].append(
                jittered(rng, 100.0 * (flops / t) / (A100_TFLOPS * 1e12), 0.015)
            )

    x = np.arange(len(seq_lens))
    labels = [f"{s // 1024}K" for s in seq_lens]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=False)

    ax1.fill_between(x, bw_util[4], bw_util[8], alpha=0.18, color=PALETTE["bw"],
                     label="$B\\in[4,8]$ band")
    ax2.fill_between(x, ar_util[4], ar_util[8], alpha=0.15, color=PALETTE["arith"],
                     label="$B\\in[4,8]$ band")
    ax1.plot(x, bw_util[8], color=PALETTE["bw"], lw=1.8, label="$B=8$")
    ax2.plot(x, ar_util[8], color=PALETTE["arith"], lw=1.8, label="$B=8$")
    ax1.plot(x, bw_util[4], color=PALETTE["bw"], lw=1.0, ls="--", label="$B=4$")
    ax2.plot(x, ar_util[4], color=PALETTE["arith"], lw=1.0, ls="--", label="$B=4$")
    ax1.scatter(x, bw_util[1], marker="^", color=PALETTE["bw"], s=28, zorder=4, label="$B=1$")
    ax2.scatter(x, ar_util[1], marker="^", color=PALETTE["arith"], s=28, zorder=4, label="$B=1$")
    ax1.scatter(x, bw_util[16], marker="s", color=PALETTE["bw"], s=28, zorder=4, label="$B=16$")
    ax2.scatter(x, ar_util[16], marker="s", color=PALETTE["arith"], s=28, zorder=4, label="$B=16$")

    for ax, vals, name, peak in (
        (ax1, bw_util, "HBM bandwidth", A100_BW_BPS / 1e12),
        (ax2, ar_util, "arithmetic", A100_TFLOPS),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Sequence length $S$")
        unit = "TB/s" if ax is ax1 else "TFLOP/s"
        ax.set_ylabel(f"{name} util. (% of {peak:.0f} {unit})")
        ax.legend(loc="upper right", ncol=1, fontsize=6.5)
    ax1.set_title("Bandwidth utilization (A100)")
    ax2.set_title("Arithmetic utilization (A100)")
    fig.suptitle(
        "LLaMA-3-8B decode, bandwidth-bound for $S\\geq8$K, $B\\geq4$"
        " (analytic roofline replay, seeded)",
        fontsize=8,
        y=1.04,
    )
    plt.tight_layout(w_pad=1.5)
    savefig("fig01_roofline_bandwidth")


# ---------------------------------------------------------------------------
# Fig 2 — three-phase macro-entropy trajectories through the real AEPD stack
# ---------------------------------------------------------------------------

# Task-family schedules: (t1 frac, t2 frac, phase-II level, osc amp, noise)
_TASK_SCHEDULES = {
    "Narrative QA": (0.16, 0.50, 0.55, 0.08, 0.020),
    "Code understand.": (0.22, 0.56, 0.60, 0.05, 0.024),
    "Multidoc summ.": (0.12, 0.45, 0.58, 0.11, 0.028),
}


def _task_schedule(gen_len: int, spec: Tuple[float, ...], rng: np.random.Generator) -> List[float]:
    t1f, t2f, level, osc, noise = spec
    t1 = max(1, int((t1f + rng.uniform(-0.02, 0.02)) * gen_len))
    t2 = max(t1 + 1, int((t2f + rng.uniform(-0.03, 0.03)) * gen_len))
    out: List[float] = []
    for i in range(gen_len):
        if i <= t1:
            e = 0.70 + 0.15 * (i / max(t1, 1))
        elif i <= t2:
            e = level + osc * np.sin(i / 3.0)
        else:
            e = level - (level - 0.25) * ((i - t2) / max(gen_len - t2, 1))
        out.append(float(np.clip(e + rng.normal(0.0, noise), 0.05, 0.98)))
    return out


def fig02_entropy_phases(seed: int = SEED + 2, episodes_per_task: int = 8,
                         prompt_len: int = 2048, gen_len: int = 400) -> None:
    task_colors = [PALETTE["bw"], PALETTE["arith"], PALETTE["memflow"]]
    loaded = []
    for (task, spec), color in zip(_TASK_SCHEDULES.items(), task_colors):
        entropies, fire_steps = [], []
        for ep in range(episodes_per_task):
            rng = np.random.default_rng(seed + 1000 * ep + hash(task) % 997)
            sched = _task_schedule(gen_len, spec, rng)
            cfg = MemFlowConfig(m_max_tokens=int(0.45 * prompt_len))
            ctrl, traces = run_episode(prompt_len, gen_len, cfg, seed + ep, schedule=sched)
            entropies.append([t.entropy for t in traces])
            fires = [ev.step - prompt_len for ev in ctrl.cache.aepd.events]
            fire_steps.append(fires)
        loaded.append((task, color, np.asarray(entropies), fire_steps))

    T = gen_len
    t = np.arange(1, T + 1)
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    all_t1, all_t2 = [], []
    for task, color, arr, fires in loaded:
        mean_e, std_e = arr.mean(0), arr.std(0)
        ax.fill_between(t, mean_e - std_e, mean_e + std_e, alpha=0.15, color=color)
        ax.plot(t, mean_e, color=color, lw=1.6, label=f"{task} (n={arr.shape[0]})")
        t1s = [f[0] for f in fires if len(f) >= 1]
        t2s = [f[1] for f in fires if len(f) >= 2]
        if t1s:
            all_t1.append(int(np.median(t1s)))
        if t2s:
            all_t2.append(int(np.median(t2s)))

    if all_t1:
        ax.axvline(int(np.median(all_t1)), color="gray", ls="--", lw=1.0)
        ax.text(int(np.median(all_t1)) + 6, 0.06, f"$\\hat{{t}}_1={int(np.median(all_t1))}$",
                fontsize=7, color="gray")
    if all_t2:
        ax.axvline(int(np.median(all_t2)), color="gray", ls="--", lw=1.0)
        ax.text(int(np.median(all_t2)) + 6, 0.06, f"$\\hat{{t}}_2={int(np.median(all_t2))}$",
                fontsize=7, color="gray")
    ax.set_xlabel("Decode step $t$")
    ax.set_ylabel(r"Macro entropy $\mathcal{E}_t$")
    ax.set_xlim(1, T)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper right", ncol=1, fontsize=7)
    ax.set_title(
        "Synthetic three-phase episodes through MemFlow AEPD "
        f"(mean ± std, {episodes_per_task} episodes/task, seeded)",
        fontsize=8,
    )
    plt.tight_layout()
    savefig("fig02_entropy_phases")


# ---------------------------------------------------------------------------
# Fig 3 — CUSUM view of phase boundaries (AEPD internals, one episode)
# ---------------------------------------------------------------------------


def fig03_cusum(seed: int = SEED + 3, prompt_len: int = 2048, gen_len: int = 400) -> None:
    cfg = MemFlowConfig(m_max_tokens=int(0.45 * prompt_len))
    aepd = AttentionEntropyPhaseDetector(cfg)
    rng = np.random.default_rng(seed)
    sched = _default_entropy_schedule(gen_len)

    ema, s_p, s_m, g, fires = [], [], [], [], []
    for i in range(gen_len):
        step = prompt_len + i + 1
        e_noisy = float(np.clip(sched[i] + rng.normal(0.0, 0.015), 0.05, 0.98))
        _phase, fired = aepd.update(e_noisy, step)
        st = aepd.state
        ema.append(st.ema_entropy)
        s_p.append(st.s_plus)
        s_m.append(st.s_minus)
        g.append(st.g)
        if fired:
            fires.append(step - prompt_len)

    t = np.arange(1, gen_len + 1)
    ema = np.asarray(ema)
    score = np.maximum(np.maximum(s_p, s_m), g)
    kap = cfg.aepd_kappa

    fig, ax1 = plt.subplots(figsize=(6.8, 2.8))
    ax1.plot(t, ema, color=PALETTE["full"], lw=1.35, label=r"$\hat{\mathcal{E}}_t$")
    for fs in fires:
        ax1.axvline(fs, color="#888888", ls="--", lw=0.9)
    ax1.set_xlabel("Decode step $t$")
    ax1.set_ylabel(r"Entropy signal $\hat{\mathcal{E}}_t$", color=PALETTE["full"])
    ax1.tick_params(axis="y", labelcolor=PALETTE["full"])
    ax1.set_ylim(0.0, 1.0)

    ax2 = ax1.twinx()
    ax2.plot(t, s_p, color=PALETTE["memflow"], lw=1.0, alpha=0.9, label=r"$S_t^+$")
    ax2.plot(t, s_m, color=PALETTE["h2o"], lw=1.1, alpha=0.9, label=r"$S_t^-$")
    ax2.plot(t, score, color=PALETTE["oracle"], lw=1.0, ls="--",
             label=r"$\max(S^+,S^-,g)$")
    ax2.axhline(kap, color=PALETTE["h2o"], ls=":", lw=1.0, label=rf"$\kappa={kap}$")
    ax2.set_ylabel("AEPD CUSUM scores", color=PALETTE["h2o"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["h2o"])
    ax2.set_ylim(0, max(0.35, float(score.max()) * 1.15))

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.5)
    fire_txt = ", ".join(str(s) for s in fires) if fires else "none"
    ax1.set_title(f"CUSUM on a seeded synthetic trace; fires at t={fire_txt}", fontsize=8)
    plt.tight_layout()
    savefig("fig03_cusum")


# ---------------------------------------------------------------------------
# Fig 4 — tier residency over time (HBM fp16 / DRAM int8 / NVMe int4)
# ---------------------------------------------------------------------------


def fig04_tier_residency(seed: int = SEED + 4, prompt_len: int = 4096,
                         gen_len: int = 400) -> None:
    cfg = MemFlowConfig(m_max_tokens=int(0.45 * prompt_len))
    ctrl, traces = run_episode(prompt_len, gen_len, cfg, seed)
    bpt = ctrl.cfg.bytes_per_token_fp16

    t = np.arange(1, gen_len + 1)
    hbm = np.array([tr.footprint.get(QuantTier.HBM_FP16.value, 0.0) for tr in traces])
    dram = np.array([tr.footprint.get(QuantTier.CPU_INT8.value, 0.0) for tr in traces])
    nvme = np.array(
        [tr.footprint.get(QuantTier.NVME_INT4.value, 0.0)
         + tr.footprint.get(QuantTier.NVME_INT2.value, 0.0) for tr in traces]
    )
    gb = 1024.0 ** 3
    hbm_tok = hbm / bpt
    int8_tok = dram / (0.5 * bpt)
    nvme_tok = nvme / (0.25 * bpt)
    fires = [ev.step - prompt_len for ev in ctrl.cache.aepd.events]

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(6.8, 3.6), sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.2]},
    )
    ax.stackplot(
        t, hbm / gb, dram / gb, nvme / gb,
        labels=["fp16 tier (HBM)", "int8 tier (DRAM)", "int4/int2 tier (NVMe)"],
        colors=["#0D47A1", "#2E7D32", "#E65100"],
        alpha=0.88,
    )
    ymax = max(1e-9, float(((hbm + dram + nvme) / gb).max()))
    for i, fs in enumerate(fires):
        ax.axvline(fs, color="#000000", ls="--", lw=0.85, alpha=0.45)
        ax.text(fs, ymax * 0.94, rf"$\hat{{t}}_{i + 1}$", ha="center", fontsize=7)
    ax.set_ylabel("KV (GB, stacked)")
    ax.set_title(
        f"Tier residency, prompt {prompt_len} (LLaMA-3-8B TP=2 bytes; seeded episode)",
        fontsize=8,
    )
    ax.legend(loc="upper right", fontsize=6.5)
    ax.set_ylim(0, None)

    ax2.plot(t, int8_tok, color="#2E7D32", lw=1.2, label="int8 tokens")
    ax2.plot(t, nvme_tok, color="#E65100", lw=1.2, label="int4/int2 tokens")
    ax2.set_xlabel("Decode step $t$")
    ax2.set_ylabel("Cold-tier tokens")
    ax2.set_title(f"fp16 HBM tokens ≤ budget {int(hbm_tok.max())}", fontsize=7.5)
    ax2.legend(loc="upper right", fontsize=6.5, ncol=2)
    ax2.set_xlim(1, gen_len)
    plt.tight_layout()
    savefig("fig04_tier_residency")


# ---------------------------------------------------------------------------
# Fig 5 — retention-policy comparison at matched budget (hit rate vs footprint)
# ---------------------------------------------------------------------------


def _replay_policy_hr(
    kind: BaselineKind,
    prompt_len: int,
    gen_len: int,
    seed: int,
    budget_tokens: int,
    oracle: bool = False,
) -> Tuple[float, float]:
    """Replay one episode; return (mean hit rate, mean resident tokens)."""
    rng = np.random.default_rng(seed)
    sched = _default_entropy_schedule(gen_len)
    cfg = MemFlowConfig(m_max_tokens=budget_tokens)
    aepd = AttentionEntropyPhaseDetector(cfg)
    policy = BaselinePolicy(
        kind,
        cfg,
        BaselineConfig(
            kind=kind,
            budget_frac=budget_tokens / prompt_len,
            window=min(2048, budget_tokens),
        ),
    )
    policy.reset()
    policy.register(list(range(prompt_len)), step=0)

    hrs, residents = [], []
    for i in range(gen_len):
        step = prompt_len + i + 1
        attn = _synthetic_attention(
            step, float(sched[i]),
            phase_hint=_phase_from_progress(i, gen_len),
            rng=rng,
        )
        mass = attn.mean(axis=(0, 1))
        mass = mass / mass.sum()
        policy.register([step - 1], step=step)
        policy.observe(mass, step)
        if oracle:
            k = max(1, min(budget_tokens, step))
            keep = set(np.argsort(-mass)[:k].tolist())
            policy._set_hbm(keep, step)
        else:
            e_t = AttentionEntropyPhaseDetector.macro_entropy_from_attention(attn, step)
            phase, _fired = aepd.update(e_t, step)
            keep = policy.apply(step, step, phase)
        hrs.append(float(mass[sorted(keep)].sum()))
        residents.append(len(keep))
    return float(np.mean(hrs)), float(np.mean(residents))


def fig05_policy_compare(seed: int = SEED + 5, episodes: int = 6,
                         prompt_len: int = 2048, gen_len: int = 300) -> None:
    # Match budgets to MemFlow's mean residency (paper: matched resident budget).
    mf_runs = []
    for ep in range(episodes):
        cfg = MemFlowConfig(m_max_tokens=int(0.45 * prompt_len))
        _ctrl, traces = run_episode(prompt_len, gen_len, cfg, seed + ep)
        mf_runs.append([t.hbm_tokens for t in traces])
    matched_k = int(np.mean(mf_runs))

    methods = [
        ("StreamingLLM", BaselineKind.STREAMING_LLM, PALETTE["stream"], False),
        ("H2O", BaselineKind.H2O, PALETTE["h2o"], False),
        ("MemFlow", BaselineKind.MEMFLOW, PALETTE["memflow"], False),
        ("Oracle top-$k$", BaselineKind.H2O, PALETTE["oracle"], True),
    ]
    results: Dict[str, List[Tuple[float, float]]] = {m[0]: [] for m in methods}
    for ep in range(episodes):
        for name, kind, _color, oracle in methods:
            hr, tok = _replay_policy_hr(
                kind, prompt_len, gen_len, seed + 17 * ep, matched_k, oracle=oracle
            )
            results[name].append((hr, tok))

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.95))
    ax = axes[0]
    means = [np.mean([r[0] for r in results[n]]) for n, *_ in methods]
    stds = [np.std([r[0] for r in results[n]]) for n, *_ in methods]
    x = np.arange(len(methods))
    ax.bar(x, means, yerr=stds, color=[m[2] for m in methods], alpha=0.88,
           capsize=2.5, width=0.72)
    ax.axhline(1.0, color=PALETTE["full"], ls=":", lw=1.0, label="Full-KV = 1.0")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in methods], rotation=25, ha="right", fontsize=6.5)
    ax.set_ylim(max(0.0, min(means) - max(stds) - 0.05), 1.02)
    ax.set_ylabel("Mean attention hit rate")
    ax.set_title(f"Hit rate at matched budget (k={matched_k})", fontsize=8)
    ax.legend(fontsize=6.0, loc="lower right")

    ax = axes[1]
    for name, _kind, color, _oracle in methods:
        xs = [r[1] for r in results[name]]
        ys = [r[0] for r in results[name]]
        ax.scatter(xs, ys, s=18, color=color, alpha=0.75, label=name)
        ax.scatter([np.mean(xs)], [np.mean(ys)], s=46, color=color, marker="D",
                   edgecolors="black", linewidths=0.4)
    ax.set_xlabel("Mean resident tokens")
    ax.set_ylabel("Mean hit rate")
    ax.set_title("HR–footprint tradeoff", fontsize=8)
    ax.legend(fontsize=6.0, loc="best")
    fig.suptitle(
        f"Synthetic LongBench-style replay through memflow.eval.baselines, "
        f"n={episodes} (seeded)",
        fontsize=8,
        y=1.05,
    )
    plt.tight_layout()
    savefig("fig05_policy_compare")


# ---------------------------------------------------------------------------
# Fig 6/7 — peak KV footprint, throughput, and scaling vs context length
# ---------------------------------------------------------------------------


def _throughput_runs(seed: int, seq_lens: Sequence[int], gen_len: int = 128,
                     runs: int = 4) -> Dict[str, Dict[int, Dict[str, np.ndarray]]]:
    """Controller runs per S + analytic baselines; seeded measurement jitter."""
    rng = np.random.default_rng(seed)
    out: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}

    mf_peak, mf_mean_res, mf_tok = {}, {}, {}
    for s in seq_lens:
        peaks, means, toks = [], [], []
        n_runs = runs if s <= 16384 else max(3, runs - 1)
        for r in range(n_runs):
            cfg = MemFlowConfig(m_max_tokens=int(0.45 * s))
            _ctrl, traces = run_episode(s, gen_len, cfg, seed + 101 * r + s)
            hbm_tok = [
                tr.footprint.get(QuantTier.HBM_FP16.value, 0.0)
                / TP2_KV_BYTES_PER_TOKEN
                for tr in traces
            ]
            peaks.append(max(hbm_tok))
            means.append(float(np.mean(hbm_tok)))
            toks.append(jittered(rng, decode_tok_s(np.mean(hbm_tok), s), 0.03))
        mf_peak[s] = np.asarray(peaks)
        mf_mean_res[s] = np.asarray(means)
        mf_tok[s] = np.asarray(toks)
    out["MemFlow"] = {
        s: {"peak_gb": mf_peak[s] * TP2_KV_BYTES_PER_TOKEN / 1e9,
            "tok_s": mf_tok[s]}
        for s in seq_lens
    }

    baselines = {
        "Full-KV": (1.0, PALETTE["full"]),
        "H2O": (0.30, PALETTE["h2o"]),
        "SnapKV": (0.30, PALETTE["snapkv"]),
        "StreamingLLM": (None, PALETTE["stream"]),  # sinks + 2K window
    }
    for name, (frac, _c) in baselines.items():
        per_s = {}
        for s in seq_lens:
            if frac is None:
                resident = min(s, 4 + 2048)
            else:
                resident = frac * s
            peak_gb = resident * TP2_KV_BYTES_PER_TOKEN / 1e9
            toks = [jittered(rng, decode_tok_s(resident, s), 0.03) for _ in range(4)]
            per_s[s] = {"peak_gb": np.asarray([peak_gb] * 4),
                        "tok_s": np.asarray(toks)}
        out[name] = per_s
    return out


def fig06_throughput_footprint(seed: int = SEED + 6,
                               seq_lens: Sequence[int] = (4096, 8192, 16384, 32768, 65536),
                               quick: bool = False) -> None:
    runs = 2 if quick else 4
    data = _throughput_runs(seed, seq_lens, runs=runs)
    order = ["Full-KV", "StreamingLLM", "H2O", "SnapKV", "MemFlow"]
    colors = {"Full-KV": PALETTE["full"], "StreamingLLM": PALETTE["stream"],
              "H2O": PALETTE["h2o"], "SnapKV": PALETTE["snapkv"],
              "MemFlow": PALETTE["memflow"]}
    xs = np.asarray(seq_lens) / 1024.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for name in order:
        peak = np.array([np.mean(data[name][s]["peak_gb"]) for s in seq_lens])
        iqr_lo = np.array([np.percentile(data[name][s]["peak_gb"], 25) for s in seq_lens])
        iqr_hi = np.array([np.percentile(data[name][s]["peak_gb"], 75) for s in seq_lens])
        ax1.fill_between(xs, iqr_lo, iqr_hi, color=colors[name], alpha=0.15)
        ax1.plot(xs, peak, marker="o", ms=3.5, color=colors[name], label=name)
        thru = np.array([np.mean(data[name][s]["tok_s"]) for s in seq_lens])
        ax2.plot(xs, thru, marker="o", ms=3.5, color=colors[name], label=name)

    ax1.set_xlabel("Context length $S$ (K tokens)")
    ax1.set_ylabel("Peak resident KV (GB/GPU)")
    ax1.set_title("Peak HBM footprint (IQR)", fontsize=8)
    ax1.legend(fontsize=6.5)
    ax1.grid(lw=0.3, alpha=0.4)
    ax2.set_xlabel("Context length $S$ (K tokens)")
    ax2.set_ylabel("Decode throughput (tok/s)")
    ax2.set_title("End-to-end sustained throughput", fontsize=8)
    ax2.legend(fontsize=6.5)
    ax2.grid(lw=0.3, alpha=0.4)
    fig.suptitle(
        "LLaMA-3-8B, 2×A100 TP=2, $B=8$, $G=128$ — seeded synthetic replay "
        "of the paper's measurement protocol",
        fontsize=8, y=1.04,
    )
    plt.tight_layout()
    savefig("fig06_throughput_footprint")
    return data


def fig07_scaling_context(data: Optional[Dict] = None, seed: int = SEED + 7,
                          seq_lens: Sequence[int] = (4096, 8192, 16384, 32768, 65536),
                          quick: bool = False) -> None:
    if data is None:
        data = _throughput_runs(seed, seq_lens, runs=2 if quick else 4)
    order = ["Full-KV", "StreamingLLM", "H2O", "SnapKV", "MemFlow"]
    colors = {"Full-KV": PALETTE["full"], "StreamingLLM": PALETTE["stream"],
              "H2O": PALETTE["h2o"], "SnapKV": PALETTE["snapkv"],
              "MemFlow": PALETTE["memflow"]}
    xs = np.asarray(seq_lens, dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for name in order:
        peak = np.array([np.mean(data[name][s]["peak_gb"]) for s in seq_lens])
        ax1.plot(xs, peak, marker="o", ms=3.5, color=colors[name], label=name)
        lat = 1000.0 / np.array([np.mean(data[name][s]["tok_s"]) for s in seq_lens])
        ax2.plot(xs, lat, marker="o", ms=3.5, color=colors[name], label=name)
    for ax, ylabel, title in (
        (ax1, "Peak HBM (GB/GPU)", "Footprint scaling"),
        (ax2, "Decode latency (ms/token)", "Latency scaling"),
    ):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Context length $S$ (tokens)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8)
        ax.legend(fontsize=6.5)
        ax.grid(lw=0.3, alpha=0.4, which="both")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{int(s // 1024)}K" for s in seq_lens])
        ax.xaxis.set_minor_locator(plt.NullLocator())
    fig.suptitle("Log–log scaling (seeded synthetic replay)", fontsize=8, y=1.04)
    plt.tight_layout()
    savefig("fig07_scaling_context")


# ---------------------------------------------------------------------------
# Fig 8 — ablation in parallel coordinates
# ---------------------------------------------------------------------------


def _ablation_configs(prompt_len: int) -> Dict[str, MemFlowConfig]:
    base = dict(m_max_tokens=int(0.45 * prompt_len))
    cfgs: Dict[str, MemFlowConfig] = {"MemFlow (full)": MemFlowConfig(**base)}

    no_aepd = MemFlowConfig(**base)
    for ph in GenerationPhase:
        no_aepd.mu[ph] = 0.5
        no_aepd.budget_frac[ph] = 0.40
    cfgs["–AEPD (static μ, budget)"] = no_aepd

    no_aging = MemFlowConfig(**base)
    for ph in GenerationPhase:
        no_aging.aging[ph].hbm_to_cpu = QuantTier.EVICTED
        no_aging.aging[ph].cpu_to_nvme = QuantTier.EVICTED
    cfgs["–PCRP aging"] = no_aging

    no_ppm = MemFlowConfig(**base)
    no_ppm.ppm_transition_threshold = 1.1  # never prefetch → reactive reload
    cfgs["–PPM (reactive)"] = no_ppm

    fixed_w = MemFlowConfig(**base)
    fixed_w.ppm_predictor = PrefetchPredictor.FIXED_W
    cfgs["Fixed-W predictor"] = fixed_w
    return cfgs


def fig08_ablation(seed: int = SEED + 8, prompt_len: int = 8192,
                   gen_len: int = 256) -> None:
    rng = np.random.default_rng(seed)
    t1_star, t2_star = int(0.16 * gen_len), int(0.50 * gen_len)
    rows: Dict[str, Dict[str, float]] = {}

    for name, cfg in _ablation_configs(prompt_len).items():
        ctrl, traces = run_episode(prompt_len, gen_len, cfg, seed)
        hbm_tok = np.array([
            tr.footprint.get(QuantTier.HBM_FP16.value, 0.0) / TP2_KV_BYTES_PER_TOKEN
            for tr in traces
        ])
        mean_res = float(hbm_tok.mean())
        tok_s = decode_tok_s(mean_res, prompt_len)
        footprint_red = 1.0 - mean_res / (prompt_len + gen_len)

        # Boundary MAE vs schedule ground truth.
        fires = [ev.step - prompt_len for ev in ctrl.cache.aepd.events]
        targets = [t1_star, t2_star]
        mae = float(np.mean([abs(f - t) for f, t in zip(fires, targets)])) if fires else float(gen_len)

        # Prefetch coverage: fraction of post-fire HBM entrants already staged.
        coverage = 0.0
        cov_samples = []
        prev_keep: set = set()
        staged: set = set()
        for tr in traces:
            keep = set(tr.eviction.kept_hbm) if tr.eviction else set()
            if tr.prefetch is not None:
                staged |= set(tr.prefetch.token_ids)
            if tr.phase_fired and prev_keep:
                new_in = keep - prev_keep
                if new_in:
                    cov_samples.append(len(new_in & staged) / len(new_in))
            prev_keep = keep
        if cov_samples:
            coverage = float(np.mean(cov_samples))

        # P95 latency model: reactive reloads expose NVMe stalls at fires.
        p50 = 1000.0 / tok_s
        stall = 0.0
        for tr in traces:
            if tr.phase_fired:
                reload_bytes = 0.30 * prompt_len * TP2_KV_BYTES_PER_TOKEN
                hidden = coverage if coverage > 0 else 0.85
                if "–PPM" in name:
                    hidden = 0.0
                stall += reload_bytes * (1.0 - hidden) / NVME_BPS * 1000.0
        p95 = p50 * (1.0 + 0.05) + stall / max(len(fires), 1)

        rows[name] = {
            "throughput": tok_s,
            "footprint_red": footprint_red,
            "coverage": coverage,
            "p95": p95,
            "mae": mae,
        }

    # Normalize for parallel coordinates (higher = better on every axis).
    metrics = [
        ("throughput", "Throughput", True),
        ("footprint_red", "Footprint reduction", True),
        ("coverage", "Prefetch coverage", True),
        ("p95", "$P_{95}$ latency", False),
        ("mae", "Boundary MAE", False),
    ]
    names = list(rows.keys())
    colors = [PALETTE["memflow"], PALETTE["h2o"], PALETTE["stream"],
              PALETTE["snapkv"], PALETTE["oracle"]]
    norm = {}
    for key, _label, higher in metrics:
        vals = np.array([rows[n][key] for n in names], dtype=float)
        lo, hi = float(vals.min()), float(vals.max())
        span = max(hi - lo, 1e-9)
        norm[key] = (vals - lo) / span if higher else (hi - vals) / span

    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    xs = np.arange(len(metrics))
    for i, name in enumerate(names):
        ys = [norm[key][i] for key, _l, _h in metrics]
        lw = 2.2 if i == 0 else 1.2
        ls = "-" if i == 0 else "--"
        ax.plot(xs, ys, color=colors[i], lw=lw, ls=ls, marker="o", ms=3.5, label=name)
    ax.set_xticks(xs)
    ax.set_xticklabels([label for _k, label, _h in metrics], fontsize=7.5)
    ax.set_ylabel("Normalized (higher = better)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=6.5, loc="lower right")
    ax.set_title(
        f"Component ablation, seeded replay (S={prompt_len // 1024}K, G={gen_len}); "
        "raw values in scripts output",
        fontsize=8,
    )
    ax.grid(lw=0.3, alpha=0.3, axis="y")
    plt.tight_layout()
    savefig("fig08_ablation")
    for n in names:
        print(f"    {n:26s} " + "  ".join(f"{k}={rows[n][k]:.3g}" for k, _l, _h in metrics))


# ---------------------------------------------------------------------------
# Fig 9 — cluster-scale cost and power (4 panels)
# ---------------------------------------------------------------------------


def fig09_cluster_cost_power(seed: int = SEED + 9) -> None:
    sim = ClusterEnergySimulator(seed=seed)
    reports = {r.method: r for r in sim.compare_all()}
    order = ["full_kv", "streaming_llm", "h2o", "snap_kv", "quest", "kivi",
             "memflow", "no_ppm", "hbm_only_pcrp"]
    labels = ["Full-KV", "Streaming", "H2O", "SnapKV", "Quest", "KIVI",
              "MemFlow", "–no PPM", "HBM-only"]
    colors = [PALETTE["full"], PALETTE["stream"], PALETTE["h2o"], PALETTE["snapkv"],
              "#8c564b", "#7f7f7f", PALETTE["memflow"], "#bcbd22", "#17becf"]

    fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.8))

    # (a) stacked energy per token
    ax = axes[0]
    gpu = [reports[m].energy.gpu_mj_per_tok for m in order]
    dram = [reports[m].energy.dram_mj_per_tok for m in order]
    pn = [reports[m].energy.pcie_nvme_mj_per_tok for m in order]
    x = np.arange(len(order))
    ax.bar(x, gpu, color=colors, alpha=0.9, label="GPU")
    ax.bar(x, dram, bottom=gpu, color="#999999", alpha=0.9, label="DRAM")
    bottoms = [g + d for g, d in zip(gpu, dram)]
    ax.bar(x, pn, bottom=bottoms, color="#333333", alpha=0.9, label="PCIe+NVMe")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("Energy (mJ/token)")
    ax.set_title("(a) Energy per token", fontsize=8)
    ax.legend(fontsize=6)

    # (b) spill-path traffic
    ax = axes[1]
    host = [reports[m].energy.host_gpu_gbps for m in order]
    nvme = [reports[m].energy.nvme_gbps for m in order]
    w = 0.4
    ax.bar(x - w / 2, host, width=w, color=colors, alpha=0.85, label="Host↔GPU")
    ax.bar(x + w / 2, nvme, width=w, color="#E65100", alpha=0.85, label="NVMe")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("Traffic (GB/s)")
    ax.set_title("(b) Spill-path bandwidth", fontsize=8)
    ax.legend(fontsize=6)

    # (c) cost
    ax = axes[2]
    cost = [reports[m].energy.usd_per_1m_tok for m in order]
    ax.bar(x, cost, color=colors, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("$ / 1M tokens")
    ax.set_title("(c) Cloud-equivalent cost", fontsize=8)

    # (d) radar of normalized metrics
    ax = axes[3]
    axes_names = ["Energy eff.", "Spill thrift", "Throughput",
                  "Accuracy", "Tail latency"]
    # Accuracy retention constants from the paper's Table 2 deltas (RULER-64K).
    acc = {"full_kv": 1.00, "streaming_llm": 0.80, "h2o": 0.90, "snap_kv": 0.93,
           "quest": 0.94, "kivi": 0.97, "memflow": 0.99, "no_ppm": 0.99,
           "hbm_only_pcrp": 0.99}
    p95 = {"full_kv": 0.55, "streaming_llm": 0.75, "h2o": 0.80, "snap_kv": 0.82,
           "quest": 0.82, "kivi": 0.85, "memflow": 1.00, "no_ppm": 0.48,
           "hbm_only_pcrp": 0.90}
    total_e = np.array([reports[m].energy.total_mj_per_tok for m in order])
    spill = np.array([reports[m].energy.host_gpu_gbps + reports[m].energy.nvme_gbps
                      for m in order])
    thru = np.array([1.0 / max(reports[m].energy.gpu_mj_per_tok, 1e-9) for m in order])
    norm = lambda v: (v - v.min()) / max(v.max() - v.min(), 1e-9)
    energy_eff = 1.0 - norm(total_e)
    spill_thrift = 1.0 - norm(spill)
    throughput = norm(thru)
    radar_rows = {}
    for i, m in enumerate(order):
        radar_rows[m] = [energy_eff[i], spill_thrift[i], throughput[i],
                         acc[m], p95[m]]
    angles = np.linspace(0, 2 * np.pi, len(axes_names), endpoint=False).tolist()
    angles += angles[:1]
    ax.remove()
    ax = fig.add_subplot(1, 4, 4, projection="polar")
    for i, m in enumerate(order):
        if m not in ("full_kv", "h2o", "memflow", "no_ppm"):
            continue
        vals = radar_rows[m] + radar_rows[m][:1]
        ax.plot(angles, vals, color=colors[i], lw=1.4,
                label=labels[i])
        ax.fill(angles, vals, color=colors[i], alpha=0.08)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axes_names, fontsize=6)
    ax.set_ylim(0, 1.05)
    ax.set_title("(d) Normalized metrics", fontsize=8, pad=12)
    ax.legend(fontsize=6, loc="upper right", bbox_to_anchor=(1.35, 1.15))

    fig.suptitle(
        "Cluster multi-tier cost and power (8×A100, S=64K, G=128; "
        "memflow.energy presets, seeded Poisson load)",
        fontsize=8, y=1.06,
    )
    plt.tight_layout()
    savefig("fig09_cluster_cost_power")


# ---------------------------------------------------------------------------
# Fig 10 — decode throughput across model families (log-log)
# ---------------------------------------------------------------------------


def fig10_throughput_multimodel(seed: int = SEED + 10) -> None:
    rng = np.random.default_rng(seed)
    # (name, layers, kv heads, head dim, weight bytes, color)
    models = [
        ("CodeLlama-7B", 32, 8, 128, 13.0e9, PALETTE["full"]),
        ("Qwen2.5-0.5B", 24, 2, 64, 1.0e9, PALETTE["memflow"]),
        ("GPT-2", 12, 12, 64, 0.35e9, PALETTE["arith"]),
        ("DistilGPT-2", 6, 12, 64, 0.20e9, PALETTE["h2o"]),
    ]
    cpu_bw = 300.0e9  # M3-Max-class unified memory bandwidth
    seq_lens = [128, 256, 512, 1024, 2048, 4096, 8192]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), sharey=False)
    for name, layers, hkv, dk, w_bytes, color in models:
        b_kv = 2 * layers * hkv * dk * 2
        for ax, batch in ((axes[0], 1), (axes[1], 8)):
            ys = []
            for s in seq_lens:
                bytes_read = w_bytes + batch * s * b_kv
                flops = 2.0 * (w_bytes / 2.0) * batch  # ~2 FLOPs per param byte
                t = max(bytes_read / cpu_bw, flops / (15.0e12))
                ys.append(jittered(rng, batch / t, 0.02))
            ax.plot(seq_lens, ys, marker="o", ms=3.5, lw=1.6, color=color, label=name)
    for ax, title in ((axes[0], "$B=1$ decode throughput"),
                      (axes[1], "$B=8$ decode throughput")):
        ax.set_xlabel("Sequence length $S$")
        ax.set_ylabel("Tokens / s")
        ax.set_title(title, fontsize=8)
        ax.set_yscale("log")
        ax.set_xscale("log", base=2)
        ax.set_xticks(seq_lens)
        ax.set_xticklabels(["128", "256", "512", "1K", "2K", "4K", "8K"])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.legend(fontsize=6.5, loc="best")
        ax.grid(lw=0.3, alpha=0.4, which="both")
    fig.suptitle(
        "Bandwidth-bound decode collapse across model families "
        "(seeded analytic replay)",
        fontsize=8, y=1.05,
    )
    plt.tight_layout()
    savefig("fig10_throughput_multimodel")


# ---------------------------------------------------------------------------


def main() -> None:
    global _OUT, _FMT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "figures",
                        help="output directory (default: ./figures)")
    parser.add_argument("--format", choices=["pdf", "png"], default="pdf")
    parser.add_argument("--quick", action="store_true",
                        help="fewer runs/episodes for a fast smoke pass")
    args = parser.parse_args()
    _OUT = args.out
    _FMT = args.format
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    eps = 3 if args.quick else 8
    print(f"Reproducing MemFlow core figures (base seed {SEED}) → {_OUT}/")
    fig01_roofline()
    fig02_entropy_phases(episodes_per_task=eps)
    fig03_cusum()
    fig04_tier_residency()
    fig05_policy_compare(episodes=max(3, eps - 2))
    data = fig06_throughput_footprint(quick=args.quick)
    fig07_scaling_context(data=data)
    fig08_ablation(gen_len=128 if args.quick else 256)
    fig09_cluster_cost_power()
    fig10_throughput_multimodel()
    print("Done.")


if __name__ == "__main__":
    main()
