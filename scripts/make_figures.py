#!/usr/bin/env python3
"""Run the core MemFlow experiments and plot them.

Every curve is computed by running the controller in ``memflow.gpu`` over
attention traces, or measured on this machine (bandwidth, overhead).
Nothing is hand-tuned per method.

    python scripts/make_figures.py                         # synthetic traces
    python scripts/make_figures.py --traces results/traces # recorded traces
    python scripts/make_figures.py --entropy-traces DIR    # extra entropy-only traces

Figures and ``summary.json`` go to ``--out`` (default ``results/figures``).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from memflow.config import MemFlowConfig, PrefetchPredictor  # noqa: E402
from memflow.energy.accounting import account_request  # noqa: E402
from memflow.eval.replay import (  # noqa: E402
    f1_score, load_traces, predict_series, replay_baseline, replay_memflow,
    run_aepd, synthetic_trace, train_predictor,
)
from memflow.gpu import GpuMemFlowController  # noqa: E402
from memflow.prefetch import ProactivePrefetchManager  # noqa: E402
from memflow.profiling.bw_sweep import BWSweepConfig, run_bw_sweep  # noqa: E402
from memflow.profiling.roofline import HARDWARE, ModelGeom, gqa_traffic_ratio  # noqa: E402
from memflow.tiers import bytes_per_token_kv  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
PHASE_COLORS = {1: "#dbe9f6", 2: "#fde9c8", 3: "#dcefdc"}
GEOM = (32, 8, 128)  # LLaMA-3-8B geometry for byte / transfer accounting
BPT = bytes_per_token_kv(*GEOM)


class Ctx:
    def __init__(self, args):
        self.a = args
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.cfg = MemFlowConfig(aepd_kappa=args.kappa, aepd_delta0=args.delta0)
        if args.traces:
            traces = load_traces(args.traces, args.limit)
            self.label = f"recorded: {traces[0].meta.get('model', 'model')}"
            self.train, self.test = traces[0::2], traces[1::2] or traces
        else:
            mk = lambda s: synthetic_trace(args.prompt_len, args.gen_len, args.seed + s)  # noqa: E731
            self.label = "synthetic workload"
            self.train = [mk(1000 + i) for i in range(args.n_train)]
            self.test = [mk(i) for i in range(args.n_test)]
        self.etraces = load_traces(args.entropy_traces, 60) if args.entropy_traces else self.test
        self.elabel = "recorded entropy" if args.entropy_traces else self.label
        self.summary = {"source": self.label, "n_test": len(self.test), "seed": args.seed,
                        "kappa": args.kappa, "delta0": args.delta0}
        self.pred = train_predictor(PrefetchPredictor.LSTM_LITE, self.train, self.cfg, seed=args.seed)

    def save(self, fig, name, label=None):
        fig.text(0.99, 0.005, label or self.label, ha="right", va="bottom", fontsize=7, color="gray")
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        fig.savefig(self.out / f"{name}.png")
        plt.close(fig)
        print("wrote", self.out / f"{name}.png", flush=True)

    def run(self, tr, cfg=None, **kw):
        cfg = cfg or self.cfg
        pred = self.pred if cfg.ppm_predictor == PrefetchPredictor.LSTM_LITE else None
        return replay_memflow(tr, cfg, geom=GEOM, predictor=pred, device=self.a.device, **kw)

    def example(self):
        return max(self.test, key=lambda t: len(run_aepd(t, self.cfg)["fires"]))


def shade(ax, phase):
    start = 0
    for i in range(1, len(phase) + 1):
        if i == len(phase) or phase[i] != phase[start]:
            ax.axvspan(start, i, color=PHASE_COLORS[int(phase[start])], lw=0, label=f"Phase {'I' * int(phase[start])}")
            start = i


def fig_bandwidth(c: Ctx):
    cuda = torch.cuda.is_available()
    cfg = BWSweepConfig(device="cuda" if cuda else "cpu", T_end=120 if cuda else 60, T_warm=50,
                        seq_lens=[4096, 16384, 65536] if cuda else [512, 2048, 8192],
                        batches=[1, 4, 16] if cuda else [1, 2, 4], geom=ModelGeom(), seed=c.a.seed)
    res = run_bw_sweep(cfg)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    for B in cfg.batches:
        pts = [p for p in res.points if p.batch == B]
        line, = a1.plot([p.seq_len for p in pts], [p.hbm_util_pct for p in pts], "o-", label=f"B={B} bandwidth")
        a1.plot([p.seq_len for p in pts], [p.arith_util_pct for p in pts], "s--", color=line.get_color(), label=f"B={B} compute")
    a1.set(xscale="log", xlabel="sequence length", ylabel="% of peak", title=f"Decode attention ({res.device}, measured)")
    a1.legend(fontsize=7)
    S = np.logspace(10, 17, 50, base=2)
    for B in (1, 4, 16):
        a2.plot(S, [gqa_traffic_ratio(s, B) for s in S], label=f"B={B}")
    a2.axhline(1, color="k", ls=":")
    a2.set(xscale="log", yscale="log", xlabel="sequence length", ylabel=r"$\rho = BS/(g\,d)$",
           title="KV/weight traffic ratio (analytic, GQA g=4)")
    a2.legend()
    c.summary["bandwidth"] = res.to_dict()
    c.save(fig, "01_bandwidth", f"measured on {res.device}")


def fig_entropy(c: Ctx):
    groups = defaultdict(list)
    for tr in c.etraces:
        groups[tr.source].append(tr)
    names = sorted(groups)[:4]
    fig, axes = plt.subplots(1, len(names), figsize=(max(5, 3.4 * len(names)), 3.2), squeeze=False, sharey=True)
    stats = {}
    for ax, n in zip(axes[0], names):
        runs = [run_aepd(t, c.cfg) for t in groups[n]]
        E = np.stack([r["feats"][:, 0] for r in runs])
        x = np.arange(E.shape[1])
        ax.plot(x, E.mean(0), color="C0")
        ax.fill_between(x, *np.percentile(E, [25, 75], axis=0), alpha=0.25, color="C0")
        for k, col in ((0, "C1"), (1, "C2")):
            f = [r["fires"][k] for r in runs if len(r["fires"]) > k]
            if f:
                ax.axvline(np.median(f), color=col, ls="--", label=f"I{'I' * k}→II{'I' * k}: {len(f)}/{len(runs)}")
        nf = [len(r["fires"]) for r in runs]
        stats[n] = {"n": len(runs), "mean_transitions": float(np.mean(nf))}
        ax.set(title=f"{n} (n={len(runs)})", xlabel="decode step")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
        else:
            ax.text(0.5, 0.9, "no AEPD transition", transform=ax.transAxes, ha="center")
    axes[0][0].set_ylabel(r"smoothed entropy $\hat{E}_t$")
    c.summary["entropy"] = stats
    c.save(fig, "02_entropy_phases", c.elabel)


def fig_cusum(c: Ctx):
    tr = max(c.etraces, key=lambda t: len(run_aepd(t, c.cfg)["fires"]))
    r = run_aepd(tr, c.cfg)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 4.4), sharex=True)
    shade(a1, r["phase"])
    a1.plot(tr.entropy, color="gray", lw=0.7, label=r"$E_t$")
    a1.plot(r["feats"][:, 0], color="k", label=r"$\hat{E}_t$")
    a1.set(ylabel="normalized entropy", title=f"AEPD on one trace ({tr.source})")
    a1.legend(ncol=5, fontsize=7)
    a2.plot(r["feats"][:, 2], color="C3")
    a2.axhline(c.cfg.aepd_kappa, color="k", ls="--", label=r"$\kappa$")
    a2.axhline(c.cfg.aepd_kappa * c.cfg.ppm_kappa_pf_frac, color="C0", ls=":", label=r"$\kappa_{pf}$")
    for f in r["fires"]:
        a2.axvline(f, color="C3", alpha=0.4)
    a2.set(xlabel="decode step", ylabel="CUSUM score")
    a2.legend(fontsize=7)
    c.save(fig, "03_cusum", c.elabel)


def fig_tiers(c: Ctx):
    tr = c.example()
    r = c.run(tr)
    x = np.arange(tr.gen_len)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    labels = ["HBM", "CPU", "NVMe"]
    a1.stackplot(x, r.tiers.T, labels=labels, alpha=0.85)
    a1.plot(x, tr.prompt_len + x + 1, "k--", lw=1, label="Full-KV")
    a1.set(xlabel="decode step", ylabel="tokens", title="Resident tokens by tier")
    a1.legend(fontsize=7, loc="lower left")
    a2.stackplot(x, r.tier_bytes.T / 1e6, labels=labels, alpha=0.85)
    a2.plot(x, (tr.prompt_len + x + 1) * BPT / 1e6, "k--", lw=1, label="Full-KV")
    a2.set(xlabel="decode step", ylabel="MB (LLaMA-3-8B geometry)", title="Bytes by tier")
    a2.legend(fontsize=7, loc="lower left")
    c.save(fig, "04_tier_residency")


def fig_policies(c: Ctx):
    fracs = [0.2, 0.3, 0.45, 0.6, 0.8]
    res = defaultdict(list)
    for f in fracs:
        cfg = copy.deepcopy(c.cfg)
        cfg.m_max_fullkv_frac = f
        acc = defaultdict(list)
        for tr in c.test:
            T = tr.prompt_len + tr.gen_len
            m = c.run(tr, cfg)
            acc["MemFlow"].append((m.hbm.mean() / T, m.coverage.mean()))
            for k, name in (("h2o", "H2O"), ("streaming", "StreamingLLM"), ("topk", "Top-k (clairvoyant, per-step)")):
                b = replay_baseline(tr, k, m.hbm if k == "topk" else max(8, int(round(m.hbm.mean()))))
                acc[name].append((b.hbm.mean() / T, b.coverage.mean()))
        for k, v in acc.items():
            res[k].append(np.mean(v, axis=0).tolist())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, v in res.items():
        v = np.array(v)
        a1.plot(v[:, 0] * 100, v[:, 1] * 100, "o--" if "Top" in k else "o-", label=k)
    a1.set(xlabel="mean HBM tokens (% of full)", ylabel="attention coverage (%)", title="Matched mean HBM budget")
    a1.legend(fontsize=7)
    # iso-peak: every method capped at 0.3 S
    iso = defaultdict(list)
    for tr in c.test:
        T = tr.prompt_len + tr.gen_len
        cap = int(0.3 * T)
        cfg = copy.deepcopy(c.cfg)
        cfg.iso_peak_bytes = cap * BPT
        iso["MemFlow"].append(c.run(tr, cfg).coverage.mean())
        iso["H2O"].append(replay_baseline(tr, "h2o", cap).coverage.mean())
        iso["StreamingLLM"].append(replay_baseline(tr, "streaming", cap).coverage.mean())
    names = list(iso)
    a2.bar(names, [np.mean(iso[n]) * 100 for n in names], yerr=[np.std(iso[n]) * 100 for n in names],
           color=["C0", "C1", "C2"], capsize=4)
    a2.set(ylabel="attention coverage (%)", title="Iso-peak HBM (cap = 0.3 S)")
    c.summary["policies"] = dict(res)
    c.summary["iso_peak"] = {n: float(np.mean(iso[n])) for n in names}
    c.save(fig, "05_policy_compare")


def fig_genlen(c: Ctx):
    G = min(t.gen_len for t in c.test)
    lens = sorted({g for g in (32, 64, 128, 256, 512, 1024) if g < G} | {G})
    cov, h2o, red = [], [], []
    for g in lens:
        a, b, d = [], [], []
        for tr in c.test:
            m = c.run(tr, gen_len=g)
            full = (tr.prompt_len + np.arange(g) + 1).mean()
            a.append(m.coverage.mean())
            d.append(1 - m.hbm.mean() / full)
            b.append(replay_baseline(tr, "h2o", max(8, int(round(m.hbm.mean()))), gen_len=g).coverage.mean())
        cov.append(np.mean(a)); h2o.append(np.mean(b)); red.append(np.mean(d))  # noqa: E702
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    a1.plot(lens, np.array(cov) * 100, "o-", label="MemFlow")
    a1.plot(lens, np.array(h2o) * 100, "s-", label="H2O (matched mean)")
    a1.set(xscale="log", xlabel="generation length", ylabel="attention coverage (%)", title="Coverage vs generation length")
    a1.legend()
    a2.plot(lens, np.array(red) * 100, "o-", color="C2")
    a2.set(xscale="log", xlabel="generation length", ylabel="mean HBM reduction (%)", title="HBM reduction vs Full-KV")
    c.summary["genlen"] = {"G": lens, "memflow": cov, "h2o": h2o, "reduction": red}
    c.save(fig, "06_genlen")


def fig_ablation(c: Ctx):
    variants = {"full": "Full", "no_aepd": "–AEPD", "no_phase3": "–Phase III", "no_aging": "–Aging",
                "no_ppm": "–PPM", "fixed_w": "Fixed-W", "oracle": "Oracle PPM"}
    res = {}
    for v, name in variants.items():
        cfg = c.cfg.ablation(v)
        runs = [c.run(tr, cfg) for tr in c.test]
        T = np.array([tr.prompt_len + tr.gen_len for tr in c.test])
        res[name] = {
            "coverage": float(np.mean([r.coverage.mean() for r in runs])),
            "hbm_frac": float(np.mean([r.hbm.mean() / t for r, t in zip(runs, T)])),
            "stall_ms": float(np.mean([r.stall_ms.sum() for r in runs])),
            "pcie_mb": float(np.mean([r.pcie_bytes for r in runs]) / 1e6),
        }
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    names = list(res)[::-1]
    for ax, (k, s, title) in zip(axes, [("coverage", 100, "Coverage (%)"), ("hbm_frac", 100, "Mean HBM (% of full)"),
                                        ("stall_ms", 1, "Modeled reload stall (ms/req)"), ("pcie_mb", 1, "PCIe traffic (MB/req)")]):
        ax.barh(names, [res[n][k] * s for n in names], color=["C0" if n == "Full" else "0.6" for n in names])
        ax.set_title(title)
    c.summary["ablation"] = res
    c.save(fig, "07_ablation")


def fig_predictors(c: Ctx):
    W = c.cfg.ppm_horizon
    runs = [run_aepd(t, c.cfg) for t in c.test]
    n_fires = sum(len(r["fires"]) for r in runs)
    res = {}
    for kind in PrefetchPredictor:
        if kind == PrefetchPredictor.ORACLE:
            continue
        pred = c.pred if kind == PrefetchPredictor.LSTM_LITE else train_predictor(kind, c.train, c.cfg, seed=c.a.seed)
        t0 = time.perf_counter()
        P, Y = [], []
        for tr, r in zip(c.test, runs):
            # Only steps where a further transition is possible are scored.
            live = (r["phase"] <= c.cfg.aepd_max_transitions)
            P.append(predict_series(pred, tr, r)[live] >= c.cfg.ppm_transition_threshold)
            Y.append(ProactivePrefetchManager.build_labels(r["fires"], tr.gen_len, W)[live] > 0.5)
        us = (time.perf_counter() - t0) / sum(t.gen_len for t in c.test) * 1e6
        p, rc, f1 = f1_score(np.concatenate(P), np.concatenate(Y))
        res[kind.value] = {"precision": p, "recall": rc, "f1": f1, "us_per_step": us}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4))
    x = np.arange(len(res))
    for j, k in enumerate(("precision", "recall", "f1")):
        a1.bar(x + (j - 1) * 0.27, [v[k] for v in res.values()], 0.27, label=k)
    a1.set_xticks(x, list(res), rotation=25, ha="right")
    a1.set(ylim=(0, 1.05), title=f"Transition within W={W} ({n_fires} held-out transitions)")
    a1.legend(fontsize=7)
    a2.bar(x, [v["us_per_step"] for v in res.values()], color="0.5")
    a2.set_xticks(x, list(res), rotation=25, ha="right")
    a2.set(yscale="log", ylabel="µs / step", title="Measured predictor cost (CPU)")
    c.summary["predictors"] = res
    c.save(fig, "08_predictors")


def fig_overhead(c: Ctx):
    lens = [1024, 4096, 16384, 65536] if c.a.device.startswith("cuda") else [1024, 4096, 16384]
    cfg = c.cfg.ablation("no_ppm")
    ms = []
    g = torch.Generator().manual_seed(c.a.seed)
    for n in lens:
        ctrl = GpuMemFlowController(copy.deepcopy(cfg), device=c.a.device, keep_traces=False)
        ctrl.on_prefill(n, gen_len_hint=40)
        a = torch.softmax(torch.randn(n + 40, generator=g), 0).to(c.a.device)
        ctrl.on_decode_step(n + 1, a[: n + 1], entropy=0.5)
        t0 = time.perf_counter()
        for i in range(2, 40):
            ctrl.on_decode_step(n + i, a[: n + i], entropy=0.5)
        ms.append((time.perf_counter() - t0) / 38 * 1e3)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(lens, ms, "o-")
    ax.set(xscale="log", xlabel="context length", ylabel="ms / step", ylim=(0, None),
           title=f"AEPD+PCRP control-plane cost ({c.a.device})")
    c.summary["overhead_ms"] = dict(zip(map(str, lens), ms))
    c.save(fig, "09_overhead", f"measured on {c.a.device}")


def fig_energy(c: Ctx):
    """Analytic per-request model: roofline decode time x TDP + transfer energy."""
    ctx_scale = c.a.model_ctx
    weight_bytes = 16e9  # 8B params, bf16
    batch = 8
    fracs, xfer = {}, {}
    for v in ("full", "no_aepd", "no_aging", "no_ppm"):
        runs = [c.run(tr, c.cfg.ablation(v)) for tr in c.test]
        T = [tr.prompt_len + tr.gen_len for tr in c.test]
        fracs[v] = np.mean([r.hbm.mean() / t for r, t in zip(runs, T)])
        # Scale transfer volume linearly with context.
        xfer[v] = (np.mean([r.pcie_bytes * ctx_scale / t / tr.gen_len for r, t, tr in zip(runs, T, c.test)]),
                   np.mean([r.nvme_bytes * ctx_scale / t / tr.gen_len for r, t, tr in zip(runs, T, c.test)]))
    rows = {"Full-KV": (1.0, 0, 0), "H2O (0.3S)": (0.3, 0, 0)}
    for v, n in (("full", "MemFlow"), ("no_aepd", "–AEPD"), ("no_aging", "–Aging"), ("no_ppm", "–PPM")):
        rows[n] = (fracs[v], *xfer[v])
    out = {}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for hw in ("A100", "H100", "B200"):
        p = HARDWARE[hw]
        out[hw] = {}
        for n, (f, pcie, nvme) in rows.items():
            kv = ctx_scale * BPT * f
            b = int(min(batch, (p.hbm_gb * 1e9 * 0.9 - weight_bytes) // kv))
            if b < 1:
                continue
            step = (weight_bytes + b * kv) / (p.hbm_tb_s * 1e12)
            per_tok = step / b
            e = account_request(method=n, gen_tokens=1, gpu_energy_j=p.tdp_w * per_tok, dram_bytes=pcie,
                                pcie_bytes=pcie, nvme_bytes=nvme, gpu_seconds=per_tok)
            out[hw][n] = {"tok_s": 1 / per_tok, "mj_per_tok": e.total_mj_per_tok, "usd_per_1m": e.usd_per_1m_tok, "batch": b}
    x = np.arange(len(rows))
    for ax, (k, title) in zip(axes, [("tok_s", "Decode tok/s (upper bound)"), ("mj_per_tok", "mJ / token"),
                                     ("usd_per_1m", "$ / 1M tokens (at $1.50/GPU-h)")]):
        for j, hw in enumerate(out):
            ax.bar(x + (j - 1) * 0.27, [out[hw].get(n, {}).get(k, 0) for n in rows], 0.27, label=hw)
        ax.set_xticks(x, list(rows), rotation=30, ha="right")
        ax.set_title(title)
    axes[0].legend(fontsize=7)
    c.summary["energy_model"] = out
    c.save(fig, "10_energy_model", f"analytic model, 8B, ctx={ctx_scale}, B≤{batch}; residency from {c.label}")


FIGS = [fig_bandwidth, fig_entropy, fig_cusum, fig_tiers, fig_policies, fig_genlen,
        fig_ablation, fig_predictors, fig_overhead, fig_energy]


def main(argv=None):
    d = MemFlowConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--traces", help="directory of recorded traces")
    ap.add_argument("--entropy-traces", help="entropy-only traces for figures 02-03")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=24)
    ap.add_argument("--n-test", type=int, default=8)
    ap.add_argument("--prompt-len", type=int, default=768)
    ap.add_argument("--gen-len", type=int, default=300)
    ap.add_argument("--kappa", type=float, default=d.aepd_kappa)
    ap.add_argument("--delta0", type=float, default=d.aepd_delta0)
    ap.add_argument("--model-ctx", type=int, default=32768)
    ap.add_argument("--device", default="cpu", help="device for the controller")
    ap.add_argument("--only", nargs="*", help="subset, e.g. --only entropy tiers")
    args = ap.parse_args(argv)
    c = Ctx(args)
    for f in FIGS:
        if not args.only or f.__name__[4:] in args.only:
            f(c)
    (c.out / "summary.json").write_text(json.dumps(c.summary, indent=2, default=float))


if __name__ == "__main__":
    main()
