"""Tasks: environment, trace collection, motivation and mechanism."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.core import (TASK_FAMILIES, Ctx, full_len, mean, median, save_trace, task)
from memflow import cuda_ext
from memflow.config import MemFlowConfig
from memflow.eval.replay import replay_baseline, run_aepd, synthetic_trace
from memflow.profiling.bw_sweep import BWSweepConfig, run_bw_sweep
from memflow.profiling.roofline import HARDWARE, ModelGeom, gqa_traffic_ratio

ROOT = Path(__file__).resolve().parents[1]


@task("setup", "Environment check and unit tests", "measured")
def env_check(c: Ctx):
    import transformers
    py = ROOT / ".venv/bin/python"
    py = str(py) if py.exists() else sys.executable
    r = subprocess.run([py, "-m", "pytest", "-v", "--no-header", "-p", "no:cacheprovider"],
                       cwd=ROOT, capture_output=True, text=True)
    (c.dir / "pytest.log").write_text(r.stdout + r.stderr)
    tail = (r.stdout.strip().splitlines() or ["no output"])[-1]
    c.log.info("pytest: %s", tail)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    if r.returncode:
        raise RuntimeError(f"unit tests failed: {tail}")
    return {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "device": c.a.device, "cpus": os.cpu_count(),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "cuda_kernels": cuda_ext.has_gpu_control_plane(), "git": git, "dirty_files": dirty,
            "pytest": tail, "model": c.model_name, "scale": c.a.scale, "params": c.s}


def record_set(c: Ctx, out: Path, model_path, families, per, P, G, skip=0, temperature=0.0):
    from experiments.lm import geometry, record
    tok, model = c.model(model_path)
    rows = []
    for fam in families:
        done = 0
        for j, rec in enumerate(c.records(fam, per * 4, skip)):
            if done >= per:
                break
            f = out / f"{fam}_{done:03d}.npz"
            ids = tok(rec["context"][: P * 10], return_tensors="pt").input_ids
            if ids.shape[1] < P:
                continue
            if not f.exists():
                t0 = time.time()
                tr = record(model, ids[:, :P].to(c.a.device), G, fam, temperature, c.a.seed + j,
                            {"model": Path(model_path).name, "id": rec.get("_id"), "temperature": temperature, "idx": done,
                             "geom": geometry(model)})
                save_trace(f, tr)
                c.log.info("recorded %s E=%.3f (%.1fs)", f.name, tr.entropy.mean(), time.time() - t0)
            z = np.load(f)
            rows.append({"trace": f.name, "task": fam, "mean_entropy": float(z["entropy"].mean())})
            done += 1
    return rows


@task("setup", "Record attention traces from the model", "measured")
def record_traces(c: Ctx):
    rows = record_set(c, c.trace_dir, c.a.model, TASK_FAMILIES, c.s["per_task"], c.s["P"], c.s["G"])
    c.table("traces", rows)
    return {"n_traces": len(rows), "prompt_len": c.s["P"], "gen_len": c.s["G"], "dir": str(c.trace_dir)}


@task("fig:roofline, tab:bwsweep", "Decode attention bandwidth vs compute utilization", "measured")
def roofline(c: Ctx):
    cuda = torch.cuda.is_available()
    cfg = BWSweepConfig(device="cuda" if cuda else "cpu", seed=c.a.seed, geom=ModelGeom(),
                        **({} if cuda else dict(seq_lens=[512, 1024, 2048, 4096, 8192], batches=[1, 4, 8], T_end=60)))
    res = run_bw_sweep(cfg)
    rows = c.table("bw_sweep", res.to_dict()["points"])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for B in cfg.batches:
        pts = [p for p in res.points if p.batch == B]
        l, = ax.plot([p.seq_len for p in pts], [p.hbm_util_pct for p in pts], "o-", label=f"BW B={B}")
        ax.plot([p.seq_len for p in pts], [p.arith_util_pct for p in pts], "s--", color=l.get_color(), label=f"FLOP B={B}")
    ax.set(xscale="log", xlabel="S", ylabel="% of peak", title=f"BW-Sweep on {res.device}")
    ax.legend(fontsize=7, ncol=2)
    c.fig(fig, "roofline", f"measured, {res.device}")
    return {"device": res.device, "peak_tb_s": res.peak_hbm_tb_s, "peak_tflops": res.peak_tflops,
            "rho_32k_b8_g4": gqa_traffic_ratio(32768, 8), "rho_32k_b8_g1": gqa_traffic_ratio(32768, 8, num_kv_heads=32),
            "max_bw_util_pct": max(r["hbm_util_pct"] for r in rows),
            "max_arith_util_pct": max(r["arith_util_pct"] for r in rows),
            "ridge_flop_per_byte": {k: v.tflops / v.hbm_tb_s for k, v in HARDWARE.items()}}


def groups(traces):
    g = defaultdict(list)
    for t in traces:
        g[t.source].append(t)
    return g


@task("fig:entropy_phases", "Attention entropy trajectories per task", "measured")
def entropy_phases(c: Ctx):
    g = groups(c.traces)
    fig, axes = plt.subplots(1, len(g), figsize=(3.3 * len(g), 3.2), sharey=True, squeeze=False)
    rows = []
    for ax, (n, ts) in zip(axes[0], sorted(g.items())):
        E = np.stack([t.entropy for t in ts])
        runs = [run_aepd(t, c.cfg) for t in ts]
        x = np.arange(E.shape[1])
        m, s = E.mean(0), E.std(0)
        ax.plot(x, m)
        ax.fill_between(x, m - s, m + s, alpha=0.25)
        row = {"task": n, "n": len(ts), "e_first50": m[:50].mean(), "e_mid": m[len(m) // 2 - 25 : len(m) // 2 + 25].mean(),
               "e_last50": m[-50:].mean(), "slope_per_100": np.polyfit(x, m, 1)[0] * 100}
        for k in (0, 1):
            f = [r["fires"][k] for r in runs if len(r["fires"]) > k]
            row[f"n_t{k+1}"], row[f"median_t{k+1}"] = len(f), median(f)
            if f:
                ax.axvline(np.median(f), color=f"C{k+1}", ls="--", label=f"t{k+1} ({len(f)}/{len(ts)})")
        if not row["n_t1"]:
            ax.text(0.5, 0.05, "no AEPD fire", transform=ax.transAxes, ha="center", fontsize=8)
        else:
            ax.legend(fontsize=7)
        ax.set(title=n, xlabel="decode step")
        rows.append(row)
    axes[0][0].set_ylabel("E_t (mean ± std)")
    c.fig(fig, "entropy_phases")
    return {"rows": c.table("entropy", rows)}


def kstar_series(tr, thr=0.95):
    """Per-step k* under cumulative-attention ranking and under oracle top-k."""
    cum = np.concatenate([tr.prefill * 20.0, np.zeros(tr.gen_len)])
    kc, ko, lin, rec = [], [], [], []
    for i in range(tr.gen_len):
        a = tr.row(i).astype(np.float64)
        t = len(a)
        order = np.argsort(-cum[:t], kind="stable")
        cs = np.cumsum(a[order])
        kc.append(np.searchsorted(cs, thr) + 1)
        ko.append(np.searchsorted(np.cumsum(np.sort(a)[::-1]), thr) + 1)
        fr = np.linspace(0.1, 0.9, 9)
        lin.append(np.abs(cs[(fr * t).astype(int) - 1] - fr).max())
        keep = np.zeros(t, bool)
        keep[-200:] = True
        keep[order[: int(np.ceil(0.05 * t))]] = True
        rec.append(a[keep].sum())
        cum[:t] += a
    return np.array(kc), np.array(ko), np.array(lin), np.array(rec)


@task("tab:kstar, prop:hit", "Evidence-span size k* and hit-rate proposition", "measured")
def kstar(c: Ctx):
    rows, curves = [], {}
    for n, ts in sorted(groups(c.traces).items()):
        per = []
        for t in ts:
            kc, ko, lin, rec = kstar_series(t)
            ph = run_aepd(t, c.cfg)["phase"]
            seg = ph == 2
            basis = "phase_II"
            if not seg.any():  # fall back to the middle third, flagged
                G = t.gen_len
                seg = (np.arange(G) >= G // 3) & (np.arange(G) < 2 * G // 3)
                basis = "middle_third"
            third = np.arange(t.gen_len) >= 2 * t.gen_len // 3
            per.append((np.median(kc[seg]), np.median(ko[seg]), lin[: t.gen_len // 3].mean(), rec[third].mean(), basis))
            curves.setdefault(n, []).append(ko)
        v = np.array([p[:4] for p in per])
        rows.append({"task": n, "n": len(ts), "kstar_cum_median": np.median(v[:, 0]),
                     "iqr_lo": np.percentile(v[:, 0], 25), "iqr_hi": np.percentile(v[:, 0], 75),
                     "kstar_oracle_median": np.median(v[:, 1]), "t_over_kstar_oracle": (ts[0].prompt_len + ts[0].gen_len / 2) / np.median(v[:, 1]),
                     "max_dev_from_linear_early": v[:, 2].mean(), "hr_recency200_anchors_late": v[:, 3].mean(),
                     "n_phase_II": sum(p[4] == "phase_II" for p in per)})
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for n, v in curves.items():
        ax.plot(np.median(v, 0), label=n)
    ax.set(xlabel="decode step", ylabel="k* (tokens for HR≥0.95)", title="Oracle k* over decode")
    ax.legend(fontsize=8)
    c.fig(fig, "kstar")
    return {"rows": c.table("kstar", rows), "theory_hr_phase3": 0.05 + 0.95 * (1 - 0.97**200),
            "note": "middle third used when AEPD never enters Phase II"}


@task("prop:gap", "Optimality gap of retrospective vs phase-aware retention", "replay")
def optimality_gap(c: Ctx):
    nus, retro, pcrp = [], [], []
    for t in c.test:
        A = t.attn.astype(np.float32)
        P = t.prompt_len
        nus.append(np.mean([np.abs(A[i, : P + i + 1] - A[i - 1, : P + i + 1]).sum() for i in range(1, t.gen_len)]))
        r = c.run(t)
        opt = replay_baseline(t, "topk", r.hbm).coverage
        k = int(round(r.hbm.mean()))
        retro.append(replay_baseline(t, "topk", k).coverage - replay_baseline(t, "h2o", k).coverage)
        pcrp.append(opt - r.coverage)
    R, M = np.mean(retro, 0), np.mean(pcrp, 0)
    x = np.arange(len(R))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    sm = lambda v: np.convolve(v, np.ones(10) / 10, "valid")  # noqa: E731
    ax.plot(sm(R), label="H2O gap")
    ax.plot(sm(M), label="MemFlow gap")
    ax.set(xlabel="decode step", ylabel="gap to oracle top-k", title="Optimality gap")
    ax.legend()
    c.fig(fig, "gap")
    return {"nu_mean_l1": mean(nus), "gap_h2o": R.mean(), "gap_memflow": M.mean(),
            "slope_h2o_per_100": np.polyfit(x, R, 1)[0] * 100, "slope_memflow_per_100": np.polyfit(x, M, 1)[0] * 100}


def pick(c):
    return max(c.traces, key=lambda t: (len(run_aepd(t, c.cfg)["fires"]), float(np.ptp(t.entropy))))


@task("fig:cusum", "CUSUM view of phase boundaries and threshold sensitivity", "measured")
def cusum(c: Ctx):
    fig, axes = plt.subplots(2, 2, figsize=(10, 5), sharex="col")
    for col, (name, t) in enumerate((("synthetic", synthetic_trace(768, 300, c.a.seed)), ("recorded", pick(c)))):
        r = run_aepd(t, c.cfg)
        axes[0, col].plot(t.entropy, color="0.7", lw=0.7)
        axes[0, col].plot(r["feats"][:, 0], "k")
        axes[0, col].set(title=f"{name}: {t.source}", ylabel="E_t")
        axes[1, col].plot(r["feats"][:, 2], "C3")
        axes[1, col].axhline(c.cfg.aepd_kappa, color="k", ls="--")
        axes[1, col].set(xlabel="decode step", ylabel="CUSUM score")
        for f in r["fires"]:
            for ax in axes[:, col]:
                ax.axvline(f, color="C3", ls=":")
    c.fig(fig, "cusum")
    rows = []
    for rise in (False, True):
        for k, d in ((0.15, 0.02), (0.08, 0.01), (0.05, 0.01), (0.03, 0.005), (0.02, 0.002)):
            cfg = MemFlowConfig(aepd_kappa=k, aepd_delta0=d, aepd_fire_on_rise=rise)
            n = [len(run_aepd(t, cfg)["fires"]) for t in c.traces]
            rows.append({"two_sided": rise, "kappa": k, "delta0": d, "mean_fires": np.mean(n),
                         "pct_any": 100 * np.mean(np.array(n) > 0)})
    return {"sensitivity": c.table("sensitivity", rows)}


@task("fig:tier-residency", "Tier residency over time", "replay")
def tier_residency(c: Ctx):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    out = {}
    for ax, (name, t) in zip(axes, (("recorded", pick(c)), ("synthetic", synthetic_trace(768, 300, c.a.seed)))):
        r = c.run(t)
        x = np.arange(t.gen_len)
        ax.stackplot(x, r.tier_bytes.T / 1e6, labels=["HBM", "DRAM", "NVMe"])
        for f in run_aepd(t, c.cfg)["fires"]:
            ax.axvline(f, color="k", ls="--")
        ax.set(title=f"{name}: {t.source}", xlabel="decode step", ylabel="MB (8B geometry)")
        ax.legend(fontsize=8)
        np.savetxt(c.dir / f"{name}_tiers.csv", np.c_[x, r.tiers, r.tier_bytes], delimiter=",",
                   header="step,hbm_tok,cpu_tok,nvme_tok,hbm_B,cpu_B,nvme_B", comments="")
        out[name] = {"mean_tokens": r.tiers.mean(0), "promoted": r.promoted, "prefetch_hits": r.hits}
    c.fig(fig, "tier_residency")
    return out


@task("fig:policy_compare", "Retention policies at matched budget", "replay")
def policy_compare(c: Ctx):
    import copy
    rows = []
    for f in (0.2, 0.3, 0.45, 0.6, 0.8):
        cfg = copy.deepcopy(c.cfg)
        cfg.m_max_fullkv_frac = f
        acc = defaultdict(list)
        for t in c.test:
            r = c.run(t, cfg)
            k = int(round(r.hbm.mean()))
            acc["memflow"].append(r.coverage.mean())
            for b in ("h2o", "streaming"):
                acc[b].append(replay_baseline(t, b, k).coverage.mean())
            acc["oracle"].append(replay_baseline(t, "topk", r.hbm).coverage.mean())
            acc["_f"].append(r.hbm.mean() / full_len(t).mean())
        rows.append({"m_max_frac": f, "hbm_frac": np.mean(acc.pop("_f")), **{k: np.mean(v) for k, v in acc.items()}})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    names = ["streaming", "h2o", "memflow", "oracle"]
    d = rows[2]
    a1.bar(names, [d[n] for n in names], color=["C2", "C1", "C0", "C3"])
    a1.set(ylabel="attention hit rate", title="Matched mean budget (M_max=0.45)")
    for n, col in zip(names, ["C2", "C1", "C0", "C3"]):
        a2.plot([r["hbm_frac"] for r in rows], [r[n] for r in rows], "o-", color=col, label=n)
    a2.set(xlabel="mean HBM fraction", ylabel="attention hit rate", title="Hit rate vs footprint")
    a2.legend()
    c.fig(fig, "policy_compare")
    return {"rows": c.table("policies", rows)}
