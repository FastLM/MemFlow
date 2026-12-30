"""Tasks: closed-loop accuracy, detection, ablations, systems."""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments import lm
from experiments.core import (BPT, Blocked, Ctx, baseline, build_prompt, mean,
                              median, niah_prompt, pred_onsets, reference_boundaries, residency, serve, task)
from experiments.tasks_analysis import groups, record_set
from memflow.config import PrefetchPredictor
from memflow.energy.accounting import EnergyConstants, account_request
from memflow.eval.metrics import rouge_l, token_f1
from memflow.eval.replay import f1_score, load_traces, predict_series, replay_baseline, run_aepd
from memflow.gpu import GpuMemFlowController
from memflow.phase import AttentionEntropyPhaseDetector
from memflow.prefetch import ProactivePrefetchManager
from memflow.profiling.roofline import HARDWARE
from memflow.tiers import bytes_per_token_kv

METHODS = ["full", "streaming", "h2o", "snapkv", "quest", "kivi", "memflow", "memflow_iso"]
QA = ["qasper", "hotpotqa", "multifieldqa_en", "triviaqa"]
SUMM = ["gov_report", "qmsum", "multi_news"]
NOTE = "analytic roofline model, LLaMA-3-8B geometry; residency from replay"


def refs(c, tr):
    cache = c.__dict__.setdefault("_refs", {})
    if id(tr) not in cache:
        cache[id(tr)] = reference_boundaries(tr)
    return cache[id(tr)]


def phase_row(name, ts, fires):
    t1 = [f[0] for f in fires if len(f) > 0]
    t2 = [f[1] for f in fires if len(f) > 1]
    return {"group": name, "n": len(ts), "median_t1": median(t1), "median_t2": median(t2),
            "pct_II_by_128": 100 * sum(x < 128 for x in t1) / len(ts),
            "pct_III_by_128": 100 * sum(x < 128 for x in t2) / len(ts)}


@task("tab:phase-g128", "Phase-boundary statistics at G=128", "measured")
def phase_stats(c: Ctx):
    rows = []
    for n, ts in [("all", c.traces)] + sorted(groups(c.traces).items()):
        rows.append({"basis": "reference", **phase_row(n, ts, [refs(c, t) for t in ts])})
        rows.append({"basis": "aepd", **phase_row(n, ts, [run_aepd(t, c.cfg)["fires"] for t in ts])})
    return {"rows": c.table("phase_stats", rows)}


# -- closed-loop accuracy --
def _decode(tok, toks):
    eos = tok.eos_token_id
    if eos in toks:
        toks = toks[: toks.index(eos)]
    return tok.decode(toks, skip_special_tokens=True).strip()


def _cached_eval(c, bench, items, methods, G, model_path=None):
    """items: iterable of (key, ids_fn, score_fn). Results persist per example."""
    path = c.run_dir / "cache" / f"{bench}.jsonl"
    path.parent.mkdir(exist_ok=True)
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done[r["key"]] = r
    tok, model = c.model(model_path)
    out = []
    for key, group, make in items:
        if key not in done:
            ids, score = make(tok)
            t0 = time.time()
            res = lm.generate(model, ids, methods, G, c.cfg)
            row = {"key": key, "group": group, "prompt_len": ids.shape[1], "methods": {}}
            for m, r in res.items():
                text = _decode(tok, r["tokens"])
                row["methods"][m] = {"score": 100 * score(text), "text": text, "peak_hbm": r["peak_hbm"],
                                     "mean_hbm": r["mean_hbm"], "transitions": r["transitions"]}
            with open(path, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            done[key] = row
            c.log.info("%s %s (%.1fs) %s", bench, key, time.time() - t0,
                       " ".join(f"{m}={v['score']:.0f}" for m, v in row["methods"].items()))
        out.append(done[key])
    return out


def lb_items(c, tasks, n, P, kind):
    for t in tasks:
        for i, rec in enumerate(c.records(t, n, skip=100)):  # disjoint from traces
            def make(tok, t=t, rec=rec):
                ids = build_prompt(tok, t, rec, P, c.a.device)
                if kind == "qa":
                    return ids, lambda s: max(token_f1(s.split("\n")[0], a) for a in rec["answers"])
                return ids, lambda s: max(rouge_l(s, a) for a in rec["answers"])
            yield f"{t}-{i}", t, make


def niah_items(c, lens, ns):
    for P, n in zip(lens, ns):
        for i in range(n):
            def make(tok, P=P, i=i):
                ids, ans = niah_prompt(tok, P, random.Random(c.a.seed * 1000 + P + i), c.a.device)
                return ids, lambda s: float(ans in s)
            yield f"niah{P}-{i}", f"niah-{P}", make


def agg(rows, methods=METHODS):
    gs = sorted({r["group"] for r in rows})
    tab = []
    for m in methods:
        row = {"method": m}
        for g in gs:
            row[g] = np.mean([r["methods"][m]["score"] for r in rows if r["group"] == g])
        row["avg"] = np.mean([row[g] for g in gs])
        row["peak_frac"] = np.mean([r["methods"][m]["peak_hbm"] / r["methods"]["full"]["peak_hbm"] for r in rows])
        tab.append(row)
    return tab


def lb(c):
    return _cached_eval(c, "longbench", lb_items(c, QA, c.s["n_eval"], c.s["eval_P"], "qa"), METHODS, c.s["eval_G"])


def niah(c):
    return _cached_eval(c, "niah", niah_items(c, c.s["niah"], c.s["n_niah"]), METHODS, 12)


def summ(c):
    return _cached_eval(c, "summ", lb_items(c, SUMM, c.s["n_eval"], c.s["eval_P"], "sum"), METHODS, c.s["sum_G"])


def bar(c, tab, name, title):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar([r["method"] for r in tab], [r["avg"] for r in tab])
    ax.set(ylabel="score", title=title)
    plt.setp(ax.get_xticklabels(), rotation=25)
    c.fig(fig, name)


def _acc(c, rows, name, title):
    tab = c.table(name, agg(rows, METHODS[:-1]))
    bar(c, tab, name, title)
    return {"n": len(rows), "table": tab,
            "memflow_transitions": sum(r["methods"]["memflow"]["transitions"] for r in rows),
            "note": "mask-emulated eviction; SnapKV/Quest/KIVI are simplified reimplementations"}


@task("tab:accuracy", "LongBench QA accuracy (closed loop)", "measured")
def acc_longbench(c: Ctx):
    return _acc(c, lb(c), "longbench", f"LongBench F1, S={c.s['eval_P']}")


@task("tab:accuracy", "RULER-style multi-key retrieval accuracy", "measured")
def acc_retrieval(c: Ctx):
    return _acc(c, niah(c), "retrieval", "Multi-key needle retrieval")


@task("tab:scrolls", "Summarization ROUGE-L (LongBench splits)", "measured")
def acc_summarization(c: Ctx):
    return _acc(c, summ(c), "summarization", "Summarization ROUGE-L")


@task("tab:iso-peak", "Iso-peak-HBM accuracy", "measured")
def iso_peak(c: Ctx):
    ms = ["full", "h2o", "snapkv", "memflow", "memflow_iso"]
    a, b = agg(lb(c), ms), agg(niah(c), ms)
    rows = [{"method": x["method"], "peak_frac": x["peak_frac"], "longbench": x["avg"],
             **{k: v for k, v in y.items() if k.startswith("niah")}} for x, y in zip(a, b)]
    return {"table": c.table("iso_peak", rows)}


# -- systems --
@task("fig:throughput_scaling", "Footprint, throughput and scaling vs context", "measured+modeled")
def scaling(c: Ctx):
    _, model = c.model(attn="sdpa")
    bpt = bytes_per_token_kv(*lm.geometry(model))
    res = residency(c)
    fr = {"full": 1.0, "h2o": 0.3, "snapkv": 0.3, "memflow": res["mean"]}
    peak = {"full": 1.0, "h2o": 0.3, "snapkv": 0.3, "memflow": res["peak"]}
    lm.time_decode(model, 128, 1, 3, c.a.device)
    rows = []
    for S in c.s["lens"]:
        pre = median([lm.time_decode(model, S, 1, 1, c.a.device)[0] for _ in range(c.s["reps"])])
        for m, f in fr.items():
            # Decode over a cache holding the method's resident token count.
            n = max(16, int(S * f))
            steps = [lm.time_decode(model, n, 1, c.s["steps"], c.a.device)[1] for _ in range(c.s["reps"])]
            st = float(np.median(steps))
            rows.append({"S": S, "method": m, "resident_tokens": n, "peak_kv_mb": S * peak[m] * bpt / 1e6,
                         "step_ms": st * 1e3, "decode_tok_s": 1 / st, "e2e_tok_s": 128 / (pre + 128 * st)})
    c.table("measured", rows)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    slopes = {}
    for m in fr:
        r = [x for x in rows if x["method"] == m]
        S = [x["S"] for x in r]
        ax[0].plot(S, [x["peak_kv_mb"] for x in r], "o-", label=m)
        ax[1].plot(S, [x["e2e_tok_s"] for x in r], "o-", label=m)
        ax[2].plot(S, [x["step_ms"] for x in r], "o-", label=m)
        slopes[m] = np.polyfit(np.log(S), np.log([x["peak_kv_mb"] for x in r]), 1)[0]
    for a, t in zip(ax, ["peak KV (MB)", "e2e tok/s", "decode ms/step"]):
        a.set(xscale="log", yscale="log", xlabel="S", title=t)
    ax[0].legend()
    c.fig(fig, "scaling", f"{c.model_name} on {c.a.device}; fixed residency fraction from replay")
    mod = []
    for S in (4096, 8192, 16384, 32768, 65536, 131072):
        for m, f in fr.items():
            s = serve(f, S=S, gpus=2, stall_ms=res["stall"] if m == "memflow" else 0)
            mod.append({"S": S, "method": m, "peak_kv_gb_per_gpu": S * peak[m] * 8 * BPT / 2 / 1e9,
                        "tok_s": s and s["tok_s"], "step_ms": s and s["step_ms"]})
    c.table("modeled_2xA100", mod)
    return {"measured": rows, "footprint_slope": slopes, "modeled_2xA100": mod,
            "note": "residency fractions are held fixed across S, so slopes are ~1 by construction"}


def _time(fn, n=200):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1e3


def detector_eval(c, pred, traces):
    W, thr = c.cfg.ppm_horizon, c.cfg.ppm_transition_threshold
    P, Y, seg = [], [], {0: ([], []), 1: ([], [])}
    mae = {0: [], 1: []}
    for t in traces:
        r = run_aepd(t, c.cfg)
        ref = refs(c, t)
        prob = predict_series(pred, t, r) >= thr
        y = ProactivePrefetchManager.build_labels(ref, t.gen_len, W) > 0.5
        P.append(prob)
        Y.append(y)
        cut = ref[0] if ref else t.gen_len
        for k, sl in ((0, slice(0, cut)), (1, slice(cut, None))):
            seg[k][0].append(prob[sl])
            seg[k][1].append(y[sl])
        on = pred_onsets(prob.astype(float), r, thr)
        for k, b in enumerate(ref):
            if k in on:
                mae[k].append(abs(on[k] + W - b))
    return {"all": f1_score(np.concatenate(P), np.concatenate(Y)),
            **{k: f1_score(np.concatenate(seg[k][0]), np.concatenate(seg[k][1])) for k in seg},
            "mae": {k: mean(v) for k, v in mae.items()}}


@task("tab:detector", "Phase-detection accuracy and controller overhead", "measured")
def detector(c: Ctx):
    errs, nref, nfire = [], 0, 0
    for t in c.test:
        ref, f = refs(c, t), run_aepd(t, c.cfg)["fires"]
        nref += len(ref)
        nfire += len(f)
        errs += [abs(a - b) for a, b in zip(f, ref)]
    d = detector_eval(c, c.predictor(), c.test)
    det = AttentionEntropyPhaseDetector(c.cfg)
    t = c.test[0]
    r = run_aepd(t, c.cfg)
    pred = c.predictor()
    predict_series(pred, t, r)
    over = []
    for n in (1024, 8192, 65536):
        ctrl = GpuMemFlowController(c.cfg.ablation("no_ppm"), device="cpu", keep_traces=False)
        ctrl.on_prefill(n, gen_len_hint=8)
        a = torch.softmax(torch.randn(n), 0)
        ctrl.on_decode_step(n, a, entropy=0.5)
        over.append({"context": n, "pcrp_ms": _time(lambda: ctrl.on_decode_step(n, a, entropy=0.5), 20)})
    c.table("overhead", over)
    aepd_ms = _time(lambda: det.update(0.5, 100), 2000)
    ppm_ms = _time(pred.probability, 100)
    rows = [{"component": "AEPD", "mae": mean(errs), "overhead_ms": aepd_ms},
            {"component": "PPM I->II", "mae": d["mae"][0], "precision": d[0][0], "recall": d[0][1], "overhead_ms": ppm_ms},
            {"component": "PPM II->III", "mae": d["mae"][1], "precision": d[1][0], "recall": d[1][1]},
            {"component": "PCRP@8K", "overhead_ms": over[1]["pcrp_ms"]},
            {"component": "total@8K", "overhead_ms": aepd_ms + ppm_ms + over[1]["pcrp_ms"]}]
    return {"n_reference_boundaries": nref, "n_aepd_fires": nfire, "table": c.table("detector", rows)}


def _phases(ref, G):
    p = np.ones(G, int)
    for b in ref:
        p[b:] += 1
    return p


def _lat(res):
    s = serve(res["mean"], stall_ms=res["stall"])
    base = serve(res["mean"])["step_ms"]
    return s["tok_s"], base + res["p95"]


@task("fig:ablation", "Component ablation", "replay+modeled")
def ablation(c: Ctx):
    rows = []
    for v in ("full", "no_aepd", "no_aging", "no_ppm", "fixed_w", "no_phase3", "oracle"):
        res = residency(c, c.cfg.ablation(v), G=256)
        tok_s, p95 = _lat(res)
        rows.append({"variant": v, "coverage": res["cov"], "hbm_reduction": 1 - res["mean"], "tok_s": tok_s,
                     "p95_ms": p95, "stall_ms": res["stall"], "pcie_mb_per_tok": res["pcie"] / 1e6})
    runs = [c.run(t, phases=_phases(refs(c, t), t.gen_len)) for t in c.test]
    T = [t.prompt_len + t.gen_len for t in c.test]
    res = {"mean": np.mean([r.hbm.mean() / n for r, n in zip(runs, T)]),
           "stall": np.mean([r.stall_ms.mean() * 65536 / n for r, n in zip(runs, T)]),
           "p95": np.percentile(np.concatenate([r.stall_ms * 65536 / n for r, n in zip(runs, T)]), 95)}
    tok_s, p95 = _lat(res)
    rows.append({"variant": "oracle_phase", "coverage": np.mean([r.coverage.mean() for r in runs]),
                 "hbm_reduction": 1 - res["mean"], "tok_s": tok_s, "p95_ms": p95, "stall_ms": res["stall"],
                 "pcie_mb_per_tok": np.mean([r.pcie_bytes / len(r.hbm) * 65536 / n for r, n in zip(runs, T)]) / 1e6})
    keys = [("tok_s", 1), ("hbm_reduction", 1), ("coverage", 1), ("p95_ms", -1), ("pcie_mb_per_tok", -1)]
    M = np.array([[r[k] * s for k, s in keys] for r in rows])
    M = (M - M.min(0)) / np.maximum(np.ptp(M, 0), 1e-12)
    fig, ax = plt.subplots(figsize=(8, 4))
    for r, m in zip(rows, M):
        ax.plot(m, "o-", lw=3 if r["variant"] == "full" else 1, label=r["variant"])
    ax.set_xticks(range(len(keys)), [k for k, _ in keys])
    ax.set(ylabel="normalized (higher is better)", title="Ablation")
    ax.legend(fontsize=7)
    c.fig(fig, "ablation", NOTE)
    return {"table": c.table("ablation", rows)}


@task("tab:crossmodel", "Cross-model generalization with fixed hyperparameters", "measured+modeled")
def cross_model(c: Ctx):
    if not c.a.extra_models:
        raise Blocked("pass --extra-models")
    rows = []
    for mp in [c.a.model] + c.a.extra_models:
        name = Path(mp).name
        if mp == c.a.model:
            ts = c.test
        else:
            d = c.run_dir / "traces_x" / name
            record_set(c, d, mp, ["lcc", "hotpotqa"], 1, min(512, c.s["P"]), 128)
            ts = load_traces(d)
        ms = ["full", "h2o", "memflow"]
        ev = _cached_eval(c, f"x_{name}", niah_items(c, [768], [4]), ms, 12, mp)
        ev2 = _cached_eval(c, f"xqa_{name}", lb_items(c, ["triviaqa"], 3, 768, "qa"), ms, 16, mp)
        cfg = c.cfg.ablation("no_ppm")
        runs = [c.run(t, cfg, gen_len=128) for t in ts]
        T = [t.prompt_len + len(r.hbm) for r, t in zip(runs, ts)]
        f = np.mean([r.hbm.mean() / n for r, n in zip(runs, T)])
        sc = lambda e, m: np.mean([r["methods"][m]["score"] for r in e])  # noqa: E731
        rows.append({"model": name, "lb_delta": sc(ev2, "memflow") - sc(ev2, "full"),
                     "niah_delta": sc(ev, "memflow") - sc(ev, "full"),
                     "mean_fires": np.mean([len(run_aepd(t, c.cfg)["fires"]) for t in ts]),
                     "coverage": np.mean([r.coverage.mean() for r in runs]),
                     "kv_reduction_peak": 1 - np.mean([r.hbm.max() / n for r, n in zip(runs, T)]),
                     "modeled_gain_vs_h2o": serve(f)["tok_s"] / serve(0.3)["tok_s"]})
    return {"table": c.table("cross_model", rows)}


@task("fig:throughput_multimodel", "Decode throughput vs length across model families", "measured")
def multimodel(c: Ctx):
    rows = []
    for mp in [c.a.model] + (c.a.extra_models or []):
        _, model = c.model(mp, "sdpa")
        lim = model.config.max_position_embeddings
        lm.time_decode(model, 64, 1, 2, c.a.device)
        for B in (1, 8):
            for S in c.s["mm_lens"]:
                if S + c.s["steps"] + 4 > lim:
                    continue
                _, st = lm.time_decode(model, S, B, c.s["steps"], c.a.device)
                rows.append({"model": Path(mp).name, "B": B, "S": S, "tok_s": B / st})
                c.log.info("%s", rows[-1])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, B in zip(ax, (1, 8)):
        for m in dict.fromkeys(r["model"] for r in rows):
            r = [x for x in rows if x["model"] == m and x["B"] == B]
            a.plot([x["S"] for x in r], [x["tok_s"] for x in r], "o-", label=m)
        a.set(xscale="log", yscale="log", xlabel="S", ylabel="tok/s", title=f"B={B}")
    ax[0].legend(fontsize=8)
    c.fig(fig, "multimodel", f"measured on {c.a.device}")
    return {"table": c.table("multimodel", rows)}


@task("tab:hardware", "Hardware generality (A100/H100/B200/4090)", "modeled")
def hardware(c: Ctx):
    res = residency(c)
    rows = []
    for hw, p in HARDWARE.items():
        m, h, f = serve(res["mean"], hw=hw, stall_ms=res["stall"]), serve(0.3, hw=hw), serve(1.0, hw=hw)
        rows.append({"gpu": hw, "hbm_gb": p.hbm_gb, "tb_s": p.hbm_tb_s, "full_fits": f is not None,
                     "memflow_tok_s": m and m["tok_s"], "h2o_tok_s": h and h["tok_s"],
                     "gain": m and h and m["tok_s"] / h["tok_s"], "kv_reduction_peak": 1 - res["peak"]})
    return {"table": c.table("hardware", rows), "status_note": "no GPU measurement on this host; " + NOTE}


def cluster(c):
    if "_cluster" in c.__dict__:
        return c._cluster
    S = 65536
    spec = {"full": (1.0, 1.0, 1.0, 0, 0, 0, 0), "streaming": (2052 / S, 2052 / S, None, 0, 0, 0, 0),
            "h2o": (0.3, 0.3, None, 0, 0, 0, 0), "snapkv": (0.3, 0.3, None, 0, 0, 0, 0),
            "quest": (1.0, 0.3, None, 0, 0, 0, 0), "kivi": (0.125, 0.125, None, 0, 0, 0, 0)}
    for m in ("streaming", "h2o", "snapkv", "quest"):
        cov = np.mean([baseline(t, m, int(0.3 * (t.prompt_len + 128)), 128).coverage.mean() for t in c.test])
        spec[m] = spec[m][:2] + (cov,) + spec[m][3:]
    for m, v in (("memflow", "full"), ("no_ppm", "no_ppm"), ("hbm_only_pcrp", "no_aging")):
        r = residency(c, c.cfg.ablation(v))
        spec[m] = (r["mean"], r["mean"], r["cov"], r["stall"], r["p95"], r["pcie"], r["nvme"])
    out = {}
    for m, (f, rf, cov, st, p95, pcie, nvme) in spec.items():
        s = serve(f, S=S, stall_ms=st, read_frac=rf)
        sec = 1 / s["tok_s"]
        e = account_request(method=m, gen_tokens=1, gpu_energy_j=400 * sec, dram_bytes=pcie + nvme,
                            pcie_bytes=pcie, nvme_bytes=nvme, gpu_seconds=sec)
        out[m] = {**e.to_dict(), "node_tok_s": 8 * s["tok_s"], "gpu_s": sec, "nvme_b": nvme,
                  "coverage": cov, "p95_ms": serve(f, read_frac=rf)["step_ms"] + p95, "spill": pcie + nvme}
    c._cluster = out
    return out


@task("tab:cluster, fig:cluster", "Cluster energy, traffic and cost (8xA100)", "modeled")
def cluster_cost(c: Ctx):
    d = cluster(c)
    load = 0.85 * d["full"]["node_tok_s"]
    rows = []
    for m, e in d.items():
        util = min(1.0, load / e["node_tok_s"])
        rows.append({"method": m, "gpu_mj": e["gpu_mj_per_tok"], "dram_mj": e["dram_mj_per_tok"],
                     "pcie_nvme_mj": e["pcie_nvme_mj_per_tok"], "total_mj": e["total_mj_per_tok"],
                     "tok_s": e["node_tok_s"], "host_gpu_gbs": e["host_gpu_gbps"], "nvme_gbs": e["nvme_gbps"],
                     "usd_per_1m": e["usd_per_1m_tok"],
                     "node_kw_iso_load": (600 + 8 * (100 + 300 * util)) / 0.92 / 1e3})
    c.table("cluster", rows)
    names = list(d)
    fig = plt.figure(figsize=(12, 8))
    for i, (k, t) in enumerate((("total_mj", "(a) mJ/token"), ("host_gpu_gbs", "(b) host-GPU GB/s"), ("usd_per_1m", "(c) $/1M tok"))):
        ax = fig.add_subplot(2, 2, i + 1)
        ax.bar(names, [r[k] for r in rows])
        ax.set_title(t)
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    ax = fig.add_subplot(2, 2, 4, polar=True)
    axes = [("usd_per_1m_tok", -1, "cost eff."), ("spill", -1, "spill thrift"), ("node_tok_s", 1, "throughput"),
            ("coverage", 1, "coverage"), ("p95_ms", -1, "tail lat.")]
    M = np.array([[d[m]["usd_per_1m_tok" if k == "usd_per_1m" else k] * s
                   for k, s, _ in axes] for m in names if d[m]["coverage"] is not None])
    M = (M - M.min(0)) / np.maximum(np.ptp(M, 0), 1e-12)
    ang = np.linspace(0, 2 * np.pi, len(axes), endpoint=False).tolist()
    for m, v in zip([m for m in names if d[m]["coverage"] is not None], M):
        if m in ("full", "h2o", "memflow", "no_ppm"):
            ax.plot(ang + ang[:1], list(v) + [v[0]], label=m)
    ax.set_xticks(ang, [a[2] for a in axes])
    ax.set_title("(d) normalized")
    ax.legend(fontsize=7, loc="lower right")
    c.fig(fig, "cluster", NOTE)
    return {"table": rows, "assumptions": "400 W busy, 100 W idle per GPU, 600 W host, 92% PSU; no Poisson queueing"}


@task("tab:cost-sens", "NVMe price sensitivity", "modeled")
def cost_sens(c: Ctx):
    d = cluster(c)
    rows = []
    for price in (0.0, 0.08, 0.25, 0.5):
        k = EnergyConstants(nvme_usd_per_tb=price)
        row = {"usd_per_tb": price}
        for m in ("memflow", "h2o"):
            row[m] = account_request(method=m, gen_tokens=1, gpu_energy_j=0, dram_bytes=0, pcie_bytes=0,
                                     nvme_bytes=d[m]["nvme_b"], gpu_seconds=d[m]["gpu_s"], constants=k).usd_per_1m_tok
        rows.append(row)
    gap = rows[0]["h2o"] - rows[0]["memflow"]
    tb = d["memflow"]["nvme_b"] / 1e12 * 1e6
    return {"table": c.table("cost_sens", rows), "parity_usd_per_tb": gap / tb if tb > 0 and gap > 0 else None}


@task("tab:predictors", "Prefetch predictor comparison", "replay+modeled")
def predictors(c: Ctx):
    rows = []
    nref = sum(len(refs(c, t)) for t in c.test)
    nfire = sum(len(run_aepd(t, c.cfg)["fires"]) for t in c.test)
    for kind in list(PrefetchPredictor) + [None]:
        cfg = copy.deepcopy(c.cfg)
        row = {"predictor": kind.value if kind else "no_ppm"}
        if kind is None:
            cfg.ppm_enabled = False
        else:
            cfg.ppm_predictor = kind
        if kind == PrefetchPredictor.ORACLE:
            row.update(f1=1.0 if nref else None, mae_1=0.0 if nref else None, mae_2=0.0 if nref else None)
        elif kind is not None:
            pred = c.predictor(kind)
            d = detector_eval(c, pred, c.test)
            # Also score against AEPD fires, the labels used in training.
            P, Y = [], []
            t0 = time.perf_counter()
            for t in c.test:
                r = run_aepd(t, cfg)
                P.append(predict_series(pred, t, r) >= 0.5)
                Y.append(ProactivePrefetchManager.build_labels(r["fires"], t.gen_len, cfg.ppm_horizon) > 0.5)
            row.update(f1=d["all"][2], mae_1=d["mae"][0], mae_2=d["mae"][1],
                       f1_vs_aepd=f1_score(np.concatenate(P), np.concatenate(Y))[2],
                       us_per_step=(time.perf_counter() - t0) / sum(t.gen_len for t in c.test) * 1e6)
        res = residency(c, cfg, G=256)
        row["p95_ms"] = _lat(res)[1]
        row["stall_ms"] = res["stall"]
        rows.append(row)
    base = next(r["p95_ms"] for r in rows if r["predictor"] == "lstm_lite")
    for r in rows:
        r["p95_rel"] = r["p95_ms"] / base
    return {"n_reference": nref, "n_aepd_fires": nfire, "table": c.table("predictors", rows)}


@task("tab:genlen", "Generation-length sweep", "replay+modeled")
def genlen(c: Ctx):
    G = min(t.gen_len for t in c.test)
    rows = []
    for g in [x for x in (32, 64, 128, 256, 512, 1024) if x <= G]:
        r = residency(c, G=g)
        row = {"G": g, "memflow_tok_s": _lat(r)[0], "memflow_kv_red": 1 - r["mean"], "memflow_cov": r["cov"]}
        for b in ("h2o", "snapkv"):
            runs = [baseline(t, b, int(0.3 * (t.prompt_len + g)), g) for t in c.test]
            f = np.mean([x.hbm.mean() / (t.prompt_len + g) for x, t in zip(runs, c.test)])
            row.update({f"{b}_tok_s": serve(f)["tok_s"], f"{b}_kv_red": 1 - f,
                        f"{b}_cov": np.mean([x.coverage.mean() for x in runs])})
        row["gain_vs_h2o"] = row["memflow_tok_s"] / row["h2o_tok_s"]
        rows.append(row)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for m in ("memflow", "h2o", "snapkv"):
        ax[0].plot([r["G"] for r in rows], [r[f"{m}_cov"] for r in rows], "o-", label=m)
        ax[1].plot([r["G"] for r in rows], [r[f"{m}_kv_red"] for r in rows], "o-", label=m)
    ax[0].set(xscale="log", xlabel="G", title="attention coverage")
    ax[1].set(xscale="log", xlabel="G", title="mean KV reduction")
    ax[0].legend()
    c.fig(fig, "genlen")
    return {"table": c.table("genlen", rows)}


@task("tab:decode-sens", "Decoding-setting sensitivity (temperature, batch)", "measured+modeled")
def decode_sens(c: Ctx):
    rows = []
    settings = [("greedy", 0.0, [t for t in c.traces if t.source in ("lcc", "hotpotqa") and t.meta.get("idx") == 0] or c.test[:2])]
    for T in (0.7, 1.0):
        d = c.run_dir / f"traces_T{T}"
        record_set(c, d, c.a.model, ["lcc", "hotpotqa"], 1, c.s["P"], 128, temperature=T)
        settings.append((f"T={T},p=0.9", T, load_traces(d)))
    for name, T, ts in settings:
        errs = [abs(a - b) for t in ts for a, b in zip(run_aepd(t, c.cfg)["fires"], refs(c, t))]
        r = residency(c, traces=ts)
        for B in ((8, 1, 4, 16) if T == 0 else (8,)):
            m, h = serve(r["mean"], B=B, stall_ms=r["stall"]), serve(0.3, B=B)
            rows.append({"setting": name, "B": B, "mae": mean(errs), "coverage": r["cov"],
                         "memflow_tok_s": m["tok_s"], "h2o_tok_s": h["tok_s"], "gain": m["tok_s"] / h["tok_s"]})
    return {"table": c.table("decode_sens", rows), "not_run": ["beam=4"]}
