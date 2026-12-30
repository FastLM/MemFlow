"""Task registry, run context and shared analysis helpers."""

from __future__ import annotations

import csv
import json
import logging
import math
import random
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch

from memflow.config import MemFlowConfig, PrefetchPredictor
from memflow.eval.replay import (Trace, load_traces, replay_baseline,
                                 replay_memflow, run_aepd, train_predictor)
from memflow.profiling.roofline import HARDWARE
from memflow.tiers import bytes_per_token_kv

GEOM = (32, 8, 128)  # LLaMA-3-8B
BPT = bytes_per_token_kv(*GEOM)
WEIGHTS = 16e9

SCALES = {
    "small": dict(P=768, G=256, per_task=4, n_eval=4, eval_P=1024, eval_G=24, sum_G=48,
                  niah=[1024, 2048], n_niah=[8, 6], lens=[512, 1024, 2048, 4096], reps=2,
                  mm_lens=[128, 256, 512, 768], steps=8),
    "full": dict(P=2048, G=1024, per_task=50, n_eval=50, eval_P=8192, eval_G=64, sum_G=256,
                 niah=[4096, 8192, 16384], n_niah=[50, 50, 50],
                 lens=[4096, 8192, 16384, 32768], reps=12, mm_lens=[256, 512, 1024, 4096, 8192], steps=32),
}
TASK_FAMILIES = ["narrativeqa", "lcc", "multi_news", "hotpotqa"]


class Blocked(Exception):
    """Task cannot run in this environment."""


@dataclass
class Task:
    id: int
    name: str
    ref: str
    title: str
    evidence: str
    fn: Callable


TASKS: List[Task] = []


def task(ref: str, title: str, evidence: str):
    def deco(fn):
        TASKS.append(Task(len(TASKS), fn.__name__, ref, title, evidence, fn))
        return fn
    return deco


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


class Ctx:
    def __init__(self, args, run_dir: Path):
        self.a, self.run_dir = args, run_dir
        self.s = SCALES[args.scale]
        self.cfg = MemFlowConfig(aepd_kappa=args.kappa, aepd_delta0=args.delta0)
        self.trace_dir = Path(args.traces) if args.traces else run_dir / "traces"
        self.log = logging.getLogger("memflow.exp")
        self.dir = run_dir
        self._models = {}

    # -- outputs --
    def table(self, name, rows: List[dict]):
        rows = clean(rows)
        if not rows:
            return rows
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(self.dir / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
        self.log.info("table %s.csv (%d rows)", name, len(rows))
        for r in rows[:40]:
            self.log.info("  %s", json.dumps(r, ensure_ascii=False))
        return rows

    def jsonl(self, name, row):
        with open(self.dir / f"{name}.jsonl", "a") as f:
            f.write(json.dumps(clean(row), ensure_ascii=False) + "\n")

    def fig(self, fig, name, note=""):
        import matplotlib.pyplot as plt
        fig.text(0.99, 0.005, note or self.model_name, ha="right", va="bottom", fontsize=7, color="gray")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(self.dir / f"{name}.png", dpi=130)
        plt.close(fig)
        self.log.info("figure %s.png", name)

    # -- models / data --
    @property
    def model_name(self):
        return Path(self.a.model).name

    def model(self, path=None, attn="eager"):
        from experiments.lm import load_model
        key = (path or self.a.model, attn)
        if key not in self._models:
            self._models.clear()
            self.log.info("loading %s on %s (%s)", key[0], self.a.device, attn)
            self._models[key] = load_model(key[0], self.a.device, attn)
        return self._models[key]

    def release(self):
        self._models.clear()
        if self.a.device == "mps":
            torch.mps.empty_cache()

    def records(self, task, n, skip=0):
        f = Path(self.a.data) / f"{task}.jsonl"
        if not f.exists():
            raise Blocked(f"missing dataset {f}")
        out = []
        with open(f, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i >= skip:
                    out.append(json.loads(line))
                if len(out) >= n:
                    break
        return out

    # -- traces --
    @cached_property
    def traces(self) -> List[Trace]:
        if not list(self.trace_dir.glob("*.npz")):
            raise Blocked(f"no traces in {self.trace_dir}; run task 1 first")
        return load_traces(self.trace_dir)

    @cached_property
    def split(self):
        return self.traces[0::2], self.traces[1::2]

    @property
    def test(self):
        return self.split[1]

    def predictor(self, kind=PrefetchPredictor.LSTM_LITE):
        key = PrefetchPredictor(kind).value
        cache = self.__dict__.setdefault("_preds", {})
        if key not in cache:
            cache[key] = train_predictor(kind, self.split[0], self.cfg, seed=self.a.seed)
        return cache[key]

    def run(self, tr, cfg=None, **kw):
        cfg = cfg or self.cfg
        pred = self.predictor(cfg.ppm_predictor) if cfg.ppm_enabled else None
        return replay_memflow(tr, cfg, geom=kw.pop("geom", GEOM), predictor=pred, **kw)


def save_trace(path: Path, tr: Trace):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, entropy=tr.entropy, attn=tr.attn.astype(np.float16), prefill=tr.prefill,
                        meta=json.dumps({**tr.meta, "source": tr.source, "prompt_len": tr.prompt_len}))


def mean(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if len(x) else None


def median(x):
    return float(np.median(x)) if len(x) else None


def full_len(tr, G=None):
    return tr.prompt_len + np.arange(G or tr.gen_len) + 1


# -- reference boundaries --
def hit_profile(tr: Trace, frac=0.3):
    """HR_t of the top-k tokens by cumulative past attention."""
    cum = tr.prefill.astype(np.float64) * 20
    cum = np.concatenate([cum, np.zeros(tr.gen_len)])
    k = int(frac * (tr.prompt_len + tr.gen_len))
    hr = np.zeros(tr.gen_len)
    for i in range(tr.gen_len):
        a = tr.row(i)
        top = np.argpartition(-cum[: len(a) - 1], k)[:k]
        hr[i] = a[top].sum() + a[-1]
        cum[: len(a)] += a
    return hr


def reference_boundaries(tr: Trace, beta=0.9, thr=0.05):
    """Post-hoc boundaries: CUSUM on ΔHR_t, validated by a drop of the next
    32-step mean entropy of at least 0.08 (t1) / 0.12 (t2)."""
    hr = hit_profile(tr, 0.3)
    ema = np.zeros(tr.gen_len)
    e = tr.entropy[0]
    for i, x in enumerate(tr.entropy):
        e = beta * e + (1 - beta) * x
        ema[i] = e
    out, s, start = [], 0.0, 8
    for i in range(start, tr.gen_len - 8):
        if i < start:
            continue
        s = max(0.0, s + abs(hr[i] - hr[i - 1]) - 0.01)
        if s > thr:
            need = (0.08, 0.12)[len(out)]
            before = ema[max(0, i - 32) : i].mean()
            after = ema[i : i + 32].mean()
            if before - after >= need:
                out.append(i)
                start = i + 32
                if len(out) == 2:
                    break
            s = 0.0
    return out


def pred_onsets(prob, r, thr=0.5):
    """First step in each phase segment where the predictor fires."""
    res = {}
    for ph in (1, 2):
        idx = np.nonzero((r["phase"] == ph) & (prob >= thr))[0]
        if len(idx):
            res[ph - 1] = int(idx[0])
    return res


# -- analytic serving model --
def serve(frac, *, S=65536, B=8, hw="A100", bpt=BPT, weights=WEIGHTS, gpus=1, stall_ms=0.0, read_frac=None):
    """Roofline decode model: step time = bytes / bandwidth + stall."""
    p = HARDWARE[hw]
    kv = S * bpt * frac
    usable = (p.hbm_gb * 1e9 * 0.9 * gpus - weights)
    b = int(min(B, max(usable, 0) // max(kv, 1)))
    if b < 1:
        return None
    read = S * bpt * (frac if read_frac is None else read_frac)
    step = (weights + b * read) / (p.hbm_tb_s * 1e12 * gpus) + stall_ms / 1e3
    return {"batch": b, "step_ms": step * 1e3, "tok_s": b / step, "kv_gb": kv * b / 1e9}


def residency(c: Ctx, cfg=None, G=128, traces=None):
    traces = traces or c.test
    runs = [c.run(t, cfg, gen_len=min(G, t.gen_len)) for t in traces]
    T = [t.prompt_len + len(r.hbm) for r, t in zip(runs, traces)]
    return {
        "mean": np.mean([r.hbm.mean() / n for r, n in zip(runs, T)]),
        "peak": np.mean([r.hbm.max() / n for r, n in zip(runs, T)]),
        "cov": np.mean([r.coverage.mean() for r in runs]),
        "stall": np.mean([r.stall_ms.mean() * 65536 / n for r, n in zip(runs, T)]),
        "p95": float(np.percentile(np.concatenate([r.stall_ms * 65536 / n for r, n in zip(runs, T)]), 95)),
        "pcie": np.mean([r.pcie_bytes / len(r.hbm) * 65536 / n for r, n in zip(runs, T)]),
        "nvme": np.mean([r.nvme_bytes / len(r.hbm) * 65536 / n for r, n in zip(runs, T)]),
        "runs": runs,
    }


def replay_extra(tr: Trace, kind: str, k: int, G=None):
    """Open-loop replay of SnapKV / Quest approximations."""
    from experiments.lm import Online
    from memflow.eval.replay import Replay
    G = G or tr.gen_len
    pol = Online(kind, tr.prompt_len, tr.gen_len, tr.prefill, MemFlowConfig(),
                 frac=(k + 0.5) / (tr.prompt_len + tr.gen_len))
    cov, hbm = np.zeros(G), np.zeros(G)
    for i in range(G):
        a = tr.row(i)
        cov[i] = a[:-1][pol.mask].sum() + a[-1]
        pol.mask = pol.select(a, 0.0, len(a))
        hbm[i] = pol.mask.sum()
    return Replay(cov, hbm, np.zeros(G))


def baseline(tr, kind, k, G=None):
    if kind in ("snapkv", "quest"):
        return replay_extra(tr, kind, k, G)
    return replay_baseline(tr, kind, k, gen_len=G)


# -- prompts --
PROMPTS = {
    "qasper": "Read the article and answer the question briefly.\n\nArticle: {c}\n\nQuestion: {q}\nAnswer:",
    "hotpotqa": "Answer the question based on the passages. Only give the answer.\n\n{c}\n\nQuestion: {q}\nAnswer:",
    "multifieldqa_en": "Read the text and answer briefly.\n\n{c}\n\nQuestion: {q}\nAnswer:",
    "triviaqa": "Answer the question based on the given passage. Only give the answer.\n\n{c}\n\n{q}",
    "gov_report": "You are given a report. Write a one-page summary of the report.\n\nReport:\n{c}\n\nSummary:",
    "qmsum": "You are given a meeting transcript and a query. Answer the query.\n\nTranscript:\n{c}\n\nQuery: {q}\nAnswer:",
    "multi_news": "You are given several news passages. Write a one-page summary.\n\nNews:\n{c}\n\nSummary:",
}


def build_prompt(tok, task, rec, P, device):
    tpl = PROMPTS[task]
    q = tok.decode(tok(rec["input"], add_special_tokens=False).input_ids[-P // 4 :]) if rec["input"] else ""
    fixed = len(tok(tpl.format(c="", q=q)).input_ids)
    ids = tok(rec["context"][: P * 12], add_special_tokens=False).input_ids
    room = max(64, P - fixed)
    if len(ids) > room:  # LongBench-style middle truncation
        ids = ids[: room // 2] + ids[-room // 2 :]
    return tok(tpl.format(c=tok.decode(ids), q=q), return_tensors="pt").input_ids.to(device)


def niah_prompt(tok, P, rng: random.Random, device):
    """RULER-style multi-key needle retrieval."""
    noise = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    words = ["amber-falcon", "quiet-harbor", "lunar-meadow", "rapid-cedar", "velvet-canyon", "silver-orchid"]
    rng.shuffle(words)
    keys = words[:4]
    vals = [str(rng.randint(1000000, 9999999)) for _ in keys]
    per = len(tok(noise).input_ids)
    n = max(8, (P - 120) // per)
    parts = [noise] * n
    for pos, k, v in zip(rng.sample(range(n), 4), keys, vals):
        parts[pos] = f"One of the special magic numbers for {k} is: {v}. " + parts[pos]
    text = ("Some special magic numbers are hidden within the following text. Make sure to memorize it.\n"
            + "".join(parts) + f"\nWhat is the special magic number for {keys[0]} mentioned in the provided text? "
            f"The special magic number for {keys[0]} mentioned in the provided text is")
    return tok(text, return_tensors="pt").input_ids.to(device), vals[0]
