"""Open-loop replay of attention traces through retention policies.

A trace is the per-step attention of a full-KV decode, either recorded from
a model (``scripts/record_traces.py``) or synthetic. Policies are scored by
*attention coverage*: the share of step-t attention mass that falls on the
tokens the policy kept in HBM after step t-1. Coverage is a proxy, not task
accuracy.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from memflow.config import GenerationPhase, MemFlowConfig, PrefetchPredictor, QuantTier
from memflow.gpu import GpuMemFlowController
from memflow.phase import AttentionEntropyPhaseDetector
from memflow.predictors import TransitionPredictor, build_predictor
from memflow.prefetch import ProactivePrefetchManager


@dataclass
class Trace:
    entropy: np.ndarray  # [G]
    attn: Optional[np.ndarray]  # [G, P+G] or None for entropy-only traces
    prefill: Optional[np.ndarray]
    prompt_len: int
    source: str = "synthetic"
    meta: Dict = field(default_factory=dict)

    @property
    def gen_len(self) -> int:
        return len(self.entropy)

    def row(self, i: int) -> np.ndarray:
        a = self.attn[i, : self.prompt_len + i + 1].astype(np.float32)
        return a / max(float(a.sum()), 1e-12)


def load_traces(root: str | Path, limit: Optional[int] = None) -> List[Trace]:
    """Load ``*.npz`` traces. Entropy-only traces need a sidecar ``.json``."""
    files = sorted(Path(root).glob("*.npz"))
    if limit and len(files) > limit:  # spread over sources
        files = [files[i] for i in np.linspace(0, len(files) - 1, limit).astype(int)]
    out = []
    for f in files:
        z = np.load(f)
        if "entropy" not in z.files:
            continue
        side = f.with_suffix(".json")
        meta = json.loads(str(z["meta"])) if "meta" in z.files else (
            json.loads(side.read_text()) if side.exists() else {})
        out.append(Trace(
            entropy=z["entropy"].astype(np.float32),
            attn=z["attn"] if "attn" in z.files else None,
            prefill=z["prefill"] if "prefill" in z.files else None,
            prompt_len=int(meta.get("prompt_len", 2048)),
            source=meta.get("source") or meta.get("dataset") or f.stem,
            meta=meta,
        ))
    if not out:
        raise FileNotFoundError(f"no traces with an 'entropy' array in {root}")
    return out


def synthetic_trace(prompt_len: int = 768, gen_len: int = 250, seed: int = 0,
                    source: str = "synthetic") -> Trace:
    """Three-regime synthetic attention with randomized boundaries.

    Each row mixes a uniform background with sinks, a recency window and a
    few persistent hot spans. The mix shifts from diffuse to focused at two
    random boundaries, with a gradual lead-in. This encodes MemFlow's design
    assumption, so results on it are a functional check only.
    """
    rng = np.random.default_rng(seed)
    P, G = prompt_len, gen_len
    b1 = int(G * rng.uniform(0.15, 0.35))
    b2 = int(G * rng.uniform(0.5, 0.75))
    ramp = max(4, G // 12)
    # (background, sink, recency, hot) weights per regime
    mix = np.array([[0.60, 0.10, 0.10, 0.20], [0.25, 0.15, 0.20, 0.40], [0.06, 0.24, 0.55, 0.15]])
    mix = mix * rng.uniform(0.85, 1.15, mix.shape)
    width = max(4, P // 40)
    spans = rng.integers(8, P - width, size=6)
    attn = np.zeros((G, P + G), dtype=np.float32)
    ent = np.zeros(G, dtype=np.float32)
    active = 0
    for i in range(G):
        t = P + i + 1
        w1 = np.clip((i - b1 + ramp) / ramp, 0, 1)
        w2 = np.clip((i - b2 + ramp) / ramp, 0, 1)
        w = (1 - w1) * mix[0] + w1 * ((1 - w2) * mix[1] + w2 * mix[2])
        w = w * rng.lognormal(0, 0.05, 4)
        w /= w.sum()
        if rng.random() < 0.08:
            active = int(rng.integers(0, len(spans)))
        idx = np.arange(t)
        a = np.full(t, w[0] / t)
        a[:4] += w[1] / 4
        rec = np.exp(-(t - 1 - idx) / 16.0)
        a += w[2] * rec / rec.sum()
        hot = np.zeros(t)
        for s_i, s in enumerate(spans):
            hot[s : s + width] += 3.0 if s_i == active else 0.4
        a += w[3] * hot / hot.sum()
        attn[i, :t] = a
        ent[i] = -(a * np.log(a)).sum() / np.log(t)
    return Trace(ent, attn, attn[0, :P].copy(), P, source,
                 {"kind": "synthetic", "boundaries": [b1, b2], "seed": seed})


# ---------------------------------------------------------------------------
# AEPD / predictors
# ---------------------------------------------------------------------------


def run_aepd(tr: Trace, cfg: MemFlowConfig) -> Dict[str, np.ndarray]:
    det = AttentionEntropyPhaseDetector(cfg)
    feats, phase, fires = [], [], []
    for i, e in enumerate(tr.entropy):
        ph, fired = det.update(float(e), tr.prompt_len + i + 1)
        f = det.feature_vector()
        if fired:
            fires.append(i)
        feats.append(f)
        phase.append(int(ph))
    return {"feats": np.stack(feats), "phase": np.array(phase), "fires": fires}


def train_predictor(kind, traces: Sequence[Trace], cfg: MemFlowConfig,
                    epochs: int = 8, seed: int = 0) -> TransitionPredictor:
    torch.manual_seed(seed)
    pred = build_predictor(kind, cfg)
    if pred.trainable:
        eps = []
        for tr in traces:
            r = run_aepd(tr, cfg)
            eps.append((r["feats"], ProactivePrefetchManager.build_labels(r["fires"], tr.gen_len, cfg.ppm_horizon)))
        pred.fit(eps, epochs=epochs, lr=3e-3, batch_size=128)
    return pred


def predict_series(pred: TransitionPredictor, tr: Trace, r: Dict) -> np.ndarray:
    pred.reset()
    pred.on_prefill(tr.prompt_len)
    fires = set(r["fires"])
    out = np.zeros(tr.gen_len)
    for i, f in enumerate(r["feats"]):
        step = tr.prompt_len + i + 1
        pred.push(f, step)
        if i in fires:
            pred.on_phase_fire(step, GenerationPhase(int(r["phase"][i])))
        out[i] = pred.probability()
    return out


def f1_score(pred: np.ndarray, label: np.ndarray) -> Tuple[float, float, float]:
    tp = float((pred & label).sum())
    p = tp / max(float(pred.sum()), 1.0)
    r = tp / max(float(label.sum()), 1.0)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------


@dataclass
class Replay:
    coverage: np.ndarray
    hbm: np.ndarray  # resident tokens
    stall_ms: np.ndarray
    tiers: Optional[np.ndarray] = None  # [G, 3] tokens in hbm/cpu/nvme
    tier_bytes: Optional[np.ndarray] = None
    pcie_bytes: float = 0.0
    nvme_bytes: float = 0.0
    promoted: int = 0
    hits: int = 0


def _seed_attn(tr: Trace) -> np.ndarray:
    # Weight the prefill prior like one decode window of observations.
    return np.asarray(tr.prefill, dtype=np.float32) * 20.0


def replay_memflow(tr: Trace, cfg: MemFlowConfig, *, geom=(32, 8, 128),
                   predictor: Optional[TransitionPredictor] = None,
                   phases: Optional[Sequence[int]] = None,
                   gen_len: Optional[int] = None, device: str = "cpu") -> Replay:
    cfg = copy.deepcopy(cfg)
    G = gen_len or tr.gen_len
    if cfg.ppm_predictor == PrefetchPredictor.ORACLE:
        cfg.oracle_boundaries = [tr.prompt_len + i + 1 for i in run_aepd(tr, cfg)["fires"]]
        predictor = None
    c = GpuMemFlowController(cfg, num_layers=geom[0], num_kv_heads=geom[1], head_dim=geom[2],
                             device=device, predictor=predictor)
    c.on_prefill(tr.prompt_len, gen_len_hint=G, prefill_attn=_seed_attn(tr))
    cov = np.zeros(G)
    tiers = np.zeros((G, 3))
    tbytes = np.zeros((G, 3))
    loc = {"hbm": 0, "cpu": 1, "nvme": 2}
    mask = torch.ones(tr.prompt_len, dtype=torch.bool, device=device)
    for i in range(G):
        a = torch.from_numpy(tr.row(i)).to(device)
        cov[i] = float(a[:-1][mask].sum() + a[-1])
        s = c.on_decode_step(tr.prompt_len + i + 1, a, entropy=float(tr.entropy[i]),
                             phase=None if phases is None else GenerationPhase(int(phases[i])))
        mask = c.attention_mask_over_prefix(c.n)
        for q in QuantTier:
            if q.location in loc:
                tiers[i, loc[q.location]] += s.tier_counts[q.value]
                tbytes[i, loc[q.location]] += s.footprint[q.value]
    sm = c.summary()
    return Replay(cov, tiers[:, 0], np.array([s.stall_ms for s in c.traces]), tiers, tbytes,
                  sm["pcie_bytes"], sm["nvme_bytes"], int(sm["promoted"]), int(sm["prefetch_hits"]))


def replay_baseline(tr: Trace, kind: str, budget, *, sinks: int = 4,
                    gen_len: Optional[int] = None) -> Replay:
    """Irreversible-eviction baselines with a fixed token budget.

    ``streaming``: sinks + recent window. ``h2o``: half heavy hitters, half
    recent. ``topk``: clairvoyant upper bound that picks each step's top-k (accepts
    a per-step budget array).
    """
    G = gen_len or tr.gen_len
    T = tr.prompt_len + G
    cum = np.zeros(T)
    cum[: tr.prompt_len] = _seed_attn(tr)
    alive = np.zeros(T, dtype=bool)
    alive[: tr.prompt_len] = True

    def evict(t: int) -> None:
        idx = np.nonzero(alive[:t])[0]
        if len(idx) <= budget:
            return
        body = idx[idx >= sinks]
        room = budget - (len(idx) - len(body))
        recent = room if kind == "streaming" else room // 2
        keep = body[len(body) - recent :]
        rest = body[: len(body) - recent]
        heavy = rest[np.argsort(-cum[rest], kind="stable")[: room - recent]]
        alive[:t] = False
        alive[:sinks] = alive[keep] = alive[heavy] = True

    cov, hbm = np.zeros(G), np.zeros(G)
    if kind != "topk":
        evict(tr.prompt_len)
    for i in range(G):
        t = tr.prompt_len + i + 1
        a = tr.row(i)
        if kind == "topk":
            k = min(int(budget[i] if np.ndim(budget) else budget), t)
            cov[i] = np.partition(a, t - k)[t - k :].sum()
            hbm[i] = k
            continue
        alive[t - 1] = True
        cov[i] = a[alive[:t]].sum()
        cum[:t] += a
        evict(t)
        hbm[i] = alive[:t].sum()
    return Replay(cov, hbm, np.zeros(G))
