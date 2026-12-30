"""Closed-loop decoding of a HuggingFace causal LM under retention policies.

Eviction is emulated with an attention mask, so task scores reflect what
each policy keeps, while wall time does not reflect memory savings.
Several policies share one prefill and decode together as a batch.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from memflow.config import MemFlowConfig
from memflow.eval.replay import Trace
from memflow.gpu import GpuMemFlowController, pack_kv, unpack_kv

PRIOR = 20.0  # weight of the prefill attention prior, in decode steps


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def load_model(path: str, device: str, attn: str = "eager"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"cuda": torch.bfloat16, "mps": torch.float16}.get(device, torch.float32)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, attn_implementation=attn)
    return tok, model.to(device).eval()


def geometry(model) -> tuple:
    c = model.config
    h = c.num_attention_heads
    return (c.num_hidden_layers, getattr(c, "num_key_value_heads", None) or h,
            getattr(c, "head_dim", None) or c.hidden_size // h)


def _cache_layers(cache):
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def _set_layer(cache, i, k, v):
    if hasattr(cache, "layers"):
        cache.layers[i].keys, cache.layers[i].values = k, v
    else:
        cache.key_cache[i], cache.value_cache[i] = k, v


def _clone(cache, batch: int = 1):
    new = copy.copy(cache)
    if hasattr(cache, "layers"):
        new.layers = [copy.copy(l) for l in cache.layers]
    else:
        new.key_cache, new.value_cache = list(cache.key_cache), list(cache.value_cache)
    for i, (k, v) in enumerate(_cache_layers(cache)):
        _set_layer(new, i, k.repeat(batch, 1, 1, 1), v.repeat(batch, 1, 1, 1))
    return new


def _reduce(attns):
    """-> entropy [B], mass [B, T]"""
    a = torch.cat([x[:, :, -1].float() for x in attns], dim=1)
    p = a.clamp_min(1e-12)
    ent = -(p * p.log()).sum(-1).mean(1) / math.log(a.shape[-1])
    return ent.cpu().numpy(), a.mean(1).cpu().numpy()


def _next(logits, temperature=0.0, top_p=0.9, gen=None):
    logits = logits[:, -1].float()
    if temperature <= 0:
        return logits.argmax(-1, keepdim=True)
    probs = torch.softmax(logits / temperature, -1)
    sp, si = probs.sort(-1, descending=True)
    sp = sp.masked_fill(sp.cumsum(-1) - sp > top_p, 0)
    pick = torch.multinomial(sp.cpu(), 1, generator=gen).to(si.device)
    return si.gather(1, pick)


# ---------------------------------------------------------------------------
# Online policies: select(mass, t) -> bool mask over [0, t)
# ---------------------------------------------------------------------------


class Online:
    def __init__(self, kind: str, P: int, G: int, prior: np.ndarray, cfg: MemFlowConfig,
                 frac: float = 0.3, window: Optional[int] = None, page: int = 16, sinks: int = 4):
        self.kind, self.P, self.T, self.sinks, self.page = kind, P, P + G, sinks, page
        self.k = max(sinks + 2, int(frac * self.T))
        self.window = window if window is not None else self.k - sinks
        self.cum = np.zeros(self.T)
        self.cum[:P] = prior * PRIOR
        self.alive = np.zeros(self.T, bool)
        self.alive[:P] = True
        self.ctrl = None
        if kind.startswith("memflow"):
            c = copy.deepcopy(cfg)
            c.ppm_enabled = False
            if kind == "memflow_iso":
                c.m_max_tokens = self.k
            self.ctrl = GpuMemFlowController(c, num_layers=1, num_kv_heads=1, head_dim=1,
                                             device="cpu", keep_traces=False)
            self.ctrl.on_prefill(P, gen_len_hint=G, prefill_attn=prior * PRIOR)
        if kind == "snapkv":
            pooled = np.convolve(prior, np.ones(7), mode="same")
            rec = self.k // 4
            keep = np.zeros(P, bool)
            keep[:sinks] = keep[P - rec :] = True
            rest = np.argsort(-pooled[: P - rec], kind="stable")
            rest = rest[~keep[rest]][: self.k - keep.sum()]
            keep[rest] = True
            self.alive[:P] = keep
        self.mask = self.select(None, 0.0, P)

    def select(self, mass, ent, t) -> np.ndarray:
        self.alive[t - 1] = True
        if mass is not None:
            self.cum[:t] += mass
        m = self.alive[:t].copy()
        k = self.kind
        if self.ctrl is not None:
            if mass is None:
                return m
            self.ctrl.on_decode_step(t, mass, entropy=float(ent))
            return self.ctrl.attention_mask_over_prefix(t).numpy()
        if k in ("full", "kivi"):
            return m
        if k == "streaming":
            m[:] = False
            m[: self.sinks] = m[max(0, t - self.window) :] = True
        elif k == "h2o":
            idx = np.nonzero(m)[0]
            if len(idx) > self.k:
                body = idx[idx >= self.sinks]
                room = self.k - self.sinks
                rec = room // 2
                rest = body[:-rec]
                m[:] = False
                m[: self.sinks] = m[body[-rec:]] = True
                m[rest[np.argsort(-self.cum[rest], kind="stable")[: room - rec]]] = True
        elif k == "snapkv":
            extra = m.sum() - self.k
            if extra > 0:
                cand = np.nonzero(m[: t - 8])[0]
                cand = cand[cand >= self.sinks]
                m[cand[np.argsort(self.cum[cand], kind="stable")[:extra]]] = False
        elif k == "quest":
            # Page selection scored by the previous step's attention.
            score = np.zeros(t) if mass is None else mass.astype(np.float64)
            if mass is None:
                score = self.cum[:t]
            n = math.ceil(t / self.page)
            ps = np.bincount(np.arange(t) // self.page, weights=score, minlength=n)
            ps[0] = ps[-1] = np.inf
            keep = np.zeros(n, bool)
            keep[np.argsort(-ps)[: max(2, self.k // self.page)]] = True
            return np.repeat(keep, self.page)[:t]
        self.alive[:t] = m
        return m


def _fake_quant(x, bits):
    """Asymmetric group quantization along the last dim (KIVI-style)."""
    xf = x.float()
    lo, hi = xf.amin(-1, keepdim=True), xf.amax(-1, keepdim=True)
    s = (hi - lo).clamp_min(1e-6) / ((1 << bits) - 1)
    return (torch.round((xf - lo) / s) * s + lo).to(x.dtype)


def _kivi(cache, row, residual=128, g=32):
    for i, (k, v) in enumerate(_cache_layers(cache)):
        n = (k.shape[2] - residual) // g * g
        if n <= 0:
            return
        kk = k[row, :, :n]  # keys per channel over groups of tokens
        H, _, D = kk.shape
        k[row, :, :n] = _fake_quant(kk.reshape(H, n // g, g, D).transpose(-1, -2), 2).transpose(-1, -2).reshape(H, n, D)
        vv = v[row, :, :n]
        v[row, :, :n] = _fake_quant(vv.reshape(H, n, D // g, g), 2).reshape(H, n, D)


def _roundtrip(x, bits):
    shape = x.shape
    q, s = pack_kv(x.float().cpu().reshape(1, -1, shape[-1]), bits)
    return unpack_kv(q, s, bits, shape[-1]).reshape(shape).to(x.device, x.dtype)


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


@torch.no_grad()
def prefill(model, ids: torch.Tensor):
    out = model(ids, use_cache=True, output_attentions=True)
    prior = torch.stack([a[0, :, -32:].float().mean((0, 1)) for a in out.attentions]).mean(0)
    return out.past_key_values, out.logits[:, -1:], prior.cpu().numpy()


@torch.no_grad()
def record(model, ids, G, source="data", temperature=0.0, seed=0, meta=None) -> Trace:
    P = ids.shape[1]
    gen = torch.Generator().manual_seed(seed)
    cache, logits, prior = prefill(model, ids)
    nxt = _next(logits, temperature, gen=gen)
    attn = np.zeros((G, P + G), np.float32)
    ent = np.zeros(G, np.float32)
    for i in range(G):
        out = model(nxt, past_key_values=cache, use_cache=True, output_attentions=True)
        cache = out.past_key_values
        e, a = _reduce(out.attentions)
        ent[i], attn[i, : P + i + 1] = e[0], a[0]
        nxt = _next(out.logits, temperature, gen=gen)
    return Trace(ent, attn, prior, P, source, {"kind": "recorded", **(meta or {})})


@torch.no_grad()
def generate(model, ids, methods: Sequence[str], G: int, cfg: MemFlowConfig,
             quantize_cold: bool = True) -> Dict[str, dict]:
    P, dev = ids.shape[1], ids.device
    cache, logits, prior = prefill(model, ids)
    B = len(methods)
    cache = _clone(cache, B)
    pols = [Online(m, P, G, prior, cfg) for m in methods]
    for b, m in enumerate(methods):
        if m == "kivi":
            _kivi(cache, b)
    nxt = _next(logits).repeat(B, 1)
    toks = [[] for _ in methods]
    hbm = [[] for _ in methods]
    cold_seen = [set() for _ in methods]
    for i in range(G):
        for b in range(B):
            toks[b].append(int(nxt[b, 0]))
        if i == G - 1:
            break
        t = P + i + 1
        mask = np.ones((B, t), np.int64)
        for b, p in enumerate(pols):
            mask[b, : t - 1] = p.mask
        out = model(nxt, past_key_values=cache, attention_mask=torch.from_numpy(mask).to(dev),
                    use_cache=True, output_attentions=True)
        cache = out.past_key_values
        ent, mass = _reduce(out.attentions)
        for b, p in enumerate(pols):
            # Masked tokens carry no mass; normalize entropy by visible length.
            vis = max(int(mask[b].sum()), 2)
            e = min(1.0, float(ent[b]) * math.log(t) / math.log(vis))
            p.mask = p.select(mass[b], e, t)
            hbm[b].append(int(p.mask.sum()))
            if p.ctrl is not None and quantize_cold:
                tiers = p.ctrl.tier[:t].numpy()
                back = [j for j in cold_seen[b] if tiers[j] == 0]
                if back:
                    for li, (k, v) in enumerate(_cache_layers(cache)):
                        idx = torch.tensor(back, device=dev)
                        k[b, :, idx] = _roundtrip(k[b, :, idx], 8)
                        v[b, :, idx] = _roundtrip(v[b, :, idx], 8)
                    cold_seen[b].difference_update(back)
                cold_seen[b].update(np.nonzero(tiers != 0)[0].tolist())
        nxt = _next(out.logits)
    return {m: {"tokens": toks[b], "peak_hbm": max(hbm[b] or [P]), "mean_hbm": float(np.mean(hbm[b] or [P])),
                "transitions": len(pols[b].ctrl.events) if pols[b].ctrl is not None else 0}
            for b, m in enumerate(methods)}


@torch.no_grad()
def time_decode(model, S: int, B: int, steps: int, device: str, warm: int = 2):
    """Measured prefill seconds and median decode step seconds."""
    vocab = min(model.config.vocab_size, 30000)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(100, vocab, (B, S), generator=g).to(device)
    sync(device)
    t0 = time.perf_counter()
    out = model(ids, use_cache=True, logits_to_keep=1)
    sync(device)
    pre = time.perf_counter() - t0
    cache, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
    times = []
    for i in range(warm + steps):
        t0 = time.perf_counter()
        out = model(nxt, past_key_values=cache, use_cache=True)
        nxt = out.logits[:, -1:].argmax(-1)
        sync(device)
        if i >= warm:
            times.append(time.perf_counter() - t0)
    return pre, float(np.median(times))
