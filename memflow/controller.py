"""High-level MemFlow controller for decode loops and vLLM-style hooks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from memflow.cache import MemFlowKVCache, StepTrace
from memflow.config import GenerationPhase, MemFlowConfig
from memflow.prefetch import ProactivePrefetchManager


@dataclass
class ControllerStats:
    phase: GenerationPhase
    entropy: float
    hbm_tokens: int
    budget: int
    footprint_gb: float
    transitions: int


class MemFlowController:
    """Orchestrates AEPD → PCRP → PPM at each decode step.

    Production deployments call the same methods from a C++ block manager
    and fused attention entropy reduction.
    """

    def __init__(
        self,
        config: Optional[MemFlowConfig] = None,
        *,
        num_layers: int = 32,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        device: str = "cpu",
        ppm_weights: Optional[str] = None,
    ) -> None:
        self.cfg = config or MemFlowConfig()
        ppm = ProactivePrefetchManager(self.cfg, device=device)
        if ppm_weights:
            ppm.load_weights(ppm_weights)
        self.cache = MemFlowKVCache(
            self.cfg,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            device=device,
            ppm=ppm,
        )

    def reset(self) -> None:
        self.cache.reset()

    def on_prefill(self, prompt_len: int, **kv: Any) -> None:
        self.cache.prefill(prompt_len, **kv)

    def on_decode_step(
        self,
        step: int,
        attn_probs: np.ndarray | torch.Tensor,
        *,
        new_key: Optional[torch.Tensor] = None,
        new_value: Optional[torch.Tensor] = None,
        token_id: Optional[int] = None,
    ) -> StepTrace:
        return self.cache.step(
            step,
            attn_probs,
            new_key=new_key,
            new_value=new_value,
            token_id=token_id,
        )

    def retained_positions(self) -> List[int]:
        return sorted(self.cache.pcrp.hbm_set())

    def attention_mask_over_prefix(self, seq_len: int) -> torch.Tensor:
        """Boolean mask True where KV is resident on HBM (for dense attn)."""
        mask = torch.zeros(seq_len, dtype=torch.bool)
        for i in self.cache.pcrp.hbm_set():
            if 0 <= i < seq_len:
                mask[i] = True
        # Always keep sinks
        mask[: self.cfg.num_sink_tokens] = True
        return mask

    def stats(self) -> ControllerStats:
        s = self.cache.summary()
        last = self.cache.traces[-1] if self.cache.traces else None
        hbm_bytes = s.get("hbm_bytes", 0.0)
        return ControllerStats(
            phase=self.cache.phase,
            entropy=last.entropy if last else 0.0,
            hbm_tokens=int(s.get("hbm_tokens", 0)),
            budget=last.budget if last else 0,
            footprint_gb=hbm_bytes / (1024**3),
            transitions=int(s.get("transitions", 0)),
        )

    def run_synthetic_episode(
        self,
        prompt_len: int,
        gen_len: int,
        *,
        entropy_schedule: Optional[Sequence[float]] = None,
        seed: int = 0,
    ) -> List[StepTrace]:
        """Simulate a decode episode with synthetic attention (for demos/tests).

        If ``entropy_schedule`` is None, synthesize a three-phase entropy
        trajectory (high → plateau → decay).
        """
        rng = np.random.default_rng(seed)
        self.on_prefill(prompt_len)
        if entropy_schedule is None:
            entropy_schedule = _default_entropy_schedule(gen_len)

        traces: List[StepTrace] = []
        # A handful of heads is enough for the demo and keeps it fast.
        n_l, n_h = min(self.cache.num_layers, 2), min(self.cache.num_kv_heads, 4)
        for i in range(gen_len):
            step = prompt_len + i + 1
            t_prefix = step
            target_e = float(entropy_schedule[i])
            attn = _synthetic_attention(
                t_prefix,
                target_e,
                phase_hint=_phase_from_progress(i, gen_len),
                rng=rng,
                num_layers=n_l,
                num_heads=n_h,
            )
            tr = self.on_decode_step(step, attn, token_id=prompt_len + i)
            traces.append(tr)
        return traces


def _default_entropy_schedule(gen_len: int) -> List[float]:
    """Piecewise schedule: Phase I high, II plateau+osc, III decay."""
    t1 = max(1, int(0.16 * gen_len))
    t2 = max(t1 + 1, int(0.50 * gen_len))
    out: List[float] = []
    for i in range(gen_len):
        if i <= t1:
            out.append(0.82 + 0.03 * (i / max(t1, 1)))
        elif i <= t2:
            # plateau ~0.55 with oscillation
            out.append(0.58 + 0.03 * np.sin(i / 3.0))
        else:
            frac = (i - t2) / max(gen_len - t2, 1)
            out.append(0.40 - 0.15 * frac)
    return out


def _phase_from_progress(i: int, gen_len: int) -> GenerationPhase:
    t1 = int(0.16 * gen_len)
    t2 = int(0.50 * gen_len)
    if i <= t1:
        return GenerationPhase.CONTEXT_SCAN
    if i <= t2:
        return GenerationPhase.REASONING
    return GenerationPhase.SYNTHESIS


def _synthetic_attention(
    t: int,
    target_entropy: float,
    *,
    phase_hint: GenerationPhase,
    rng: np.random.Generator,
    num_layers: int,
    num_heads: int,
) -> np.ndarray:
    """Build (L, H, t) attention whose normalized entropy matches the target."""
    idx = np.arange(t, dtype=np.float64)
    logits = rng.standard_normal(t)
    if phase_hint == GenerationPhase.REASONING:
        logits += 3.0 * np.exp(-(((idx - t / 3) / max(t / 20, 2)) ** 2))
        logits[-32:] += 1.5
    elif phase_hint == GenerationPhase.SYNTHESIS:
        logits += -0.05 * (t - 1 - idx)
        logits[:4] += 3.0
    logits = (logits - logits.mean()) / max(logits.std(), 1e-9)

    # Bisection on the inverse temperature.
    lo, hi, norm = -6.0, 6.0, np.log(max(t, 2))
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        p = _softmax(logits * np.exp(mid))
        e = -np.sum(p * np.log(np.clip(p, 1e-300, 1.0))) / norm
        lo, hi = (mid, hi) if e > target_entropy else (lo, mid)
    attn = p * rng.uniform(0.9, 1.1, size=(num_layers, num_heads, t))
    return (attn / attn.sum(axis=-1, keepdims=True)).astype(np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()
