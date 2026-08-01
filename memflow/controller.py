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
    """Orchestrates AEPD → PCRP → PPM at each decode step (Figure 4).

    This is the Python control plane described in Appendix C. A production
    deployment would call the same methods from a C++ block manager /
    fused attention entropy reduction.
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
        trajectory matching Figure 2 (high → plateau → decay).
        """
        rng = np.random.default_rng(seed)
        self.on_prefill(prompt_len)
        if entropy_schedule is None:
            entropy_schedule = _default_entropy_schedule(gen_len)

        traces: List[StepTrace] = []
        for i in range(gen_len):
            step = prompt_len + i + 1
            t_prefix = step
            target_e = float(entropy_schedule[i])
            attn = _synthetic_attention(
                t_prefix,
                target_e,
                phase_hint=_phase_from_progress(i, gen_len),
                rng=rng,
                num_layers=self.cache.num_layers,
                num_heads=self.cache.num_kv_heads,
            )
            tr = self.on_decode_step(step, attn, token_id=prompt_len + i)
            traces.append(tr)
        return traces


def _default_entropy_schedule(gen_len: int) -> List[float]:
    """Piecewise schedule: Phase I high, II plateau+osc, III decay (Fig. 2)."""
    t1 = max(1, int(0.16 * gen_len))
    t2 = max(t1 + 1, int(0.50 * gen_len))
    out: List[float] = []
    for i in range(gen_len):
        if i <= t1:
            # rising toward ~0.85
            out.append(0.70 + 0.15 * (i / max(t1, 1)))
        elif i <= t2:
            # plateau ~0.55 with oscillation
            out.append(0.55 + 0.08 * np.sin(i / 3.0))
        else:
            # monotonic decay toward ~0.25
            frac = (i - t2) / max(gen_len - t2, 1)
            out.append(0.55 - 0.30 * frac)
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
    """Build (L, H, t) attention with approximate normalized entropy target_e."""
    # Base distribution by phase
    idx = np.arange(t)
    if phase_hint == GenerationPhase.CONTEXT_SCAN:
        logits = np.zeros(t)
    elif phase_hint == GenerationPhase.REASONING:
        # Focal span near middle of prompt
        center = max(1, t // 3)
        logits = -0.01 * (idx - center) ** 2
        logits[-32:] += 1.5  # local refs
    else:
        # Recency + sinks
        logits = -0.05 * (t - 1 - idx)
        logits[:4] += 3.0

    # Temperature search to match target macro entropy approximately
    temp = 1.0
    for _ in range(8):
        p = _softmax(logits / temp)
        h = -np.sum(p * np.log(np.clip(p, 1e-12, 1.0)))
        e = h / np.log(max(t, 2))
        if e > target_entropy + 0.02:
            temp *= 0.85  # sharper
        elif e < target_entropy - 0.02:
            temp *= 1.15  # flatter
        else:
            break
    p = _softmax(logits / temp)
    # Broadcast with small head noise
    attn = np.stack(
        [
            np.stack(
                [np.clip(p + 0.01 * rng.standard_normal(t), 1e-8, None) for _ in range(num_heads)],
                axis=0,
            )
            for _ in range(num_layers)
        ],
        axis=0,
    )
    attn = attn / attn.sum(axis=-1, keepdims=True)
    return attn.astype(np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()
