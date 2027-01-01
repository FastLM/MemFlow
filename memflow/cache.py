"""MemFlow KV cache: wires AEPD + PCRP + PPM + tier store."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from memflow.config import GenerationPhase, MemFlowConfig, QuantTier
from memflow.phase import AttentionEntropyPhaseDetector
from memflow.prefetch import PrefetchOrder, ProactivePrefetchManager
from memflow.retention import EvictionDecision, PhaseConditionedRetentionPolicy
from memflow.tiers import TierStore, bytes_per_token_kv


@dataclass
class StepTrace:
    """Per-decode-step telemetry."""

    step: int
    phase: GenerationPhase
    entropy: float
    phase_fired: bool
    budget: int
    hbm_tokens: int
    prefetch: Optional[PrefetchOrder] = None
    eviction: Optional[EvictionDecision] = None
    footprint: Dict[str, float] = field(default_factory=dict)
    prefetch_hits: int = 0
    stall_ms: float = 0.0  # modeled cost of reloads not covered by prefetch


class MemFlowKVCache:
    """End-to-end phase-aware KV retention stack (AEPD → PCRP → PPM).

    Usage (decode loop)::

        cache = MemFlowKVCache(config, num_layers=32, num_kv_heads=8, head_dim=128)
        cache.prefill(prompt_len)
        for t in range(prompt_len, prompt_len + gen_len):
            # after attention produces attn_probs (L,H,t) and new K/V
            cache.step(t, attn_probs, new_keys, new_values)
            k, v = cache.materialize_hbm()
    """

    def __init__(
        self,
        config: Optional[MemFlowConfig] = None,
        *,
        num_layers: int = 32,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        device: str = "cpu",
        ppm: Optional[ProactivePrefetchManager] = None,
    ) -> None:
        self.cfg = config or MemFlowConfig()
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = device

        bpt = bytes_per_token_kv(num_layers, num_kv_heads, head_dim)
        self.cfg.bytes_per_token_fp16 = bpt

        self.aepd = AttentionEntropyPhaseDetector(self.cfg)
        self.pcrp = PhaseConditionedRetentionPolicy(self.cfg)
        self.ppm = ppm or ProactivePrefetchManager(self.cfg, device=device)
        self.store = TierStore()
        self.traces: List[StepTrace] = []
        self._prompt_len = 0
        self._step = 0
        self._auto_budget = self.cfg.m_max_tokens is None

    def reset(self) -> None:
        self.aepd.reset()
        self.pcrp.reset()
        self.ppm.reset()
        self.store = TierStore()
        self.traces.clear()
        self._prompt_len = 0
        self._step = 0

    @property
    def phase(self) -> GenerationPhase:
        return self.aepd.phase

    def prefill(
        self,
        prompt_len: int,
        *,
        keys: Optional[Sequence[torch.Tensor]] = None,
        values: Optional[Sequence[torch.Tensor]] = None,
    ) -> None:
        """Register prompt tokens; optionally ingest per-position K/V.

        ``keys`` / ``values`` if provided are length-``prompt_len`` lists of
        tensors shaped ``(num_layers, num_kv_heads, head_dim)``.
        """
        self.reset()
        if self._auto_budget:
            self.cfg.m_max_tokens = None
        self._prompt_len = prompt_len
        self._step = prompt_len
        ids = list(range(prompt_len))
        self.pcrp.clock_origin = prompt_len  # ā_j averages over decode steps
        # Prompt recency follows position, on the same clock as decode steps.
        for i in ids:
            self.pcrp.register_tokens([i], step=i + 1, as_sink_prefix=True)
        if self._auto_budget:
            # default: full prompt in HBM at Phase I
            self.cfg.m_max_tokens = (
                self.cfg.resolve_m_max(prompt_len) if self.cfg.auto_m_max else prompt_len
            )

        self.ppm.on_prefill(prompt_len)

        if keys is not None and values is not None:
            for i, (k, v) in enumerate(zip(keys, values)):
                self.store.put_fp16(i, k.to(self.device), v.to(self.device))
        # Without K/V the cache runs in accounting-only mode.
        # Apply the Phase I budget before decode so the prompt is not left
        # fully resident after prefill.
        if prompt_len > 0:
            decision = self.pcrp.evict(
                self.aepd.phase, prompt_len, seq_len=prompt_len
            )
            self._apply_tiers(decision)

    def append_token(
        self,
        token_id: int,
        key: torch.Tensor,
        value: torch.Tensor,
        step: int,
    ) -> None:
        self.pcrp.register_tokens([token_id], step=step, as_sink_prefix=False)
        self.store.put_fp16(token_id, key.to(self.device), value.to(self.device))

    def step(
        self,
        step: int,
        attn_probs: np.ndarray | torch.Tensor,
        *,
        new_key: Optional[torch.Tensor] = None,
        new_value: Optional[torch.Tensor] = None,
        token_id: Optional[int] = None,
    ) -> StepTrace:
        """One decode step: AEPD → PCRP → PPM."""
        if isinstance(attn_probs, torch.Tensor):
            attn_np = attn_probs.detach().float().cpu().numpy()
        else:
            attn_np = np.asarray(attn_probs)

        tid = token_id if token_id is not None else step - 1
        if new_key is not None and new_value is not None:
            self.append_token(tid, new_key, new_value, step)
        elif not self.store.blocks and attn_np.shape[-1] > tid >= self._prompt_len:
            self.pcrp.register_tokens([tid], step=step, as_sink_prefix=False)

        e_t = self._macro_entropy(attn_probs, attn_np, step=max(step, 2))
        phase, fired = self.aepd.update(e_t, step)
        return self._pcrp_ppm_step(
            step, attn_np, phase=phase, entropy=e_t, fired=fired, run_ppm=True
        )

    def step_with_fixed_phase(
        self,
        step: int,
        attn_probs: np.ndarray | torch.Tensor,
        phase: GenerationPhase,
        *,
        entropy: float = 0.0,
        fired: bool = False,
        run_ppm: bool = True,
        new_key: Optional[torch.Tensor] = None,
        new_value: Optional[torch.Tensor] = None,
        token_id: Optional[int] = None,
    ) -> StepTrace:
        """PCRP/PPM step under an externally supplied phase (beam broadcast)."""
        if isinstance(attn_probs, torch.Tensor):
            attn_np = attn_probs.detach().float().cpu().numpy()
        else:
            attn_np = np.asarray(attn_probs)
        tid = token_id if token_id is not None else step - 1
        if new_key is not None and new_value is not None:
            self.append_token(tid, new_key, new_value, step)
        elif token_id is not None and not self.store.blocks:
            self.pcrp.register_tokens([tid], step=step, as_sink_prefix=False)
        self.aepd.state.phase = phase
        return self._pcrp_ppm_step(
            step, attn_np, phase=phase, entropy=entropy, fired=fired, run_ppm=run_ppm
        )

    def _pcrp_ppm_step(
        self,
        step: int,
        attn_np: np.ndarray,
        *,
        phase: GenerationPhase,
        entropy: float,
        fired: bool,
        run_ppm: bool,
    ) -> StepTrace:
        mass = _reduce_attn_mass(attn_np)
        self.pcrp.observe_attention(mass, step)
        if self.cfg.aepd_structure and self.cfg.aepd_max_transitions > 0:
            rec, support, _ = self.pcrp.attention_support(mass)
            phase, fired_s = self.aepd.observe_structure(rec, support, step)
            fired = fired or fired_s
        if fired:
            self.pcrp.on_phase_change()
        decision = self.pcrp.evict(phase, step, seq_len=step)
        self._apply_tiers(decision)

        order = None
        hits: List[int] = []
        promoted = [t for t, _ in decision.promoted]
        if fired:
            hits = self.ppm.commit_staging_to_hbm(self.pcrp, step, promoted)
        if run_ppm:
            self.ppm.push_features(self.aepd.feature_vector(), step=step)
            if fired:
                self.ppm.on_phase_fire(step, phase)
            else:
                order = self.ppm.maybe_prefetch(step, phase, self.pcrp)
        hit_set = set(hits)
        stall = sum(
            self.cfg.miss_cost_ms(src) for t, src in decision.promoted if t not in hit_set
        )

        fp = self.store.footprint() if self.store.blocks else self.pcrp.footprint_bytes()
        trace = StepTrace(
            step=step,
            phase=phase,
            entropy=entropy,
            phase_fired=fired,
            budget=decision.budget,
            hbm_tokens=len(decision.kept_hbm),
            prefetch=order,
            eviction=decision,
            footprint=fp,
            prefetch_hits=len(hits),
            stall_ms=stall,
        )
        self.traces.append(trace)
        self._step = step
        return trace

    def _apply_tiers(self, decision: EvictionDecision) -> None:
        if not self.store.blocks:
            return
        evicted = set(decision.evicted)
        for tid in decision.kept_hbm:
            if tid in self.store.blocks:
                self.store.quantize_to(tid, QuantTier.HBM_FP16)
        for tid, tier in decision.demoted:
            if tid in evicted:
                continue
            if tid in self.store.blocks:
                self.store.quantize_to(tid, tier)
        for tid in decision.evicted:
            if tid in self.store.blocks:
                self.store.quantize_to(tid, QuantTier.EVICTED)

    def materialize_hbm(self) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        """Return dequantized K/V for tokens currently on HBM."""
        keys: Dict[int, torch.Tensor] = {}
        vals: Dict[int, torch.Tensor] = {}
        for tid in sorted(self.pcrp.hbm_set()):
            if tid not in self.store.blocks:
                continue
            try:
                k, v = self.store.dequantize(tid)
            except KeyError:
                continue
            keys[tid] = k
            vals[tid] = v
        return keys, vals

    def _macro_entropy(self, attn_probs, attn_np: np.ndarray, step: int) -> float:
        """Prefer fused CUDA entropy reduction when available."""
        try:
            from memflow.cuda_ext import attention_entropy, extension_loaded

            if extension_loaded() and isinstance(attn_probs, torch.Tensor):
                return attention_entropy(attn_probs, step)
        except Exception:
            pass
        return AttentionEntropyPhaseDetector.macro_entropy_from_attention(
            attn_np, step=step
        )

    def summary(self) -> Dict[str, float]:
        if not self.traces:
            return {}
        last = self.traces[-1]
        hbm = last.footprint.get(QuantTier.HBM_FP16.value, 0.0)
        total = sum(last.footprint.values())
        return {
            "steps": float(len(self.traces)),
            "phase": float(int(last.phase)),
            "hbm_bytes": hbm,
            "total_resident_bytes": total,
            "hbm_tokens": float(last.hbm_tokens),
            "transitions": float(self.aepd.state.transitions),
            "mean_entropy": float(np.mean([t.entropy for t in self.traces])),
        }


def _reduce_attn_mass(attn: np.ndarray) -> np.ndarray:
    """Mean attention mass over layers/heads → length-t vector."""
    a = np.asarray(attn, dtype=np.float64)
    if a.ndim == 1:
        return a
    if a.ndim == 2:
        return a.mean(axis=0)
    # (L, H, t)
    return a.mean(axis=(0, 1))
