"""Retention baselines used in accuracy / throughput comparisons.

Policies operate at the MemFlow PCRP interface so all methods share the same
decode loop and dtype (bf16 resident blocks). Eviction baselines use budget
k = 0.3 S unless noted.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Set

import numpy as np

from memflow.config import GenerationPhase, MemFlowConfig, QuantTier
from memflow.retention import PhaseConditionedRetentionPolicy


class BaselineKind(str, Enum):
    FULL_KV = "full_kv"
    STREAMING_LLM = "streaming_llm"
    H2O = "h2o"
    SNAP_KV = "snap_kv"
    QUEST = "quest"
    KIVI = "kivi"
    MEMFLOW = "memflow"


@dataclass
class BaselineConfig:
    kind: BaselineKind = BaselineKind.MEMFLOW
    budget_frac: float = 0.30  # k = 0.3 S for eviction methods
    num_sinks: int = 4
    window: int = 2048  # StreamingLLM sliding window
    quest_page_size: int = 256
    kivi_bits: int = 2


class BaselinePolicy:
    """Apply a named eviction/quantization policy onto a PCRP token table."""

    def __init__(
        self,
        kind: BaselineKind | str,
        cfg: Optional[MemFlowConfig] = None,
        baseline: Optional[BaselineConfig] = None,
    ) -> None:
        self.kind = BaselineKind(kind)
        self.cfg = cfg or MemFlowConfig()
        self.baseline = baseline or BaselineConfig(kind=self.kind)
        self.pcrp = PhaseConditionedRetentionPolicy(self.cfg)

    def reset(self) -> None:
        self.pcrp.reset()

    def register(self, token_ids: List[int], step: int = 0) -> None:
        self.pcrp.register_tokens(token_ids, step=step)

    def observe(self, mass: np.ndarray | Dict[int, float], step: int) -> None:
        self.pcrp.observe_attention(mass, step)

    def apply(self, step: int, seq_len: int, phase: GenerationPhase) -> Set[int]:
        """Update tiers; return HBM-resident token ids."""
        k = self.kind
        if k == BaselineKind.FULL_KV:
            for m in self.pcrp.tokens.values():
                m.tier = QuantTier.HBM_FP16
            return self.pcrp.hbm_set()

        if k == BaselineKind.MEMFLOW:
            self.pcrp.evict(phase, step, seq_len=seq_len)
            return self.pcrp.hbm_set()

        if k == BaselineKind.STREAMING_LLM:
            return self._streaming(step, seq_len)

        if k == BaselineKind.H2O:
            return self._top_cum_attn(step, seq_len, self.baseline.budget_frac)

        if k == BaselineKind.SNAP_KV:
            # Pooling-style: keep sinks + pooled high-score prefix + recent window
            return self._snap(step, seq_len)

        if k == BaselineKind.QUEST:
            return self._quest_pages(step, seq_len)

        if k == BaselineKind.KIVI:
            # Keep all tokens but mark non-recent as int2 tier (quant path)
            return self._kivi(step, seq_len)

        raise ValueError(k)

    def _set_hbm(self, keep: Set[int], step: int) -> Set[int]:
        for tid, m in self.pcrp.tokens.items():
            if tid in keep:
                m.tier = QuantTier.HBM_FP16
            else:
                m.tier = QuantTier.EVICTED
                m.tier_enter_step = step
        return keep

    def _streaming(self, step: int, seq_len: int) -> Set[int]:
        sinks = set(range(min(self.baseline.num_sinks, seq_len)))
        start = max(0, seq_len - self.baseline.window)
        window = set(range(start, seq_len))
        return self._set_hbm(sinks | window, step)

    def _top_cum_attn(self, step: int, seq_len: int, frac: float) -> Set[int]:
        k = max(1, int(seq_len * frac))
        ranked = sorted(
            self.pcrp.tokens.keys(),
            key=lambda j: self.pcrp.tokens[j].cum_attn,
            reverse=True,
        )
        keep = set(ranked[:k])
        # Always protect sinks
        keep |= set(range(min(self.baseline.num_sinks, seq_len)))
        return self._set_hbm(keep, step)

    def _snap(self, step: int, seq_len: int) -> Set[int]:
        k = max(1, int(seq_len * self.baseline.budget_frac))
        # Score = cum_attn with light pooling over blocks of 16
        block = 16
        block_scores: Dict[int, float] = {}
        for tid, m in self.pcrp.tokens.items():
            b = tid // block
            block_scores[b] = block_scores.get(b, 0.0) + m.cum_attn
        ranked_blocks = sorted(block_scores, key=block_scores.get, reverse=True)
        keep: Set[int] = set(range(min(self.baseline.num_sinks, seq_len)))
        recent = set(range(max(0, seq_len - 256), seq_len))
        keep |= recent
        for b in ranked_blocks:
            for tid in range(b * block, min((b + 1) * block, seq_len)):
                keep.add(tid)
                if len(keep) >= k:
                    return self._set_hbm(keep, step)
        return self._set_hbm(keep, step)

    def _quest_pages(self, step: int, seq_len: int) -> Set[int]:
        page = self.baseline.quest_page_size
        n_pages = max(1, (seq_len + page - 1) // page)
        keep_pages = max(1, int(n_pages * self.baseline.budget_frac))
        page_score = []
        for p in range(n_pages):
            s = 0.0
            for tid in range(p * page, min((p + 1) * page, seq_len)):
                if tid in self.pcrp.tokens:
                    s += self.pcrp.tokens[tid].cum_attn
            page_score.append((s, p))
        page_score.sort(reverse=True)
        keep: Set[int] = set()
        for _, p in page_score[:keep_pages]:
            keep |= set(range(p * page, min((p + 1) * page, seq_len)))
        keep |= set(range(min(self.baseline.num_sinks, seq_len)))
        return self._set_hbm(keep, step)

    def _kivi(self, step: int, seq_len: int) -> Set[int]:
        recent = 128
        keep = set(range(max(0, seq_len - recent), seq_len))
        keep |= set(range(min(self.baseline.num_sinks, seq_len)))
        for tid, m in self.pcrp.tokens.items():
            if tid in keep:
                m.tier = QuantTier.HBM_FP16
            else:
                m.tier = QuantTier.NVME_INT2
                m.tier_enter_step = step
        return keep
