"""DuoAttention × MemFlow composition.

DuoAttention classifies heads as retrieval (need full KV history) vs streaming
(need only a window). MemFlow's PCRP score can be computed per-head and
composed with that classification; phase budgets may differ by head type:

  M_retr(φ)  — expanded (retrieval heads keep more history)
  M_stream(φ)— contracted (streaming heads follow sink+window)

Preliminary experiments in the paper: combining MemFlow with DuoAttention's
head classifier reduces KV footprint by an additional ~18% on top of MemFlow.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

import numpy as np

from memflow.config import GenerationPhase, MemFlowConfig
from memflow.retention import PhaseConditionedRetentionPolicy


@dataclass
class DuoAttentionConfig:
    """Head-type fractions and per-type budget multipliers."""

    retrieval_frac: float = 0.25  # fraction of KV heads that are retrieval
    # Extra budget vs PCRP phase budget for retrieval heads
    retrieval_budget_mul: Dict[GenerationPhase, float] = field(
        default_factory=lambda: {
            GenerationPhase.CONTEXT_SCAN: 1.0,
            GenerationPhase.REASONING: 1.15,
            GenerationPhase.SYNTHESIS: 1.40,  # keep evidence anchors
        }
    )
    # Streaming heads: tighter than PCRP
    streaming_budget_mul: Dict[GenerationPhase, float] = field(
        default_factory=lambda: {
            GenerationPhase.CONTEXT_SCAN: 0.70,
            GenerationPhase.REASONING: 0.55,
            GenerationPhase.SYNTHESIS: 0.40,
        }
    )
    streaming_window: int = 512
    num_sinks: int = 4


@dataclass
class DuoPhaseBudget:
    phase: GenerationPhase
    retrieval_k: int
    streaming_k: int
    total_unique_k: int


class DuoHeadClassifier:
    """Assign retrieval vs streaming labels to KV heads.

    Production systems load offline-calibrated head IDs; here we support
    explicit lists or a deterministic fraction split.
    """

    def __init__(
        self,
        num_kv_heads: int,
        retrieval_heads: Optional[Sequence[int]] = None,
        retrieval_frac: float = 0.25,
    ) -> None:
        self.num_kv_heads = num_kv_heads
        if retrieval_heads is not None:
            self.retrieval: Set[int] = set(int(h) for h in retrieval_heads)
        else:
            n = max(1, int(round(num_kv_heads * retrieval_frac)))
            self.retrieval = set(range(n))
        self.streaming: Set[int] = set(range(num_kv_heads)) - self.retrieval

    def is_retrieval(self, head: int) -> bool:
        return head in self.retrieval


def compose_duo_scores(
    pcrp: PhaseConditionedRetentionPolicy,
    phase: GenerationPhase,
    step: int,
    *,
    head_attn: Optional[np.ndarray] = None,
    classifier: Optional[DuoHeadClassifier] = None,
    duo_cfg: Optional[DuoAttentionConfig] = None,
) -> Dict[str, Dict[int, float]]:
    """Per-head-type token scores.

    If ``head_attn`` is provided with shape (H, S), retrieval scores use the
    mean over retrieval heads and streaming over streaming heads; otherwise
    both fall back to the shared PCRP ``score_φ``.
    """
    duo_cfg = duo_cfg or DuoAttentionConfig()
    scores_shared = {
        tid: pcrp.score(tid, phase, step) for tid in pcrp.tokens if pcrp.tokens[tid].tier.value != "evicted"
    }
    if head_attn is None or classifier is None:
        return {"retrieval": scores_shared, "streaming": dict(scores_shared)}

    H, S = head_attn.shape
    retr = sorted(classifier.retrieval)
    stream = sorted(classifier.streaming)

    def mass_for(heads: List[int]) -> np.ndarray:
        if not heads:
            return head_attn.mean(axis=0)
        return head_attn[heads].mean(axis=0)

    m_r = mass_for(retr)
    m_s = mass_for(stream)
    # Blend PCRP score with head-type attention mass
    out_r: Dict[int, float] = {}
    out_s: Dict[int, float] = {}
    for tid, base in scores_shared.items():
        a_r = float(m_r[tid]) if tid < S else 0.0
        a_s = float(m_s[tid]) if tid < S else 0.0
        out_r[tid] = 0.5 * base + 0.5 * a_r
        out_s[tid] = 0.5 * base + 0.5 * a_s
    return {"retrieval": out_r, "streaming": out_s}


def duo_budgets(
    cfg: MemFlowConfig,
    duo_cfg: DuoAttentionConfig,
    phase: GenerationPhase,
    seq_len: int,
) -> DuoPhaseBudget:
    """Compute per-type HBM token budgets for the current phase."""
    base = cfg.hbm_budget_tokens(phase, seq_len)
    k_r = max(1, int(base * duo_cfg.retrieval_budget_mul[phase]))
    k_s = max(
        duo_cfg.num_sinks + 1,
        int(base * duo_cfg.streaming_budget_mul[phase]),
    )
    # Unique union upper bound (streaming window + retrieval top-k)
    total = min(seq_len, k_r + min(k_s, duo_cfg.streaming_window + duo_cfg.num_sinks))
    return DuoPhaseBudget(
        phase=phase,
        retrieval_k=k_r,
        streaming_k=k_s,
        total_unique_k=total,
    )


def select_duo_resident(
    scores: Dict[str, Dict[int, float]],
    budgets: DuoPhaseBudget,
    *,
    seq_len: int,
    duo_cfg: Optional[DuoAttentionConfig] = None,
) -> Set[int]:
    """Union of top-k retrieval tokens and sink+window streaming tokens."""
    duo_cfg = duo_cfg or DuoAttentionConfig()
    retr = scores["retrieval"]
    top_r = set(
        sorted(retr, key=retr.get, reverse=True)[: budgets.retrieval_k]
    )
    sinks = set(range(min(duo_cfg.num_sinks, seq_len)))
    window = set(range(max(0, seq_len - duo_cfg.streaming_window), seq_len))
    # Streaming also keeps a small top-score set inside its budget
    stream_scores = scores["streaming"]
    top_s = set(
        sorted(stream_scores, key=stream_scores.get, reverse=True)[
            : max(0, budgets.streaming_k - len(sinks) - len(window))
        ]
    )
    return top_r | sinks | window | top_s
