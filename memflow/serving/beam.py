"""Beam search serving with a shared MemFlow phase label.

Greedy vs beam (beam=4) does not change the phase structure materially.
Beam inflates KV by beam_width under Full-KV; MemFlow applies PCRP per beam
with a **shared phase label from the best beam's entropy**, keeping footprint
within ≈1.15× of the greedy MemFlow baseline at matched G.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from memflow.config import GenerationPhase, MemFlowConfig
from memflow.controller import MemFlowController
from memflow.phase import AttentionEntropyPhaseDetector


@dataclass
class BeamState:
    token_ids: List[int]
    logprob: float
    cache_index: int  # which per-beam PCRP / KV slot


@dataclass
class BeamStepResult:
    phase: GenerationPhase
    best_beam: int
    entropy_best: float
    beams: List[BeamState]
    hbm_tokens_total: int
    hbm_tokens_per_beam: List[int]


class BeamMemFlowController:
    """Multi-beam decode with one shared AEPD phase from the best beam.

    Design:
      - Each beam owns a KV / PCRP resident set (independent eviction scores).
      - AEPD runs only on the best beam's attention entropy each step.
      - The resulting phase φ is broadcast to all beams' PCRP budgets.
      - PPM prefetch uses the shared phase + best-beam features.
    """

    def __init__(
        self,
        config: Optional[MemFlowConfig] = None,
        *,
        beam_width: int = 4,
        num_layers: int = 32,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        device: str = "cpu",
    ) -> None:
        self.cfg = config or MemFlowConfig()
        self.beam_width = beam_width
        self.device = device
        # Shared phase detector
        self.aepd = AttentionEntropyPhaseDetector(self.cfg)
        # Per-beam controllers (retention only; AEPD overridden)
        self.beams: List[MemFlowController] = [
            MemFlowController(
                self.cfg,
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                device=device,
            )
            for _ in range(beam_width)
        ]
        self.states: List[BeamState] = []
        self._prompt_len = 0
        self.shared_phase = GenerationPhase.CONTEXT_SCAN

    def reset(self) -> None:
        self.aepd.reset()
        for b in self.beams:
            b.reset()
        self.states.clear()
        self.shared_phase = GenerationPhase.CONTEXT_SCAN
        self._prompt_len = 0

    def prefill(self, prompt_ids: Sequence[int]) -> None:
        """Initialize all beams with the same prompt prefix."""
        self.reset()
        self._prompt_len = len(prompt_ids)
        for i, ctrl in enumerate(self.beams):
            ctrl.on_prefill(self._prompt_len)
            self.states.append(
                BeamState(token_ids=list(prompt_ids), logprob=0.0, cache_index=i)
            )

    @property
    def phase(self) -> GenerationPhase:
        return self.shared_phase

    def step_with_attentions(
        self,
        attentions: Sequence[np.ndarray | torch.Tensor],
        next_logits: torch.Tensor,
        *,
        step: int,
    ) -> BeamStepResult:
        """Advance one decode step.

        Args:
            attentions: length = beam_width; each (L,H,S) or (H,S) for that beam
            next_logits: (beam_width, vocab) log-softmax or raw logits
            step: absolute decode step (prompt_len + t)
        """
        if len(attentions) != self.beam_width:
            raise ValueError("attentions must cover all beams")
        if next_logits.dim() != 2 or next_logits.size(0) != self.beam_width:
            raise ValueError("next_logits must be (beam, vocab)")

        # Best beam by cumulative logprob
        best_i = max(range(self.beam_width), key=lambda i: self.states[i].logprob)
        attn_best = attentions[best_i]
        if isinstance(attn_best, torch.Tensor):
            attn_np = attn_best.detach().float().cpu().numpy()
        else:
            attn_np = np.asarray(attn_best)

        e_t = AttentionEntropyPhaseDetector.macro_entropy_from_attention(
            attn_np, step=max(step, 2)
        )
        phase, fired = self.aepd.update(e_t, step)
        self.shared_phase = phase

        # Broadcast shared phase; PCRP per beam, PPM only on best beam
        hbm_per: List[int] = []
        for i, ctrl in enumerate(self.beams):
            ctrl.cache.aepd.state.transitions = self.aepd.state.transitions
            ctrl.cache.step_with_fixed_phase(
                step,
                attentions[i],
                phase,
                entropy=e_t,
                fired=fired and (i == best_i),
                run_ppm=(i == best_i),
                token_id=step - 1,
            )
            hbm_per.append(len(ctrl.cache.pcrp.hbm_set()))

        # Expand beams
        log_probs = F.log_softmax(next_logits.float(), dim=-1)
        candidates: List[Tuple[float, int, int]] = []  # (new_lp, beam_i, token)
        for i in range(self.beam_width):
            topk = torch.topk(log_probs[i], k=self.beam_width)
            for val, tok in zip(topk.values.tolist(), topk.indices.tolist()):
                candidates.append((self.states[i].logprob + val, i, int(tok)))
        candidates.sort(reverse=True, key=lambda x: x[0])
        new_states: List[BeamState] = []
        for rank, (lp, src, tok) in enumerate(candidates[: self.beam_width]):
            prev = self.states[src]
            new_states.append(
                BeamState(
                    token_ids=prev.token_ids + [tok],
                    logprob=lp,
                    cache_index=rank,  # reassigned after prune
                )
            )
        self.states = new_states

        return BeamStepResult(
            phase=phase,
            best_beam=best_i,
            entropy_best=e_t,
            beams=list(self.states),
            hbm_tokens_total=sum(hbm_per),
            hbm_tokens_per_beam=hbm_per,
        )

    def shared_prefix_hbm(self) -> int:
        """Tokens in [0, prompt_len) kept by the best beam (shared prefix KV)."""
        if not self.beams:
            return 0
        best_i = max(range(len(self.states)), key=lambda i: self.states[i].logprob) if self.states else 0
        hbm = self.beams[best_i].cache.pcrp.hbm_set()
        return sum(1 for t in hbm if t < self._prompt_len)

    def divergent_suffix_hbm(self) -> int:
        """Per-beam HBM tokens beyond the prompt (beam-private suffixes)."""
        total = 0
        for ctrl in self.beams:
            total += sum(1 for t in ctrl.cache.pcrp.hbm_set() if t >= self._prompt_len)
        return total

    def effective_hbm_tokens(self) -> int:
        """Shared prefix once + private suffixes — not beam_width × full cache."""
        return self.shared_prefix_hbm() + self.divergent_suffix_hbm()

    def footprint_ratio_vs_greedy(self, greedy_hbm: int) -> float:
        """Effective HBM / greedy_HBM — paper reports ≈1.15× at beam=4."""
        return self.effective_hbm_tokens() / max(greedy_hbm, 1)
