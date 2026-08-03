"""Unified benchmark runner for LongBench / RULER / SCROLLS.

Runs a MemFlow (or baseline) retention policy over each example's decode
trace. When no HF model is provided, uses a synthetic generation oracle that
echoes the gold answer after a phase-structured attention trajectory — enough
to exercise the retention stack and metrics end-to-end.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from memflow.config import GenerationPhase, MemFlowConfig
from memflow.controller import MemFlowController
from memflow.eval.baselines import BaselineKind, BaselinePolicy
from memflow.eval.datasets import Example, synthetic_suite
from memflow.eval.metrics import (
    aggregate_longbench,
    exact_match,
    mean,
    rouge_l,
    token_f1,
)


@dataclass
class ExampleResult:
    example_id: str
    benchmark: str
    task: str
    score: float
    metric: str
    phase_final: int
    hbm_tokens: int
    footprint_bytes: float
    decode_ms: float
    gen_text: str
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalResult:
    method: str
    benchmark: str
    aggregate: float
    n: int
    per_task: Dict[str, float] = field(default_factory=dict)
    examples: List[ExampleResult] = field(default_factory=list)
    throughput_tok_s: float = 0.0
    peak_hbm_bytes: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


GenerateFn = Callable[[Example, int], str]


class BenchmarkRunner:
    """Evaluate retention methods on LongBench / RULER / SCROLLS examples."""

    def __init__(
        self,
        config: Optional[MemFlowConfig] = None,
        *,
        method: BaselineKind | str = BaselineKind.MEMFLOW,
        gen_len: int = 128,
        prompt_tokens: int = 1024,
        device: str = "cpu",
        generate_fn: Optional[GenerateFn] = None,
    ) -> None:
        self.cfg = config or MemFlowConfig()
        self.method = BaselineKind(method)
        self.gen_len = gen_len
        self.prompt_tokens = prompt_tokens
        self.device = device
        self.generate_fn = generate_fn or self._oracle_generate
        self.ctrl = MemFlowController(
            self.cfg,
            num_layers=4,
            num_kv_heads=4,
            head_dim=32,
            device=device,
        )

    @staticmethod
    def _oracle_generate(ex: Example, gen_len: int) -> str:
        """Echo gold answer (synthetic accuracy upper bound for smoke runs)."""
        if not ex.answers:
            return ""
        ans = ex.answers[0]
        # Pad / trim to approx gen_len words for length sweeps
        words = ans.split()
        if len(words) < max(1, gen_len // 8):
            words = words + ["."] * (max(1, gen_len // 8) - len(words))
        return " ".join(words[: max(1, gen_len // 4)])

    def _score(self, ex: Example, pred: str) -> tuple[float, str]:
        if ex.benchmark == "scrolls" or ex.task.lower() in {
            "gov_report",
            "govreport",
            "summ_screen_fd",
            "summscreenfd",
            "qmsum",
        }:
            scores = [rouge_l(pred, a) for a in ex.answers] or [0.0]
            return max(scores), "rouge_l"
        if ex.benchmark == "ruler":
            scores = [exact_match(pred, a) for a in ex.answers] or [0.0]
            # soft credit via F1 if EM fails
            if max(scores) == 0.0:
                scores = [token_f1(pred, a) for a in ex.answers]
            return max(scores), "em/f1"
        scores = [token_f1(pred, a) for a in ex.answers] or [0.0]
        # summarization-like LongBench tasks
        if "gov" in ex.task.lower() or "summ" in ex.task.lower():
            scores = [rouge_l(pred, a) for a in ex.answers] or [0.0]
            return max(scores), "rouge_l"
        return max(scores), "f1"

    def _run_policy_trace(self, prompt_len: int, gen_len: int) -> Dict[str, float]:
        """Drive AEPD/PCRP (or baseline) over a synthetic attention episode."""
        if self.method == BaselineKind.MEMFLOW:
            traces = self.ctrl.run_synthetic_episode(
                prompt_len, gen_len, seed=prompt_len + gen_len
            )
            last = traces[-1]
            fp = sum(last.footprint.values())
            return {
                "phase": float(int(last.phase)),
                "hbm_tokens": float(last.hbm_tokens),
                "footprint": fp,
            }

        # Baseline path: replay entropy schedule through BaselinePolicy
        from memflow.controller import _default_entropy_schedule, _synthetic_attention

        policy = BaselinePolicy(self.method, self.cfg)
        policy.reset()
        policy.register(list(range(prompt_len)), step=0)
        sched = _default_entropy_schedule(gen_len)
        rng = np.random.default_rng(0)
        hbm = prompt_len
        fp = float(prompt_len)
        phase = GenerationPhase.CONTEXT_SCAN
        for i in range(gen_len):
            step = prompt_len + i + 1
            policy.register([prompt_len + i], step=step)
            # coarse phase from schedule index
            if i > 0.5 * gen_len:
                phase = GenerationPhase.SYNTHESIS
            elif i > 0.16 * gen_len:
                phase = GenerationPhase.REASONING
            attn = _synthetic_attention(
                step,
                float(sched[i]),
                phase_hint=phase,
                rng=rng,
                num_layers=2,
                num_heads=2,
            )
            mass = attn.mean(axis=(0, 1))
            policy.observe(mass, step)
            kept = policy.apply(step, step, phase)
            hbm = len(kept)
            fp = float(hbm)  # relative units
        return {"phase": float(int(phase)), "hbm_tokens": float(hbm), "footprint": fp}

    def evaluate_examples(
        self,
        examples: Sequence[Example],
        *,
        benchmark: str,
    ) -> EvalResult:
        per_task_scores: Dict[str, List[float]] = {}
        results: List[ExampleResult] = []
        peak_hbm = 0.0
        total_tok = 0
        t0 = time.perf_counter()

        for ex in examples:
            # Approximate prompt length from context size
            prompt_len = max(
                64,
                min(self.prompt_tokens, max(64, len(ex.context.split()) // 2)),
            )
            if ex.meta.get("context_length"):
                # For RULER, use a capped token budget proxy for the policy
                prompt_len = min(self.prompt_tokens, max(256, int(ex.meta["context_length"]) // 64))

            self.ctrl.reset()
            t1 = time.perf_counter()
            stats = self._run_policy_trace(prompt_len, self.gen_len)
            decode_ms = (time.perf_counter() - t1) * 1e3
            pred = self.generate_fn(ex, self.gen_len)
            score, metric = self._score(ex, pred)

            peak_hbm = max(peak_hbm, stats["footprint"])
            total_tok += self.gen_len
            per_task_scores.setdefault(ex.task, []).append(score)
            results.append(
                ExampleResult(
                    example_id=ex.example_id,
                    benchmark=ex.benchmark,
                    task=ex.task,
                    score=score,
                    metric=metric,
                    phase_final=int(stats["phase"]),
                    hbm_tokens=int(stats["hbm_tokens"]),
                    footprint_bytes=float(stats["footprint"]),
                    decode_ms=decode_ms,
                    gen_text=pred,
                    meta=dict(ex.meta),
                )
            )

        elapsed = max(time.perf_counter() - t0, 1e-9)
        task_means = {t: mean(v) for t, v in per_task_scores.items()}
        if benchmark == "longbench":
            agg = aggregate_longbench(task_means)
        else:
            agg = mean(task_means.values()) if task_means else 0.0

        return EvalResult(
            method=self.method.value,
            benchmark=benchmark,
            aggregate=agg,
            n=len(results),
            per_task=task_means,
            examples=results,
            throughput_tok_s=total_tok / elapsed,
            peak_hbm_bytes=peak_hbm,
        )

    def evaluate_synthetic(self, seed: int = 0) -> Dict[str, EvalResult]:
        suite = synthetic_suite(seed=seed)
        return {
            "longbench": self.evaluate_examples(suite["longbench"], benchmark="longbench"),
            "ruler": self.evaluate_examples(suite["ruler"], benchmark="ruler"),
            "scrolls": self.evaluate_examples(suite["scrolls"], benchmark="scrolls"),
        }


def save_results(results: Dict[str, EvalResult], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v.to_dict() for k, v in results.items()}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
