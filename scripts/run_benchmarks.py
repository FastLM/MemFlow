#!/usr/bin/env python3
"""Run LongBench / RULER / SCROLLS eval (synthetic or on-disk datasets)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from memflow.config import MemFlowConfig
from memflow.eval.baselines import BaselineKind
from memflow.eval.datasets import load_longbench, load_ruler, load_scrolls, synthetic_suite
from memflow.eval.runner import BenchmarkRunner, save_results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--method",
        default="memflow",
        choices=[k.value for k in BaselineKind],
    )
    p.add_argument("--synthetic", action="store_true", help="Use built-in fixtures")
    p.add_argument("--longbench-root", type=str, default="")
    p.add_argument("--ruler-root", type=str, default="")
    p.add_argument("--scrolls-root", type=str, default="")
    p.add_argument("--gen-len", type=int, default=128)
    p.add_argument("--prompt-tokens", type=int, default=1024)
    p.add_argument("--max-examples", type=int, default=0)
    p.add_argument("--out", type=str, default="results/benchmarks.json")
    args = p.parse_args()

    cfg = MemFlowConfig(m_max_tokens=args.prompt_tokens)
    runner = BenchmarkRunner(
        cfg,
        method=args.method,
        gen_len=args.gen_len,
        prompt_tokens=args.prompt_tokens,
    )
    max_ex = args.max_examples or None

    if args.synthetic or not any(
        [args.longbench_root, args.ruler_root, args.scrolls_root]
    ):
        results = runner.evaluate_synthetic()
    else:
        results = {}
        if args.longbench_root:
            ex = load_longbench(args.longbench_root, max_examples=max_ex)
            results["longbench"] = runner.evaluate_examples(ex, benchmark="longbench")
        if args.ruler_root:
            ex = load_ruler(args.ruler_root, max_examples=max_ex)
            results["ruler"] = runner.evaluate_examples(ex, benchmark="ruler")
        if args.scrolls_root:
            ex = load_scrolls(args.scrolls_root, max_examples=max_ex)
            results["scrolls"] = runner.evaluate_examples(ex, benchmark="scrolls")

    save_results(results, args.out)
    summary = {
        k: {
            "aggregate": v.aggregate,
            "n": v.n,
            "per_task": v.per_task,
            "throughput_tok_s": v.throughput_tok_s,
        }
        for k, v in results.items()
    }
    print(json.dumps({"method": args.method, **summary}, indent=2))
    print(f"Wrote {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
