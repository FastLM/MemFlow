"""Inventory official LongBench files and estimate the GPU memory floor.

This is a prerequisite check, not an accuracy benchmark. The memory figure
includes model weights and KV cache only; actual peak use will be higher.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


NON_CHINESE_TASKS = (
    "narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa",
    "musique", "gov_report", "qmsum", "multi_news", "trec", "triviaqa",
    "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p",
)


def inventory(root: Path) -> dict[str, int | None]:
    counts = {}
    for task in NON_CHINESE_TASKS:
        path = root / f"{task}.jsonl"
        counts[task] = sum(1 for line in path.open(encoding="utf-8") if line.strip()) if path.exists() else None
    return counts


def memory_floor_gib(context_tokens: int, batch: int) -> dict[str, float]:
    # Llama 3 8B: 32 layers, 8 KV heads, 128 dimensions per head.
    bytes_per_token = 32 * 8 * 128 * 2 * 2
    weights = 8_000_000_000 * 2 / 2**30
    kv = context_tokens * batch * bytes_per_token / 2**30
    return {"weights_fp16_gib": round(weights, 2), "kv_fp16_gib": round(kv, 2),
            "minimum_total_gib": round(weights + kv, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--longbench-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tasks = inventory(args.longbench_root)
    report = {
        "kind": "prerequisite_audit_not_benchmark_results",
        "longbench_non_chinese_task_counts": tasks,
        "longbench_total_examples": sum(n or 0 for n in tasks.values()),
        "missing_longbench_tasks": [task for task, n in tasks.items() if n is None],
        "llama3_8b_fp16_memory_floor": {
            f"context_{length}_batch_{batch}": memory_floor_gib(length, batch)
            for length, batch in ((8192, 1), (32768, 1), (65536, 1),
                                  (65536, 8), (131072, 1), (131072, 8))
        },
        "memory_caveat": "Excludes attention intermediates, activations, CUDA workspace, and overhead.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
