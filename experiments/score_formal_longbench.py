"""Score complete model predictions using the official LongBench metrics.

The prediction directory must contain one JSONL file per non-Chinese task.
Each row needs ``_id``, ``pred``, and ``prompt_tokens``. Rows must follow the
official data order and cover either the full task or the requested fixed
number of examples. This script never generates answers from ground truth.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

from experiments.formal_audit import NON_CHINESE_TASKS


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def official_scorer(code_dir: Path):
    eval_path = code_dir / "eval.py"
    metrics_path = code_dir / "metrics.py"
    if not eval_path.exists() or not metrics_path.exists():
        raise FileNotFoundError("Download eval.py and metrics.py from the official THUDM/LongBench repository")
    # The official module imports jieba for Chinese-only metrics. This runner
    # scores the 16 non-Chinese tasks, so it can load without that dependency.
    if "jieba" not in sys.modules:
        try:
            import jieba  # noqa: F401
        except ImportError:
            sys.modules["jieba"] = types.ModuleType("jieba")
    sys.path.insert(0, str(code_dir.resolve()))
    spec = importlib.util.spec_from_file_location("longbench_official_eval", eval_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {eval_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hashes = {name: hashlib.sha256((code_dir / name).read_bytes()).hexdigest()
              for name in ("eval.py", "metrics.py")}
    return module.scorer, hashes


def score(data_dir: Path, prediction_dir: Path, code_dir: Path,
          context_window: int, expected_per_task: int) -> dict:
    scorer, hashes = official_scorer(code_dir)
    manifest = json.loads((prediction_dir / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("context_window_tokens") != context_window
            or not set(NON_CHINESE_TASKS).issubset(set(manifest.get("tasks", [])))):
        raise ValueError("LongBench prediction manifest does not cover the requested evaluation")
    task_scores = {}
    task_counts = {}
    source_hashes = {}
    for task in NON_CHINESE_TASKS:
        data = rows(data_dir / f"{task}.jsonl")
        predictions = rows(prediction_dir / f"{task}.jsonl")
        required = expected_per_task or len(data)
        if len(predictions) != required:
            raise ValueError(f"{task}: expected {required} predictions, found {len(predictions)}")
        if required > len(data):
            raise ValueError(f"{task}: requested {required} examples, dataset contains {len(data)}")
        for index, (truth, prediction) in enumerate(zip(data, predictions)):
            if prediction.get("_id") != truth.get("_id"):
                raise ValueError(f"{task} row {index}: prediction ID does not match official data")
            if not isinstance(prediction.get("pred"), str):
                raise ValueError(f"{task} row {index}: pred must be a string")
            tokens = prediction.get("prompt_tokens")
            if not isinstance(tokens, int) or not 0 < tokens <= context_window:
                raise ValueError(f"{task} row {index}: invalid prompt_tokens for {context_window}-token window")
        task_scores[task] = scorer(
            task,
            [prediction["pred"] for prediction in predictions],
            [truth["answers"] for truth in data[:required]],
            data[0].get("all_classes"),
        )
        task_counts[task] = required
        source_hashes[task] = {
            "data_sha256": hashlib.sha256((data_dir / f"{task}.jsonl").read_bytes()).hexdigest(),
            "prediction_sha256": hashlib.sha256((prediction_dir / f"{task}.jsonl").read_bytes()).hexdigest(),
        }
    return {
        "kind": "measured_longbench_accuracy",
        "context_window_tokens": context_window,
        "selection_policy": (f"first_{expected_per_task}_in_official_order"
                             if expected_per_task else "full_official_split"),
        "model": manifest["model"],
        "backend": manifest.get("backend", "transformers"),
        "precision": manifest.get("precision"),
        "quantization": manifest.get("quantization"),
        "num_beams": manifest.get("num_beams", 1),
        "model_sha256": manifest.get("model_sha256"),
        "examples_per_task": task_counts,
        "task_scores_percent": task_scores,
        "macro_average_percent": round(sum(task_scores.values()) / len(task_scores), 2),
        "official_metric_sha256": hashes,
        "source_sha256": source_hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--official-code-dir", type=Path, required=True)
    parser.add_argument("--context-window", type=int, required=True)
    parser.add_argument("--expected-per-task", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.data_dir, args.pred_dir, args.official_code_dir,
                   args.context_window, args.expected_per_task)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
