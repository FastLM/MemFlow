"""Score SCROLLS summarization predictions on the official validation splits.

Prediction files contain id, pred, and prompt_tokens for each example.
The score matches the SCROLLS ROUGE geometric mean. Gold answers are used
only for scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import nltk
from rouge_score import rouge_scorer


TASKS = ("gov_report", "summ_screen_fd", "qmsum")
ROUGE_TYPES = ("rouge1", "rouge2", "rougeL", "rougeLsum")


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def score_task(data_path: Path, pred_path: Path, context_window: int,
               expected_examples: int = 0) -> dict:
    data = read_rows(data_path)
    predictions = read_rows(pred_path)
    grouped = {}
    for item in data:
        grouped.setdefault(item["id"], []).append(item["output"])
    ids = list(grouped)
    required = expected_examples or len(ids)
    if required > len(ids) or len(predictions) != required:
        raise ValueError(f"{pred_path}: expected {required} predictions, found {len(predictions)}")
    scorer = rouge_scorer.RougeScorer(ROUGE_TYPES, use_stemmer=False)
    totals = {key: 0.0 for key in ROUGE_TYPES}
    for index, prediction in enumerate(predictions):
        identifier = ids[index]
        if prediction.get("id") != identifier:
            raise ValueError(f"{pred_path} row {index}: ID does not match the official split")
        text = prediction.get("pred")
        tokens = prediction.get("prompt_tokens")
        if not isinstance(text, str) or not isinstance(tokens, int) or not 0 < tokens <= context_window:
            raise ValueError(f"{pred_path} row {index}: invalid prediction or prompt length")
        text = "\n".join(nltk.sent_tokenize(text))
        values = [scorer.score("\n".join(nltk.sent_tokenize(ref)), text)
                  for ref in grouped[identifier]]
        for key in ROUGE_TYPES:
            totals[key] += max(value[key].fmeasure for value in values) * 100
    raw_means = {key: total / required for key, total in totals.items()}
    means = {key: round(value, 4) for key, value in raw_means.items()}
    means["geometric_mean"] = round(
        (raw_means["rouge1"] * raw_means["rouge2"] * raw_means["rougeL"]) ** (1 / 3), 4
    )
    return {"examples": required, "scores_percent": means}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--context-window", type=int, required=True)
    parser.add_argument("--expected-per-task", type=int, default=0)
    parser.add_argument("--official-metric-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.pred_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("benchmark") != "SCROLLS"
            or manifest.get("context_window_tokens") != args.context_window
            or not set(TASKS).issubset(set(manifest.get("tasks", [])))):
        raise ValueError("SCROLLS prediction manifest does not match the requested evaluation")
    hashes = {
        name: hashlib.sha256((args.official_metric_dir / name).read_bytes()).hexdigest()
        for name in ("scrolls.py", "rouge.py")
    }
    results = {}
    for task in TASKS:
        data_path = args.data_root / task / "validation.jsonl"
        pred_path = args.pred_root / f"{task}.jsonl"
        result = score_task(data_path, pred_path,
                            args.context_window, args.expected_per_task)
        result["data_sha256"] = hashlib.sha256(data_path.read_bytes()).hexdigest()
        result["prediction_sha256"] = hashlib.sha256(pred_path.read_bytes()).hexdigest()
        results[task] = result
    report = {
        "kind": "measured_scrolls_accuracy",
        "split": "validation",
        "context_window_tokens": args.context_window,
        "selection_policy": (f"first_{args.expected_per_task}_in_official_order"
                             if args.expected_per_task else "full_validation_split"),
        "model": manifest["model"],
        "model_sha256": manifest.get("model_sha256"),
        "backend": manifest.get("backend", "transformers"),
        "precision": manifest.get("precision"),
        "quantization": manifest.get("quantization"),
        "gpu_name": manifest.get("gpu_name"),
        "max_new_tokens": manifest.get("max_new_tokens"),
        "official_metric_sha256": hashes,
        "tasks": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
