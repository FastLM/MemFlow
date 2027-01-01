"""Generate predictions for official RULER retrieval validation files.

The data must first be created by prepare_formal_ruler.py with the exact
tokenizer and context length of the evaluated model. Prompts keep the
official answer prefix. If a prompt would leave too little room for the
task generation budget, the tail of the prompt is retained.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import transformers

from experiments.formal_protocol import (
    fit_prompt_ids,
    load_eval_tokenizer_and_model,
    ruler_generation_limit,
)
from experiments.score_formal_ruler import RETRIEVAL_TASKS, read_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--context-window", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=None,
                        help="optional override; multi-value/query tasks use at least 256")
    parser.add_argument("--tasks", nargs="+", choices=RETRIEVAL_TASKS,
                        default=list(RETRIEVAL_TASKS))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        parser.error("max-new-tokens must be positive")
    max_generation = max(ruler_generation_limit(task, args.max_new_tokens)
                         for task in args.tasks)
    if args.context_window <= max_generation:
        parser.error("context window must exceed positive max-new-tokens")
    if args.limit < 0:
        parser.error("limit must be nonnegative")
    tokenizer, model, config = load_eval_tokenizer_and_model(args.model, args.device)
    native_window = getattr(config, "max_position_embeddings", None)
    if native_window is not None and args.context_window > native_window:
        parser.error(
            f"requested {args.context_window} tokens, model config supports {native_window}; "
            "select a validated long-context model or extension"
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data_manifest = args.data_root / "manifest.json"
    if not data_manifest.exists():
        raise FileNotFoundError("RULER data manifest is required")
    data_config = json.loads(data_manifest.read_text(encoding="utf-8"))
    if data_config.get("context_window_tokens") != args.context_window:
        raise ValueError("RULER data context length differs from prediction run")
    if not set(args.tasks).issubset(set(data_config.get("tasks", []))):
        raise ValueError("RULER data manifest does not contain every requested task")
    if Path(args.model).exists() and Path(args.model).resolve() != Path(
        data_config["tokenizer_path"]
    ).resolve():
        raise ValueError("RULER data must be generated with the evaluated model tokenizer")
    manifest = {
        "kind": "model_prediction_run",
        "benchmark": "RULER retrieval",
        "model": args.model,
        "architecture": type(model).__name__,
        "context_window_tokens": args.context_window,
        "max_new_tokens": args.max_new_tokens,
        "sliding_window_disabled": True,
        "reserve_generation_budget": True,
        "data_manifest": data_config,
        "tasks": args.tasks,
        "limit_per_task": args.limit,
        "device": args.device,
        "precision": "fp16" if args.device == "cuda" else "fp32",
        "gpu_name": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    manifest_path = args.out_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"{args.out_dir} belongs to a different prediction run")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for task in args.tasks:
        data = read_rows(args.data_root / task / "validation.jsonl")
        if args.limit:
            data = data[:args.limit]
        output_path = args.out_dir / f"{task}.jsonl"
        existing = read_rows(output_path) if output_path.exists() else []
        if len(existing) > len(data):
            raise ValueError(f"{output_path} has more predictions than requested")
        for position, prediction in enumerate(existing):
            if prediction.get("index") != data[position]["index"]:
                raise ValueError(f"{output_path} row {position} does not match source data")
        with output_path.open("a", encoding="utf-8") as output:
            task_limit = ruler_generation_limit(task, args.max_new_tokens)
            for row in data[len(existing):]:
                prompt = row["input"] + row.get("answer_prefix", "")
                token_ids = tokenizer(prompt, add_special_tokens=False).input_ids
                token_ids = fit_prompt_ids(token_ids, args.context_window - task_limit)
                ids = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(args.device)
                started = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(
                        input_ids=ids, attention_mask=torch.ones_like(ids),
                        max_new_tokens=task_limit,
                        do_sample=False, num_beams=1, use_cache=True,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                prediction = {
                    "index": row["index"],
                    "pred": tokenizer.decode(generated[0, ids.shape[1]:],
                                             skip_special_tokens=True),
                    "prompt_tokens": ids.shape[1],
                    "generated_tokens": generated.shape[1] - ids.shape[1],
                    "seconds": round(time.perf_counter() - started, 4),
                }
                output.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                output.flush()
        print(f"{task}: {len(data)} predictions in {output_path}", flush=True)


if __name__ == "__main__":
    import ctypes
    import sys

    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
