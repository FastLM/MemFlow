"""Generate SCROLLS summarization predictions from an actual model.

Use the official validation JSONL files. Each unique example ID receives one
prediction; duplicated rows, if present, are alternate references. Use
score_formal_scrolls.py after all three task files have been generated.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import transformers

from experiments.formal_protocol import (
    SCROLLS_MAX_NEW_TOKENS,
    SCROLLS_TEMPLATES,
    load_eval_tokenizer_and_model,
    normalize_prediction,
    resolve_chat_enabled,
)
from experiments.generate_formal_longbench import prepare_input, read_jsonl
from experiments.score_formal_scrolls import TASKS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--context-window", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=SCROLLS_MAX_NEW_TOKENS)
    parser.add_argument("--chat-template", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.context_window <= args.max_new_tokens or args.max_new_tokens <= 0:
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
    chat_enabled = resolve_chat_enabled(args.chat_template, args.model)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "kind": "model_prediction_run",
        "benchmark": "SCROLLS",
        "split": "validation",
        "model": args.model,
        "architecture": type(model).__name__,
        "context_window_tokens": args.context_window,
        "max_new_tokens": args.max_new_tokens,
        "chat_template": args.chat_template,
        "chat_template_enabled": chat_enabled,
        "normalize_predictions": True,
        "sliding_window_disabled": True,
        "prompt_style": "scrolls_task_instruction",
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
        rows = read_jsonl(args.data_root / task / "validation.jsonl")
        unique = []
        seen = set()
        for row in rows:
            if row["id"] not in seen:
                unique.append(row)
                seen.add(row["id"])
        if args.limit:
            unique = unique[:args.limit]
        output_path = args.out_dir / f"{task}.jsonl"
        existing = read_jsonl(output_path) if output_path.exists() else []
        if len(existing) > len(unique):
            raise ValueError(f"{output_path} has more predictions than requested")
        for index, prediction in enumerate(existing):
            if prediction.get("id") != unique[index]["id"]:
                raise ValueError(f"{output_path} row {index} does not match source data")
        with output_path.open("a", encoding="utf-8") as output:
            for row in unique[len(existing):]:
                ids = prepare_input(tokenizer, SCROLLS_TEMPLATES[task], row, task,
                                    args.context_window - args.max_new_tokens,
                                    use_chat=chat_enabled).to(args.device)
                started = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(
                        input_ids=ids, attention_mask=torch.ones_like(ids),
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False, num_beams=1, use_cache=True,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                raw = tokenizer.decode(generated[0, ids.shape[1]:],
                                       skip_special_tokens=True)
                prediction = {
                    "id": row["id"],
                    "pred": normalize_prediction(task, raw),
                    "pred_raw": raw,
                    "prompt_tokens": ids.shape[1],
                    "generated_tokens": generated.shape[1] - ids.shape[1],
                    "seconds": round(time.perf_counter() - started, 4),
                }
                output.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                output.flush()
        print(f"{task}: {len(unique)} predictions in {output_path}", flush=True)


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
