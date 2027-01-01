"""Generate supplementary SCROLLS predictions with a local GGUF server."""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

from experiments.formal_protocol import (
    SCROLLS_MAX_NEW_TOKENS,
    SCROLLS_TEMPLATES,
    normalize_prediction,
    resolve_chat_enabled,
)
from experiments.generate_formal_longbench import read_jsonl
from experiments.generate_formal_longbench_gguf import LlamaServer, file_sha256, prepare_tokens
from experiments.score_formal_scrolls import TASKS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--model-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--context-window", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=SCROLLS_MAX_NEW_TOKENS)
    parser.add_argument("--chat-template", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.context_window <= args.max_new_tokens + 16:
        parser.error("context window must exceed generation length and safety margin")
    if args.limit < 0:
        parser.error("limit must be nonnegative")
    server = LlamaServer(args.server)
    server_ctx = server.props.get("n_ctx", server.props.get("default_generation_settings", {}).get("n_ctx"))
    if server_ctx is None or int(server_ctx) < args.context_window:
        raise ValueError("Server context is below the requested window")
    chat_enabled = resolve_chat_enabled(args.chat_template, args.model_file)
    manifest = {
        "kind": "quantized_model_prediction_run",
        "benchmark": "SCROLLS",
        "split": "validation",
        "model": args.model_file.name,
        "model_sha256": file_sha256(args.model_file),
        "backend": "llama.cpp server",
        "quantization": "Q4_K_M",
        "context_window_tokens": args.context_window,
        "max_new_tokens": args.max_new_tokens,
        "chat_template": args.chat_template,
        "chat_template_enabled": chat_enabled,
        "normalize_predictions": True,
        "prompt_style": "scrolls_task_instruction",
        "tasks": args.tasks,
        "limit_per_task": args.limit,
        "server_context_tokens": server_ctx,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Output directory belongs to a different prediction run")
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
            raise ValueError("More predictions than requested")
        for index, prediction in enumerate(existing):
            if prediction.get("id") != unique[index]["id"]:
                raise ValueError("Existing prediction order differs from official data")
        with output_path.open("a", encoding="utf-8") as output:
            for row in unique[len(existing):]:
                prompt = SCROLLS_TEMPLATES[task].format(input=row["input"])
                tokens = prepare_tokens(
                    server, prompt, task,
                    args.context_window - args.max_new_tokens - 16,
                    use_chat=chat_enabled,
                )
                started = time.perf_counter()
                response = server.complete(tokens, args.max_new_tokens)
                if response.get("truncated"):
                    raise ValueError(f"{task} {row['id']}: server truncated the context")
                evaluated = response.get("tokens_evaluated")
                if evaluated is not None and evaluated != len(tokens):
                    raise ValueError(f"{task} {row['id']}: server evaluated fewer tokens")
                raw = response["content"]
                prediction = {
                    "id": row["id"],
                    "pred": normalize_prediction(task, raw),
                    "pred_raw": raw,
                    "prompt_tokens": len(tokens),
                    "generated_tokens": response.get("tokens_predicted"),
                    "seconds": round(time.perf_counter() - started, 4),
                }
                output.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                output.flush()
        print(f"{task}: {len(unique)} predictions in {output_path}", flush=True)


if __name__ == "__main__":
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
