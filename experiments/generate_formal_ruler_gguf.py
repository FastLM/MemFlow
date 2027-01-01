"""Generate official RULER retrieval predictions with a local GGUF server.

The data must be prepared with a tokenizer verified against the GGUF server.
Prompts use the official template and answer prefix. A tail-only truncation
reserves enough room for the task-specific generation limit.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

from experiments.formal_protocol import fit_prompt_ids, ruler_generation_limit
from experiments.generate_formal_longbench_gguf import LlamaServer, file_sha256
from experiments.score_formal_ruler import RETRIEVAL_TASKS, read_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--model-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--context-window", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--tasks", nargs="+", choices=RETRIEVAL_TASKS,
                        default=list(RETRIEVAL_TASKS))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        parser.error("max-new-tokens must be positive")
    if args.limit < 0:
        parser.error("limit must be nonnegative")
    largest_generation = max(ruler_generation_limit(task, args.max_new_tokens)
                             for task in args.tasks)
    if args.context_window <= largest_generation + 16:
        parser.error("context window must exceed generation length and safety margin")

    server = LlamaServer(args.server)
    settings = server.props.get("default_generation_settings", {})
    server_ctx = server.props.get("n_ctx", settings.get("n_ctx"))
    if server_ctx is None or int(server_ctx) < args.context_window:
        raise ValueError("Server context is unavailable or below the requested window")
    model_path = str(Path(server.props.get("model_path", "")).resolve()).lower()
    if Path(args.model_file).resolve().name.lower() not in model_path:
        raise ValueError("The server is not serving the requested GGUF model")

    data_manifest_path = args.data_root / "manifest.json"
    data_manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    if data_manifest.get("context_window_tokens") != args.context_window:
        raise ValueError("RULER data and prediction contexts differ")
    if not set(args.tasks).issubset(set(data_manifest.get("tasks", []))):
        raise ValueError("RULER data does not contain every requested task")

    manifest = {
        "kind": "quantized_model_prediction_run",
        "benchmark": "RULER retrieval",
        "model": args.model_file.name,
        "model_sha256": file_sha256(args.model_file),
        "backend": "llama.cpp server",
        "quantization": "Q4_K_M",
        "context_window_tokens": args.context_window,
        "server_context_tokens": int(server_ctx),
        "max_new_tokens": args.max_new_tokens,
        "reserve_generation_budget": True,
        "data_manifest": data_manifest,
        "tasks": args.tasks,
        "limit_per_task": args.limit,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Output directory belongs to a different prediction run")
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
        for index, prediction in enumerate(existing):
            if prediction.get("index") != data[index]["index"]:
                raise ValueError(f"{output_path} row {index} does not match official data")
        task_limit = ruler_generation_limit(task, args.max_new_tokens)
        with output_path.open("a", encoding="utf-8") as output:
            for row in data[len(existing):]:
                prompt = row["input"] + row.get("answer_prefix", "")
                raw_tokens = server.tokenize(prompt, add_special=False)
                tokens = fit_prompt_ids(
                    raw_tokens, args.context_window - task_limit - 16,
                )
                started = time.perf_counter()
                response = server.complete(tokens, task_limit)
                if response.get("truncated"):
                    raise ValueError(f"{task} {row['index']}: server truncated the context")
                evaluated = response.get("tokens_evaluated")
                if evaluated is not None and evaluated != len(tokens):
                    raise ValueError(f"{task} {row['index']}: server evaluated fewer tokens")
                prediction = {
                    "index": row["index"],
                    "pred": response["content"],
                    "prompt_tokens": len(tokens),
                    "generated_tokens": response.get("tokens_predicted"),
                    "seconds": round(time.perf_counter() - started, 4),
                }
                output.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                output.flush()
        print(f"{task}: {len(data)} predictions in {output_path}", flush=True)


if __name__ == "__main__":
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
