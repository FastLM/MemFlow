"""Generate LongBench predictions with a local llama.cpp GGUF server.

Start llama-server with a validated GGUF model and the requested context
window before running this script. Prompts use official LongBench templates,
middle truncation, and the server's model chat template where appropriate.
Every response is checked for context truncation. This is a quantized-model
run and must be reported separately from FP16 model results.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
import time
from pathlib import Path

import requests

from experiments.formal_audit import NON_CHINESE_TASKS
from experiments.formal_protocol import (
    generation_limit,
    normalize_prediction,
    resolve_chat_enabled,
    task_uses_chat,
)
from experiments.generate_formal_longbench import read_jsonl, sha256


class LlamaServer:
    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.http = requests.Session()
        response = self.http.get(self.url + "/health", timeout=20)
        response.raise_for_status()
        if response.json().get("status") != "ok":
            raise RuntimeError("llama.cpp server is not ready")
        props = self.http.get(self.url + "/props", timeout=20)
        props.raise_for_status()
        self.props = props.json()

    def post(self, endpoint: str, payload: dict, timeout: int = 120) -> dict:
        response = self.http.post(self.url + endpoint, json=payload,
                                  timeout=(15, timeout))
        response.raise_for_status()
        return response.json()

    def tokenize(self, content: str, add_special: bool) -> list[int]:
        return self.post("/tokenize", {
            "content": content, "add_special": add_special, "parse_special": True,
        })["tokens"]

    def detokenize(self, tokens: list[int]) -> str:
        return self.post("/detokenize", {"tokens": tokens})["content"]

    def apply_template(self, content: str) -> str:
        return self.post("/apply-template", {
            "messages": [{"role": "user", "content": content}],
        })["prompt"]

    def complete(self, tokens: list[int], max_new_tokens: int) -> dict:
        return self.post("/completion", {
            "prompt": tokens, "n_predict": max_new_tokens,
            "temperature": 0.0, "top_k": 1, "stream": False,
            "cache_prompt": False, "return_tokens": True,
        }, timeout=900)


def prepare_tokens(server: LlamaServer, prompt: str, task: str,
                   budget: int, use_chat: bool = True) -> list[int]:
    raw = server.tokenize(prompt, add_special=False)
    use_chat = task_uses_chat(task, use_chat)
    keep = min(len(raw), budget)
    while keep > 0:
        if keep == len(raw):
            text = prompt
        else:
            left = keep // 2
            right = keep - left
            text = server.detokenize(raw[:left]) + server.detokenize(raw[-right:])
        rendered = server.apply_template(text) if use_chat else text
        tokens = server.tokenize(rendered, add_special=not use_chat)
        if len(tokens) <= budget:
            return tokens
        keep -= max(8, len(tokens) - budget + 4)
    raise ValueError(f"Prompt framing exceeds the {budget}-token input budget")


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(16 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--model-file", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--official-code-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--context-window", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--use-official-maxlen", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--chat-template", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--tasks", nargs="+", choices=NON_CHINESE_TASKS,
                        default=list(NON_CHINESE_TASKS))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        parser.error("max-new-tokens must be positive")
    if args.limit < 0:
        parser.error("limit must be nonnegative")
    server = LlamaServer(args.server)
    server_ctx = server.props.get("n_ctx", server.props.get("default_generation_settings", {}).get("n_ctx"))
    if server_ctx is None or int(server_ctx) < args.context_window:
        raise ValueError(f"Server context {server_ctx} is below the requested window")
    prompt_path = args.official_code_dir / "dataset2prompt.json"
    maxlen_path = args.official_code_dir / "dataset2maxlen.json"
    templates = json.loads(prompt_path.read_text(encoding="utf-8"))
    official_maxlen = json.loads(maxlen_path.read_text(encoding="utf-8"))
    max_generation = max(
        generation_limit(task, official_maxlen, args.max_new_tokens,
                         args.use_official_maxlen)
        for task in args.tasks
    )
    if args.context_window <= max_generation + 16:
        parser.error("context window must exceed the generation limit and safety margin")
    chat_enabled = resolve_chat_enabled(args.chat_template, args.model_file)
    model_sha256 = file_sha256(args.model_file)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "kind": "quantized_model_prediction_run",
        "benchmark": "LongBench",
        "model": args.model_file.name,
        "model_sha256": model_sha256,
        "backend": "llama.cpp server",
        "quantization": "Q4_K_M",
        "context_window_tokens": args.context_window,
        "max_new_tokens": args.max_new_tokens,
        "use_official_maxlen": args.use_official_maxlen,
        "chat_template": args.chat_template,
        "chat_template_enabled": chat_enabled,
        "normalize_predictions": True,
        "official_prompt_sha256": sha256(prompt_path),
        "official_maxlen_sha256": sha256(maxlen_path),
        "tasks": args.tasks,
        "limit_per_task": args.limit,
        "server_context_tokens": server_ctx,
    }
    manifest_path = args.out_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"{args.out_dir} belongs to a different prediction run")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for task in args.tasks:
        data = read_jsonl(args.data_dir / f"{task}.jsonl")
        if args.limit:
            data = data[:args.limit]
        output_path = args.out_dir / f"{task}.jsonl"
        existing = read_jsonl(output_path) if output_path.exists() else []
        if len(existing) > len(data):
            raise ValueError(f"{output_path} has more predictions than requested")
        for position, prediction in enumerate(existing):
            if prediction.get("_id") != data[position]["_id"]:
                raise ValueError(f"{output_path} row {position} does not match source data")
        with output_path.open("a", encoding="utf-8") as output:
            task_limit = generation_limit(task, official_maxlen, args.max_new_tokens,
                                          args.use_official_maxlen)
            for row in data[len(existing):]:
                prompt = templates[task].format(**row)
                # llama.cpp reports a full context as truncated when the last
                # generated token fills the final slot. Keep room for its
                # internal stop token so a complete response is distinguishable
                # from a prompt that was actually cut by the server.
                tokens = prepare_tokens(server, prompt, task,
                                        args.context_window - task_limit - 16,
                                        use_chat=chat_enabled)
                started = time.perf_counter()
                response = server.complete(tokens, task_limit)
                if response.get("truncated"):
                    raise ValueError(f"{task} {row['_id']}: server truncated the context")
                evaluated = response.get("tokens_evaluated")
                if evaluated is not None and evaluated != len(tokens):
                    raise ValueError(f"{task} {row['_id']}: server evaluated {evaluated} of {len(tokens)} tokens")
                raw = response["content"]
                prediction = {
                    "_id": row["_id"],
                    "pred": normalize_prediction(task, raw),
                    "pred_raw": raw,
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
