"""Generate auditable LongBench predictions from an actual local model.

This runner follows the official LongBench prompt templates and middle
truncation. It emits predictions only; use score_formal_longbench.py for
accuracy after every required task is complete. The model must already be
available locally or through an authorized model repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import transformers

from experiments.formal_audit import NON_CHINESE_TASKS
from experiments.formal_protocol import (
    generation_limit,
    load_eval_tokenizer_and_model,
    normalize_prediction,
    resolve_chat_enabled,
    samsum_eos_ids,
    task_uses_chat,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def prepare_input(tokenizer, template: str, row: dict, task: str,
                  budget: int, use_chat: bool | None = None) -> torch.Tensor:
    prompt = template.format(**row)
    original = tokenizer.encode(prompt, add_special_tokens=False)
    if use_chat is None:
        use_chat = task_uses_chat(task, tokenizer.chat_template is not None)
    else:
        use_chat = task_uses_chat(task, use_chat) and tokenizer.chat_template is not None

    def encode(keep: int) -> torch.Tensor:
        if keep < len(original):
            left = keep // 2
            right = keep - left
            text = tokenizer.decode(original[:left], skip_special_tokens=True)
            text += tokenizer.decode(original[-right:], skip_special_tokens=True)
        else:
            text = prompt
        if use_chat:
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True, tokenize=True,
            )
        else:
            ids = tokenizer.encode(text, add_special_tokens=True)
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0)

    low, high = 1, len(original)
    best = None
    while low <= high:
        keep = (low + high) // 2
        candidate = encode(keep)
        if candidate.shape[1] <= budget:
            best = candidate
            low = keep + 1
        else:
            high = keep - 1
    if best is None:
        raise ValueError(f"Prompt framing exceeds the {budget}-token input budget")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--official-code-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--context-window", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=None,
                        help="optional cap; ignored as a global default when official maxlen is on")
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--use-official-maxlen", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="use official dataset2maxlen values; disable for a fixed G sweep")
    parser.add_argument("--chat-template", choices=("auto", "on", "off"), default="auto",
                        help="auto applies the chat template only to Instruct/chat checkpoints")
    parser.add_argument("--tasks", nargs="+", choices=NON_CHINESE_TASKS,
                        default=list(NON_CHINESE_TASKS))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        parser.error("max-new-tokens must be positive")
    if args.limit < 0:
        parser.error("limit must be nonnegative")
    if args.num_beams < 1:
        parser.error("num-beams must be positive")
    prompt_path = args.official_code_dir / "dataset2prompt.json"
    maxlen_path = args.official_code_dir / "dataset2maxlen.json"
    templates = json.loads(prompt_path.read_text(encoding="utf-8"))
    official_maxlen = json.loads(maxlen_path.read_text(encoding="utf-8"))
    max_generation = max(
        generation_limit(task, official_maxlen, args.max_new_tokens,
                         args.use_official_maxlen)
        for task in args.tasks
    )
    if args.context_window <= max_generation:
        parser.error("context window must exceed the generation limit")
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
        "model": args.model,
        "architecture": type(model).__name__,
        "context_window_tokens": args.context_window,
        "max_new_tokens": args.max_new_tokens,
        "use_official_maxlen": args.use_official_maxlen,
        "chat_template": args.chat_template,
        "chat_template_enabled": chat_enabled,
        "normalize_predictions": True,
        "sliding_window_disabled": True,
        "official_prompt_sha256": sha256(prompt_path),
        "official_maxlen_sha256": sha256(maxlen_path),
        "tasks": args.tasks,
        "limit_per_task": args.limit,
        "device": args.device,
        "precision": "fp16" if args.device == "cuda" else "fp32",
        "gpu_name": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    if args.num_beams != 1:
        manifest["num_beams"] = args.num_beams
    manifest_path = args.out_dir / "manifest.json"
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prior != manifest:
            raise ValueError(f"{args.out_dir} belongs to a different prediction run")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for task in args.tasks:
        data_path = args.data_dir / f"{task}.jsonl"
        data = read_jsonl(data_path)
        if args.limit:
            data = data[:args.limit]
        output_path = args.out_dir / f"{task}.jsonl"
        existing = read_jsonl(output_path) if output_path.exists() else []
        if len(existing) > len(data):
            raise ValueError(f"{output_path} has more predictions than requested")
        for index, prediction in enumerate(existing):
            if prediction.get("_id") != data[index]["_id"]:
                raise ValueError(f"{output_path} row {index} does not match source data")
        task_limit = generation_limit(task, official_maxlen, args.max_new_tokens,
                                      args.use_official_maxlen)
        generate_kwargs = {
            "do_sample": False, "num_beams": args.num_beams, "use_cache": True,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if task == "samsum":
            generate_kwargs["eos_token_id"] = samsum_eos_ids(tokenizer)
        with output_path.open("a", encoding="utf-8") as output:
            for row in data[len(existing):]:
                ids = prepare_input(tokenizer, templates[task], row, task,
                                    args.context_window - task_limit,
                                    use_chat=chat_enabled).to(args.device)
                started = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(
                        input_ids=ids, attention_mask=torch.ones_like(ids),
                        max_new_tokens=task_limit, **generate_kwargs,
                    )
                raw = tokenizer.decode(generated[0, ids.shape[1]:],
                                       skip_special_tokens=True)
                prediction = {
                    "_id": row["_id"],
                    "pred": normalize_prediction(task, raw),
                    "pred_raw": raw,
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
