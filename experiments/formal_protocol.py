"""Shared prompt, decoding, and prediction cleanup for formal eval runs.

LongBench chat models skip the chat template on few-shot and code tasks.
Tokenizer chat templates alone are not enough: Qwen2.5 base checkpoints
still ship an Instruct template, and applying it collapses accuracy.
"""

from __future__ import annotations

import re
from pathlib import Path

NO_CHAT_TASKS = {"trec", "triviaqa", "samsum", "lcc", "repobench-p", "lsht"}
QA_TASKS = {
    "narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa",
    "musique", "triviaqa",
}
FIRST_LINE_TASKS = QA_TASKS | {"trec", "samsum"}
CODE_TASKS = {"lcc", "repobench-p"}
SUMMARY_TASKS = {"gov_report", "qmsum", "multi_news"}
CONTINUATION_MARKERS = (
    "\nQuestion:", "\nPassage:", "\nType:", "\nSummary:", "\nDialogue:",
    "\nQuery:", "\nAnswer the question", "\nRead the following",
)
CHAT_RESIDUE = (
    "You are a helpful assistant.",
    "You are a helpful assistant",
    "<|im_start|>assistant",
    "<|im_start|>",
    "<|im_end|>",
    "<|assistant|>",
)
SCROLLS_TEMPLATES = {
    "gov_report": (
        "You are given a report by a government agency. Write a concise "
        "summary of the report.\n\nReport:\n{input}\n\nSummary:"
    ),
    "summ_screen_fd": (
        "You are given a transcript of a TV episode. Write a concise summary "
        "of the episode.\n\nTranscript:\n{input}\n\nSummary:"
    ),
    "qmsum": (
        "You are given a meeting transcript and a query. Answer the query in "
        "one or more sentences.\n\n{input}\n\nAnswer:"
    ),
}
SCROLLS_MAX_NEW_TOKENS = 512
RULER_MULTI_TASKS = {"niah_multivalue", "niah_multiquery"}


def is_instruct_model(name: str | Path | None) -> bool:
    if name is None:
        return False
    lowered = str(name).lower().replace("\\", "/")
    return any(token in lowered for token in (
        "instruct", "-chat", "chat-", "/chat", "-it/", "-it-",
    ))


def resolve_chat_enabled(mode: str, model_name: str | Path | None) -> bool:
    if mode not in {"auto", "on", "off"}:
        raise ValueError(f"unknown chat-template mode: {mode}")
    if mode == "on":
        return True
    if mode == "off":
        return False
    return is_instruct_model(model_name)


def task_uses_chat(task: str, chat_enabled: bool) -> bool:
    return bool(chat_enabled) and task not in NO_CHAT_TASKS


def infer_ruler_template(model_name: str | Path | None) -> str:
    lowered = str(model_name or "").lower()
    if not is_instruct_model(model_name):
        return "base"
    if "qwen" in lowered:
        return "qwen"
    if "llama-3" in lowered or "llama3" in lowered or "meta-llama-3" in lowered:
        return "meta-llama3"
    return "base"


def disable_sliding_window(config):
    if hasattr(config, "use_sliding_window"):
        config.use_sliding_window = False
    return config


def load_eval_tokenizer_and_model(model_path: str, device: str):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = disable_sliding_window(AutoConfig.from_pretrained(model_path))
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        config=config,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        attn_implementation="sdpa",
    ).to(device).eval()
    if hasattr(model.config, "use_sliding_window"):
        model.config.use_sliding_window = False
    return tokenizer, model, config


def generation_limit(task: str, official_maxlen: dict | None, max_new_tokens: int | None,
                     use_official_maxlen: bool, default: int = 128) -> int:
    if use_official_maxlen:
        if not official_maxlen or task not in official_maxlen:
            raise KeyError(f"official maxlen missing for {task}")
        limit = int(official_maxlen[task])
        if max_new_tokens is not None:
            limit = min(limit, max_new_tokens)
        return limit
    return int(max_new_tokens or default)


def ruler_generation_limit(task: str, max_new_tokens: int | None) -> int:
    base = 256 if task in RULER_MULTI_TASKS else 128
    if max_new_tokens is None:
        return base
    return max_new_tokens if task not in RULER_MULTI_TASKS else max(max_new_tokens, 256)


def fit_prompt_ids(token_ids: list[int], budget: int) -> list[int]:
    if budget <= 0:
        raise ValueError("prompt budget must be positive")
    if len(token_ids) <= budget:
        return token_ids
    # Keep the question and answer prefix at the tail.
    return token_ids[-budget:]


def _strip_chat_residue(text: str) -> str:
    cleaned = text.replace("\r\n", "\n")
    for marker in CHAT_RESIDUE:
        cleaned = cleaned.replace(marker, "")
    cleaned = re.sub(r"<\|[^>]+?\|>", "", cleaned)
    return cleaned.strip()


def _clip_continuation(text: str) -> str:
    cut = len(text)
    for marker in CONTINUATION_MARKERS:
        index = text.find(marker)
        if index > 0:
            cut = min(cut, index)
    return text[:cut].strip()


def _first_content_line(text: str) -> str:
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped:
            return stripped
    return text.strip()


def _strip_answer_prefix(text: str) -> str:
    return re.sub(r"^(answer|final answer)\s*[:：]\s*", "", text, flags=re.I).strip()


def _strip_code_fences(text: str) -> str:
    lines = text.split("\n")
    kept = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped in {"'''", '"""'}:
            continue
        kept.append(line)
    return "\n".join(kept).strip() or text.strip()


def normalize_prediction(task: str, text: str) -> str:
    cleaned = _clip_continuation(_strip_chat_residue(text or ""))
    if task in CODE_TASKS:
        cleaned = _strip_code_fences(cleaned)
        return _first_content_line(cleaned)
    if task in FIRST_LINE_TASKS:
        return _strip_answer_prefix(_first_content_line(cleaned))
    if task == "passage_count":
        numbers = re.findall(r"\d+", cleaned)
        return numbers[-1] if numbers else cleaned
    if task == "passage_retrieval_en":
        match = re.search(r"Paragraph\s+(\d+)", cleaned, flags=re.I)
        if match:
            return f"Paragraph {match.group(1)}"
        numbers = re.findall(r"\d+", cleaned)
        return f"Paragraph {numbers[-1]}" if numbers else cleaned
    if task in SUMMARY_TASKS or task in {"summ_screen_fd", "gov_report", "qmsum"}:
        return cleaned
    return cleaned


def samsum_eos_ids(tokenizer) -> list[int]:
    eos = []
    if tokenizer.eos_token_id is not None:
        eos.append(int(tokenizer.eos_token_id))
    newline = tokenizer.encode("\n", add_special_tokens=False)
    if newline:
        eos.append(int(newline[-1]))
    return eos
