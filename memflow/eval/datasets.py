"""Dataset loaders for LongBench / RULER / SCROLLS.

Supports:
  - JSONL/JSON files on disk (official splits)
  - Synthetic fixtures for CI / smoke tests (no network)
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence


@dataclass
class Example:
    example_id: str
    benchmark: str
    task: str
    context: str
    question: str
    answers: List[str]
    meta: Dict[str, Any]


def _read_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "examples", "instances"):
            if key in data and isinstance(data[key], list):
                return data[key]
    raise ValueError(f"unsupported JSON layout: {path}")


def load_longbench(
    root: str | Path,
    tasks: Optional[Sequence[str]] = None,
    max_examples: Optional[int] = None,
) -> List[Example]:
    """Load LongBench English tasks from ``root/<task>.json(l)``."""
    root = Path(root)
    files = sorted(root.glob("*.json*"))
    out: List[Example] = []
    for fp in files:
        task = fp.stem
        if tasks and task not in tasks:
            continue
        rows = _read_json_or_jsonl(fp)
        for i, row in enumerate(rows):
            ctx = row.get("context") or row.get("input") or ""
            q = row.get("input") or row.get("question") or ""
            ans = row.get("answers") or row.get("answer") or []
            if isinstance(ans, str):
                ans = [ans]
            out.append(
                Example(
                    example_id=f"{task}-{i}",
                    benchmark="longbench",
                    task=task,
                    context=str(ctx),
                    question=str(q),
                    answers=[str(a) for a in ans],
                    meta={"length": row.get("length")},
                )
            )
            if max_examples and len(out) >= max_examples:
                return out
    return out


def load_ruler(
    root: str | Path,
    context_lengths: Optional[Sequence[int]] = None,
    max_examples: Optional[int] = None,
) -> List[Example]:
    """Load RULER JSONL; optional filter by ``context_length`` field."""
    root = Path(root)
    files = sorted(root.glob("**/*.json*"))
    out: List[Example] = []
    for fp in files:
        rows = _read_json_or_jsonl(fp)
        for i, row in enumerate(rows):
            clen = int(row.get("context_length") or row.get("length") or 0)
            if context_lengths and clen and clen not in context_lengths:
                continue
            ctx = row.get("context") or row.get("input") or ""
            q = row.get("query") or row.get("question") or row.get("input") or ""
            ans = row.get("answers") or row.get("answer") or []
            if isinstance(ans, str):
                ans = [ans]
            out.append(
                Example(
                    example_id=f"ruler-{clen}-{i}",
                    benchmark="ruler",
                    task=str(row.get("task", fp.stem)),
                    context=str(ctx),
                    question=str(q),
                    answers=[str(a) for a in ans],
                    meta={"context_length": clen},
                )
            )
            if max_examples and len(out) >= max_examples:
                return out
    return out


def load_scrolls(
    root: str | Path,
    tasks: Optional[Sequence[str]] = None,
    max_examples: Optional[int] = None,
) -> List[Example]:
    """Load SCROLLS tasks (GovReport / SummScreenFD / QMSum)."""
    root = Path(root)
    default_tasks = ("gov_report", "summ_screen_fd", "qmsum", "GovReport", "SummScreenFD", "QMSum")
    out: List[Example] = []
    for fp in sorted(root.glob("**/*.json*")):
        task = fp.stem
        if tasks and task not in tasks:
            # also allow directory name
            if fp.parent.name not in (tasks or ()):
                if task not in default_tasks and (tasks is not None):
                    continue
        if tasks is None and task not in default_tasks and fp.parent.name not in default_tasks:
            # still accept any file under root
            pass
        rows = _read_json_or_jsonl(fp)
        for i, row in enumerate(rows):
            ctx = row.get("input") or row.get("document") or row.get("context") or ""
            ans = row.get("output") or row.get("summary") or row.get("answers") or ""
            if isinstance(ans, list):
                answers = [str(a) for a in ans]
            else:
                answers = [str(ans)]
            out.append(
                Example(
                    example_id=f"scrolls-{task}-{i}",
                    benchmark="scrolls",
                    task=task,
                    context=str(ctx),
                    question="",
                    answers=answers,
                    meta={},
                )
            )
            if max_examples and len(out) >= max_examples:
                return out
    return out


def synthetic_suite(
    *,
    seed: int = 0,
    n_longbench: int = 8,
    n_ruler: int = 6,
    n_scrolls: int = 6,
    context_chars: int = 2000,
) -> Dict[str, List[Example]]:
    """Deterministic synthetic fixtures for smoke tests (no downloads)."""
    rng = random.Random(seed)
    vocab = [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
        "needle", "haystack", "summary", "evidence", "document", "report",
    ]

    def mk_text(n: int) -> str:
        return " ".join(rng.choice(vocab) for _ in range(n))

    lb: List[Example] = []
    tasks = ["narrativeqa", "qasper", "multifieldqa_en", "gov_report"]
    for i in range(n_longbench):
        task = tasks[i % len(tasks)]
        ans = rng.choice(vocab) + " " + rng.choice(vocab)
        ctx = mk_text(context_chars // 6) + " " + ans + " " + mk_text(context_chars // 6)
        lb.append(
            Example(
                example_id=f"syn-lb-{i}",
                benchmark="longbench",
                task=task,
                context=ctx,
                question="What is the key phrase?",
                answers=[ans],
                meta={},
            )
        )

    ruler: List[Example] = []
    for i, clen in enumerate([4096, 32768, 65536, 131072, 32768, 65536][:n_ruler]):
        needle = f"magic-{rng.randint(1000, 9999)}"
        ctx = mk_text(200) + f" The special magic number is {needle}. " + mk_text(200)
        ruler.append(
            Example(
                example_id=f"syn-ruler-{i}",
                benchmark="ruler",
                task="niah",
                context=ctx,
                question="What is the special magic number?",
                answers=[needle],
                meta={"context_length": clen},
            )
        )

    scrolls: List[Example] = []
    for i, task in enumerate(["GovReport", "SummScreenFD", "QMSum"] * 2):
        if i >= n_scrolls:
            break
        summary = mk_text(40)
        scrolls.append(
            Example(
                example_id=f"syn-scrolls-{i}",
                benchmark="scrolls",
                task=task,
                context=mk_text(context_chars // 5) + " " + summary,
                question="",
                answers=[summary],
                meta={},
            )
        )

    return {"longbench": lb, "ruler": ruler, "scrolls": scrolls}


def iter_examples(examples: Sequence[Example]) -> Iterator[Example]:
    yield from examples
