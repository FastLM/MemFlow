"""Task metrics used by LongBench / RULER / SCROLLS aggregations."""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def token_f1(prediction: str, ground_truth: str) -> float:
    """Token-level F1 (LongBench QA-style)."""
    pred = _normalize(prediction).split()
    gold = _normalize(ground_truth).split()
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    common = Counter(pred) & Counter(gold)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred)
    recall = num_same / len(gold)
    return 2 * precision * recall / (precision + recall)


def _lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    m, n = len(a), len(b)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = cur
    return dp[n]


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F-measure (SCROLLS / LongBench summarization)."""
    pred = _normalize(prediction).split()
    ref = _normalize(reference).split()
    if not pred or not ref:
        return 0.0
    lcs = _lcs_len(pred, ref)
    prec = lcs / len(pred)
    rec = lcs / len(ref)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def exact_match(prediction: str, ground_truth: str) -> float:
    return float(_normalize(prediction) == _normalize(ground_truth))


def aggregate_longbench(scores: Dict[str, float]) -> float:
    """Mean over task scores (official LongBench English aggregation)."""
    if not scores:
        return 0.0
    return float(sum(scores.values()) / len(scores))


def mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return float(sum(xs) / len(xs)) if xs else 0.0


def iqr(xs: Sequence[float]) -> tuple[float, float, float]:
    """Return (q25, median, q75)."""
    if not xs:
        return 0.0, 0.0, 0.0
    a = sorted(xs)
    n = len(a)

    def q(p: float) -> float:
        idx = p * (n - 1)
        lo, hi = int(idx), min(int(idx) + 1, n - 1)
        frac = idx - lo
        return a[lo] * (1 - frac) + a[hi] * frac

    return q(0.25), q(0.5), q(0.75)
