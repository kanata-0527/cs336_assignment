"""Gopher 启发式质量过滤与 fastText 质量分类器。"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import fasttext

from cs336_data.common import get_shared_assets_path

_WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)


def gopher_quality_filter(text: str) -> bool:
    """Gopher 论文的 4 条启发式质量过滤规则。"""
    words = _WORD_RE.findall(text)
    num_words = len(words)
    # 词数限制：[50, 100000]
    if num_words < 50 or num_words > 100_000:
        return False

    # 平均词长限制：[3, 10]
    mean_word_len = sum(len(w) for w in words) / num_words
    if mean_word_len < 3.0 or mean_word_len > 10.0:
        return False

    # 以省略号结尾的行占比不超过 30%
    lines = text.splitlines()
    if lines:
        ellipsis_lines = sum(1 for line in lines if line.rstrip().endswith("..."))
        if ellipsis_lines / len(lines) > 0.3:
            return False

    # 含字母的词占比不低于 80%
    alpha_words = sum(1 for w in words if any(ch.isalpha() for ch in w))
    if alpha_words / num_words < 0.8:
        return False

    return True


@lru_cache(maxsize=1)
def _load_quality_model(model_path: str):
    return fasttext.load_model(model_path)


def classify_quality(text: str) -> tuple[str, float]:
    """使用自训练 fastText 质量分类器返回 ('wiki' | 'cc', 置信度)。"""
    model_path = get_shared_assets_path() / "classifiers" / "quality_classifier.bin"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Quality classifier not found at {model_path}. Run scripts/train_quality_classifier.py first."
        )
    model = _load_quality_model(str(model_path))
    cleaned = text.replace("\n", " ").replace("\r", " ").strip()
    if not cleaned:
        return "cc", 1.0
    labels, probs = model.predict(cleaned, k=1)
    label = labels[0].replace("__label__", "")
    return label, float(probs[0])
