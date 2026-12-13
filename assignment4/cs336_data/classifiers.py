"""基于 fastText 的语言识别与有害内容分类。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import fasttext

from cs336_data.common import get_shared_assets_path

fasttext.FastText.eprint = lambda *args, **kwargs: None


def _clean_for_fasttext(text: str) -> str:
    # fastText 按行切分样本，推理前需去除换行符
    return text.replace("\n", " ").replace("\r", " ").strip()


@lru_cache(maxsize=4)
def _load_fasttext_model(model_path: str):
    return fasttext.load_model(model_path)


def _resolve_classifier(filename: str) -> Path:
    path = get_shared_assets_path() / "classifiers" / filename
    if not path.exists():
        raise FileNotFoundError(f"Classifier model not found: {path}")
    return path


def identify_language(text: str) -> tuple[str, float]:
    """返回 (ISO 语言代码, 置信度)，例如 ('en', 0.98) 或 ('zh', 0.99)。"""
    model = _load_fasttext_model(str(_resolve_classifier("lid.176.bin")))
    cleaned = _clean_for_fasttext(text)
    if not cleaned:
        return "unknown", 0.0
    labels, probs = model.predict(cleaned, k=1)
    lang = labels[0].replace("__label__", "")
    return lang, float(probs[0])


def classify_nsfw(text: str) -> tuple[str, float]:
    """返回 ('nsfw' | 'non-nsfw', 置信度)。"""
    model = _load_fasttext_model(str(_resolve_classifier("dolma_fasttext_nsfw_jigsaw_model.bin")))
    cleaned = _clean_for_fasttext(text)
    if not cleaned:
        return "non-nsfw", 1.0
    labels, probs = model.predict(cleaned, k=1)
    label = labels[0].replace("__label__", "")
    return label, float(probs[0])


def classify_toxic_speech(text: str) -> tuple[str, float]:
    """返回 ('toxic' | 'non-toxic', 置信度)。"""
    model = _load_fasttext_model(str(_resolve_classifier("dolma_fasttext_hatespeech_jigsaw_model.bin")))
    cleaned = _clean_for_fasttext(text)
    if not cleaned:
        return "non-toxic", 1.0
    labels, probs = model.predict(cleaned, k=1)
    label = labels[0].replace("__label__", "")
    return label, float(probs[0])
