"""训练 fastText 文本质量分类器（__label__wiki vs __label__cc）。"""

from __future__ import annotations

import random
from pathlib import Path

import fasttext
import numpy as np
import tiktoken
from fastwarc.warc import ArchiveIterator, WarcRecordType
from xopen import xopen

from cs336_data.classifiers import identify_language
from cs336_data.common import get_shared_assets_path
from cs336_data.quality import gopher_quality_filter


def _clean_line(text: str) -> str:
    return " ".join(text.replace("\n", " ").replace("\r", " ").split())


def main() -> None:
    root = get_shared_assets_path()
    paloma_bin = root / "tokenized_paloma_c4_100_domains_validation.bin"
    wet_dir = root / "wet_shards"
    out_model = root / "classifiers" / "quality_classifier.bin"
    train_txt = root / "classifiers" / "quality_train.txt"

    # 正样本：从 Paloma C4-100 参考分布解码高质量文档
    enc = tiktoken.get_encoding("gpt2")
    tokens = np.fromfile(paloma_bin, dtype=np.uint16)
    eos_id = enc.eot_token
    eos_positions = np.where(tokens == eos_id)[0]

    positives: list[str] = []
    start = 0
    for end in eos_positions:
        doc_tokens = tokens[start:end]
        start = int(end) + 1
        if len(doc_tokens) < 60:
            continue
        text = _clean_line(enc.decode(doc_tokens.tolist()))
        if len(text) >= 200:
            positives.append(text)

    # 负样本：从 Common Crawl WET 抽样英文低质或一般网页
    wet_files = sorted(wet_dir.glob("shard_*.warc.wet.gz"))
    if not wet_files:
        raise FileNotFoundError(f"No WET shards found in {wet_dir}")

    rng = random.Random(42)
    negatives: list[str] = []
    target_neg = min(len(positives), 6000)
    for wf in wet_files:
        with xopen(wf, "rb") as f:
            for record in ArchiveIterator(f, record_types=WarcRecordType.conversion):
                if len(negatives) >= target_neg:
                    break
                text = record.reader.read().decode("utf-8", errors="ignore")
                cleaned = _clean_line(text)
                if len(cleaned) < 80:
                    continue
                lang, prob = identify_language(cleaned[:1000])
                # 优先取未过 Gopher 规则的样本，并按固定概率混入部分一般英文网页
                if lang == "en" and prob >= 0.5 and (not gopher_quality_filter(text) or rng.random() < 1 / 3):
                    negatives.append(cleaned[:4000])
        if len(negatives) >= target_neg:
            break

    n_each = min(len(positives), len(negatives))
    random.Random(42).shuffle(positives)
    random.Random(42).shuffle(negatives)
    samples = [f"__label__wiki {t}" for t in positives[:n_each]] + [
        f"__label__cc {t}" for t in negatives[:n_each]
    ]
    random.Random(42).shuffle(samples)

    train_txt.parent.mkdir(parents=True, exist_ok=True)
    train_txt.write_text("\n".join(samples) + "\n", encoding="utf-8")
    print(f"Prepared {n_each} positive + {n_each} negative examples -> {train_txt}")

    model = fasttext.train_supervised(
        input=str(train_txt),
        lr=0.5,
        epoch=5,
        wordNgrams=2,
        dim=64,
        minCount=2,
        thread=8,
    )
    model.save_model(str(out_model))
    print(f"Saved quality classifier -> {out_model}")


if __name__ == "__main__":
    main()
