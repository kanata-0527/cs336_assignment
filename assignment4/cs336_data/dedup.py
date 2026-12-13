"""精确行去重与 MinHash + LSH 模糊文档去重。"""

from __future__ import annotations

import hashlib
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import mmh3
from xopen import xopen

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def _line_hash(line: str) -> bytes:
    # 去掉行尾换行符再哈希，避免文件末行无 \n 与普通行哈希不一致
    return hashlib.blake2b(line.rstrip("\r\n").encode("utf-8"), digest_size=16).digest()


def exact_line_deduplication(
    input_files: list[os.PathLike], output_directory: os.PathLike
) -> None:
    """两遍扫描精确行去重：仅保留在全语料中恰好出现 1 次的行。"""
    out_dir = Path(output_directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    counts: Counter[bytes] = Counter()
    for path in input_files:
        with xopen(path, "r", encoding="utf-8") as f:
            for line in f:
                counts[_line_hash(line)] += 1

    for path in input_files:
        src = Path(path)
        dst = out_dir / src.name
        if src.resolve() == dst.resolve():
            raise ValueError(f"Output path would overwrite input file: {dst}")
        with xopen(src, "r", encoding="utf-8") as fin, xopen(dst, "w", encoding="utf-8") as fout:
            for line in fin:
                if counts[_line_hash(line)] == 1:
                    fout.write(line)


def _normalize_text(text: str) -> str:
    """NFD 标准化去重音 + 小写 + 去标点 + 压缩空白。"""
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def _word_ngrams(text: str, n: int) -> set[str]:
    words = _normalize_text(text).split()
    if not words:
        return set()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _minhash_signature(ngrams_set: set[str], num_hashes: int) -> list[int]:
    if not ngrams_set:
        return [0] * num_hashes
    sig = []
    for seed in range(num_hashes):
        sig.append(min(mmh3.hash(ng, seed=seed, signed=False) for ng in ngrams_set))
    return sig


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union > 0 else 0.0


def minhash_deduplication(
    input_files: list[os.PathLike],
    num_hashes: int,
    num_bands: int,
    ngrams: int,
    jaccard_threshold: float,
    output_directory: os.PathLike,
) -> None:
    """基于 MinHash + LSH 的模糊文档去重，每个相似簇随机保留 1 篇。"""
    if num_hashes % num_bands != 0:
        raise ValueError("num_hashes must be divisible by num_bands")

    out_dir = Path(output_directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_per_band = num_hashes // num_bands

    paths = [Path(p) for p in input_files]
    doc_ngrams: list[set[str]] = []
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)

    for idx, p in enumerate(paths):
        with xopen(p, "r", encoding="utf-8") as f:
            text = f.read()
        ng_set = _word_ngrams(text, ngrams)
        doc_ngrams.append(ng_set)
        # 计算 MinHash 签名并按 band 分桶，召回候选重复文档
        sig = _minhash_signature(ng_set, num_hashes)
        for b in range(num_bands):
            band_key = (b, tuple(sig[b * rows_per_band : (b + 1) * rows_per_band]))
            buckets[band_key].append(idx)

    # 并查集聚合超过 Jaccard 阈值的候选重复文档
    parent = list(range(len(paths)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    checked_pairs: set[tuple[int, int]] = set()
    for doc_ids in buckets.values():
        if len(doc_ids) < 2:
            continue
        for i in range(len(doc_ids)):
            for j in range(i + 1, len(doc_ids)):
                u, v = doc_ids[i], doc_ids[j]
                pair = (u, v) if u < v else (v, u)
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                if _jaccard(doc_ngrams[u], doc_ngrams[v]) >= jaccard_threshold:
                    union(u, v)

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(paths)):
        clusters[find(idx)].append(idx)

    kept_indices: set[int] = set()
    for members in clusters.values():
        kept_indices.add(random.choice(members))

    for idx in sorted(kept_indices):
        src = paths[idx]
        dst = out_dir / src.name
        with xopen(src, "r", encoding="utf-8") as fin, xopen(dst, "w", encoding="utf-8") as fout:
            fout.write(fin.read())
