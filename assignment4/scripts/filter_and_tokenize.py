"""多进程 Common Crawl WET 清洗、去重与 GPT-2 分词脚本。"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import mmh3
import numpy as np
import tiktoken
from fastwarc.warc import ArchiveIterator, WarcRecordType
from xopen import xopen

from cs336_data.classifiers import (
    classify_nsfw,
    classify_toxic_speech,
    identify_language,
)
from cs336_data.dedup import _jaccard, _word_ngrams
from cs336_data.pii import mask_emails, mask_ips, mask_phone_numbers
from cs336_data.quality import classify_quality, gopher_quality_filter


def process_shard(args: tuple[str, int]) -> dict[str, Any]:
    """单个 WET 分片处理（单进程内完成过滤与统计）。"""
    shard_path_str, max_docs = args
    shard_path = Path(shard_path_str)
    stats = Counter()
    raw_en_docs: list[str] = []
    filtered_docs: list[str] = []

    with xopen(shard_path, "rb") as f:
        for record in ArchiveIterator(f, record_types=WarcRecordType.conversion):
            if max_docs > 0 and stats["total_records"] >= max_docs:
                break
            stats["total_records"] += 1
            text = record.reader.read().decode("utf-8", errors="ignore").strip()
            if not text:
                stats["drop_empty"] += 1
                continue

            # 英文过滤
            lang, lang_prob = identify_language(text[:2000])
            if lang != "en" or lang_prob < 0.7:
                stats["drop_non_en"] += 1
                continue
            stats["kept_en"] += 1
            raw_en_docs.append(text)

            # Gopher 规则与 NSFW/Toxic 过滤
            if not gopher_quality_filter(text):
                stats["drop_gopher"] += 1
                continue

            nsfw_label, nsfw_prob = classify_nsfw(text[:2000])
            if nsfw_label == "nsfw" and nsfw_prob >= 0.8:
                stats["drop_nsfw"] += 1
                continue
            toxic_label, toxic_prob = classify_toxic_speech(text[:2000])
            if toxic_label == "toxic" and toxic_prob >= 0.8:
                stats["drop_toxic"] += 1
                continue

            # 质量分类器过滤（保留 p_wiki >= 0.30 的英文文档）
            q_label, q_prob = classify_quality(text[:3000])
            p_wiki = q_prob if q_label == "wiki" else (1.0 - q_prob)
            if p_wiki < 0.30:
                stats["drop_quality"] += 1
                continue

            # PII 脱敏
            text, n_email = mask_emails(text)
            text, n_phone = mask_phone_numbers(text)
            text, n_ip = mask_ips(text)
            stats["masked_pii"] += n_email + n_phone + n_ip

            stats["kept_pre_dedup"] += 1
            filtered_docs.append(text)

    return {
        "shard": shard_path.name,
        "stats": dict(stats),
        "raw_en_docs": raw_en_docs,
        "filtered_docs": filtered_docs,
    }


def dedup_documents(
    docs: list[str], jaccard_threshold: float = 0.8
) -> tuple[list[str], dict[str, int]]:
    """两阶段去重：精确行去重 + 带精确 Jaccard 复核的 MinHash/LSH 去重。"""
    line_counts: Counter[bytes] = Counter()
    for doc in docs:
        for line in doc.splitlines():
            s = line.strip()
            if s:
                line_counts[hashlib.blake2b(s.encode("utf-8"), digest_size=12).digest()] += 1

    line_deduped: list[str] = []
    for doc in docs:
        kept_lines = [
            line
            for line in doc.splitlines()
            if line.strip() and line_counts[hashlib.blake2b(line.strip().encode("utf-8"), digest_size=12).digest()] == 1
        ]
        joined = "\n".join(kept_lines).strip()
        if len(joined) >= 200:
            line_deduped.append(joined)

    # MinHash + LSH 召回候选重复对，再用全文 5-gram 精确 Jaccard 复核
    num_hashes, num_bands, r = 64, 8, 8
    doc_ngrams = [_word_ngrams(d, 5) for d in line_deduped]
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    for idx, ng in enumerate(doc_ngrams):
        if not ng:
            continue
        sig = [min(mmh3.hash(g, seed=s, signed=False) for g in ng) for s in range(num_hashes)]
        for b in range(num_bands):
            buckets[(b, tuple(sig[b * r : (b + 1) * r]))].append(idx)

    parent = list(range(len(line_deduped)))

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
    for ids in buckets.values():
        if len(ids) < 2:
            continue
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                u, v = (ids[i], ids[j]) if ids[i] < ids[j] else (ids[j], ids[i])
                if (u, v) in checked_pairs:
                    continue
                checked_pairs.add((u, v))
                if _jaccard(doc_ngrams[u], doc_ngrams[v]) >= jaccard_threshold:
                    union(u, v)

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(line_deduped)):
        clusters[find(idx)].append(idx)

    rng = random.Random(42)
    kept_indices = sorted(rng.choice(members) for members in clusters.values())
    final_docs = [line_deduped[i] for i in kept_indices]

    return final_docs, {
        "after_line_dedup": len(line_deduped),
        "dropped_fuzzy_dup": len(line_deduped) - len(final_docs),
        "final_kept": len(final_docs),
    }


def tokenize_chunk(docs: list[str]) -> np.ndarray:
    enc = tiktoken.get_encoding("gpt2")
    eos = enc.eot_token
    ids: list[int] = []
    for doc in docs:
        ids.extend(enc.encode(doc, disallowed_special=()))
        ids.append(eos)
    return np.array(ids, dtype=np.uint16)


def tokenize_and_save(docs: list[str], out_path: Path, workers: int) -> int:
    chunk_size = max(1, (len(docs) + workers * 4 - 1) // (workers * 4))
    chunks = [docs[i : i + chunk_size] for i in range(0, len(docs), chunk_size)]
    arrays: list[np.ndarray] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for arr in ex.map(tokenize_chunk, chunks):
            arrays.append(arr)
    all_ids = np.concatenate(arrays) if arrays else np.array([], dtype=np.uint16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_ids.tofile(out_path)
    return int(len(all_ids))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wet-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-docs-per-shard", type=int, default=0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    shards = sorted(args.wet_dir.glob("shard_*.warc.wet.gz"))
    if not shards:
        raise FileNotFoundError(f"No WET shards found in {args.wet_dir}")

    print(f"Processing {len(shards)} WET shards with {args.workers} workers...")
    total_stats: Counter[str] = Counter()
    all_raw_en: list[str] = []
    all_filtered: list[str] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(shards))) as ex:
        for res in ex.map(process_shard, [(str(s), args.max_docs_per_shard) for s in shards]):
            total_stats.update(res["stats"])
            all_raw_en.extend(res["raw_en_docs"])
            all_filtered.extend(res["filtered_docs"])
            print(f"  done {res['shard']}: en={res['stats'].get('kept_en', 0)}, filtered={res['stats'].get('kept_pre_dedup', 0)}", flush=True)

    deduped_docs, dedup_stats = dedup_documents(all_filtered)
    total_stats.update(dedup_stats)
    filter_sec = time.perf_counter() - t0
    print(f"\nFiltering + dedup done in {filter_sec:.1f}s: {dict(total_stats)}", flush=True)

    t1 = time.perf_counter()
    n_base_tokens = tokenize_and_save(all_raw_en, args.out_dir / "baseline_raw.bin", args.workers)
    n_filt_tokens = tokenize_and_save(deduped_docs, args.out_dir / "filtered_dedup.bin", args.workers)
    tok_sec = time.perf_counter() - t1

    summary = {
        "n_shards": len(shards),
        "filter_dedup_seconds": round(filter_sec, 2),
        "tokenize_seconds": round(tok_sec, 2),
        "stats": dict(total_stats),
        "baseline_raw_tokens": n_base_tokens,
        "filtered_dedup_tokens": n_filt_tokens,
    }
    (args.out_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
