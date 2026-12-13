"""构建消融实验对照语料并检查去重效果与验证集 13-gram 重叠率。"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import mmh3
import numpy as np
import tiktoken

from cs336_data.dedup import _jaccard, _word_ngrams
from scripts.filter_and_tokenize import process_shard, tokenize_and_save


def verified_dedup_documents(
    docs: list[str], jaccard_threshold: float = 0.8
) -> tuple[list[str], dict]:
    """精确行去重 + MinHash/LSH 模糊文档去重（带精确 Jaccard 复核）。"""
    raw_chars = sum(len(d) for d in docs)

    # 先按行哈希计数，仅保留全语料中只出现一次的非空行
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
            if line.strip()
            and line_counts[hashlib.blake2b(line.strip().encode("utf-8"), digest_size=12).digest()] == 1
        ]
        joined = "\n".join(kept_lines).strip()
        if len(joined) >= 200:
            line_deduped.append(joined)

    kept_chars_after_line = sum(len(d) for d in line_deduped)

    # 全文 5-gram MinHash + LSH 分桶，再对候选对做精确 Jaccard 复核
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
    verified_jaccards: list[float] = []
    false_pos_candidates = 0
    for ids in buckets.values():
        if len(ids) < 2:
            continue
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                u, v = (ids[i], ids[j]) if ids[i] < ids[j] else (ids[j], ids[i])
                if (u, v) in checked_pairs:
                    continue
                checked_pairs.add((u, v))
                jac = _jaccard(doc_ngrams[u], doc_ngrams[v])
                if jac >= jaccard_threshold:
                    union(u, v)
                    verified_jaccards.append(round(jac, 4))
                else:
                    false_pos_candidates += 1

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(line_deduped)):
        clusters[find(idx)].append(idx)

    rng = random.Random(42)
    kept_indices = sorted(rng.choice(members) for members in clusters.values())
    final_docs = [line_deduped[i] for i in kept_indices]

    audit = {
        "input_docs": len(docs),
        "after_line_dedup_docs": len(line_deduped),
        "line_dedup_char_retention_ratio": round(kept_chars_after_line / max(1, raw_chars), 4),
        "lsh_candidate_pairs": len(checked_pairs),
        "lsh_false_positive_pairs": false_pos_candidates,
        "lsh_verified_dup_pairs": len(verified_jaccards),
        "lsh_dropped_docs": len(line_deduped) - len(final_docs),
        "final_kept_docs": len(final_docs),
        "sample_verified_jaccards": verified_jaccards[:10],
    }
    return final_docs, audit


def paloma_13gram_overlap(train_bin: Path, valid_bin: Path, stride: int = 13) -> dict:
    """检查训练集与 Paloma 验证集的 token 级 13-gram 重叠率。"""
    val_ids = np.fromfile(valid_bin, dtype=np.uint16)
    tr_ids = np.fromfile(train_bin, dtype=np.uint16)

    # 在验证集上按 stride 抽取 13-gram 锚点
    val_hashes: set[bytes] = set()
    for i in range(0, len(val_ids) - 13, stride):
        val_hashes.add(val_ids[i : i + 13].tobytes())

    # 扫描训练集窗口，统计命中的验证集锚点数
    hit_hashes: set[bytes] = set()
    for i in range(0, len(tr_ids) - 13, 4):
        key = tr_ids[i : i + 13].tobytes()
        if key in val_hashes:
            hit_hashes.add(key)

    return {
        "train_tokens": int(len(tr_ids)),
        "val_13gram_anchors": len(val_hashes),
        "matched_val_anchors": len(hit_hashes),
        "overlap_ratio": round(len(hit_hashes) / max(1, len(val_hashes)), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wet-dir", type=Path, required=True)
    parser.add_argument("--valid-bin", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    t0 = time.perf_counter()
    shards = sorted(args.wet_dir.glob("shard_*.warc.wet.gz"))
    all_raw_en: list[str] = []
    all_filtered: list[str] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(shards))) as ex:
        for res in ex.map(process_shard, [(str(s), 0) for s in shards]):
            all_raw_en.extend(res["raw_en_docs"])
            all_filtered.extend(res["filtered_docs"])

    deduped_docs, dedup_audit = verified_dedup_documents(all_filtered, jaccard_threshold=0.8)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 导出仅过滤（未去重）和过滤+去重两份语料
    n_no_dedup = tokenize_and_save(all_filtered, out_dir / "filtered_no_dedup.bin", args.workers)
    n_dedup = tokenize_and_save(deduped_docs, out_dir / "filtered_dedup_verified.bin", args.workers)

    # 从原始英文语料随机下采样，构造与去重后等 token 量的基线
    rng = random.Random(42)
    shuffled_raw = list(all_raw_en)
    rng.shuffle(shuffled_raw)
    enc = tiktoken.get_encoding("gpt2")
    eos = enc.eot_token
    matched_ids: list[int] = []
    matched_docs = 0
    for doc in shuffled_raw:
        ids = enc.encode(doc, disallowed_special=())
        matched_ids.extend(ids)
        matched_ids.append(eos)
        matched_docs += 1
        if len(matched_ids) >= n_dedup:
            break
    matched_arr = np.array(matched_ids[:n_dedup], dtype=np.uint16)
    matched_arr.tofile(out_dir / "baseline_matched.bin")

    # 统计全部 4 份语料与 Paloma 验证集的 13-gram 重叠率
    overlap_report = {
        "baseline_raw": paloma_13gram_overlap(out_dir / "baseline_raw.bin", args.valid_bin),
        "baseline_matched": paloma_13gram_overlap(out_dir / "baseline_matched.bin", args.valid_bin),
        "filtered_no_dedup": paloma_13gram_overlap(out_dir / "filtered_no_dedup.bin", args.valid_bin),
        "filtered_dedup_verified": paloma_13gram_overlap(out_dir / "filtered_dedup_verified.bin", args.valid_bin),
    }

    report = {
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "dedup_audit": dedup_audit,
        "token_counts": {
            "baseline_matched": int(len(matched_arr)),
            "filtered_no_dedup": n_no_dedup,
            "filtered_dedup_verified": n_dedup,
        },
        "paloma_13gram_overlap": overlap_report,
    }
    (out_dir / "ablation_audit_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
