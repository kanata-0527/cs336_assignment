"""Phase 1: 使用 vLLM 在 GSM8K 上评测三种 Prompt 基线并保存逐题明细用于错例分析。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cs336_alignment.prompts_utils import (
    classify_response_category,
    format_prompt,
    get_reward_fn,
    get_sampling_params,
    load_gsm8k_dataset,
    parse_extracted_answer,
)
from cs336_alignment.vllm_utils import VLLMServer


def evaluate_prompt(
    server: VLLMServer,
    prompt_name: str,
    examples: list,
    out_dir: Path,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    batch_size: int | None,
) -> dict:
    """对单种 Prompt 执行全量/子集推理、判分与结果落盘。"""
    prompts = [format_prompt(prompt_name, ex.question) for ex in examples]
    sampling_params = get_sampling_params(
        prompt_name=prompt_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        n=1,
        seed=seed,
    )
    reward_fn = get_reward_fn(prompt_name)

    t0 = time.perf_counter()
    completions = server.generate_completions(prompts=prompts, sampling_params=sampling_params, batch_size=batch_size)
    gen_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    records = []
    cat_counts: Counter[str] = Counter()
    total_reward = 0.0
    total_format = 0.0
    total_answer = 0.0
    total_tokens = 0

    for idx, (ex, prompt_str, comp) in enumerate(zip(examples, prompts, completions)):
        scores = reward_fn(comp.text, ex.ground_truth)
        fmt_r = float(scores.get("format_reward", 0.0))
        ans_r = float(scores.get("answer_reward", scores["reward"]))
        tot_r = float(scores["reward"])
        cat = classify_response_category(fmt_r, ans_r)
        resp_len = len(comp.token_ids) if comp.token_ids else len(comp.text.split())

        cat_counts[cat] += 1
        total_reward += tot_r
        total_format += fmt_r
        total_answer += ans_r
        total_tokens += resp_len

        records.append(
            {
                "idx": idx,
                "question": ex.question,
                "prompt": prompt_str,
                "response": comp.text,
                "ground_truth": ex.ground_truth,
                "parsed_answer": parse_extracted_answer(prompt_name, comp.text),
                "finish_reason": comp.finish_reason,
                "response_tokens": resp_len,
                "reward": tot_r,
                "format_reward": fmt_r,
                "answer_reward": ans_r,
                "category": cat,
            }
        )
    grade_sec = time.perf_counter() - t1

    n = max(1, len(records))
    prompt_out = out_dir / prompt_name
    prompt_out.mkdir(parents=True, exist_ok=True)
    with (prompt_out / "generations.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    categories = {}
    for cat in ("correct_fmt1_ans1", "wrong_fmt1_ans0", "unformatted_fmt0_ans0"):
        cnt = cat_counts.get(cat, 0)
        categories[cat] = {"count": cnt, "ratio": round(cnt / n, 4)}

    metrics = {
        "prompt_name": prompt_name,
        "num_examples": len(records),
        "answer_accuracy": round(total_answer / n, 4),
        "format_reward": round(total_format / n, 4),
        "total_reward": round(total_reward / n, 4),
        "avg_response_tokens": round(total_tokens / n, 2),
        "total_generated_tokens": total_tokens,
        "generation_seconds": round(gen_sec, 2),
        "grading_seconds": round(grade_sec, 2),
        "inference_tokens_per_sec": round(total_tokens / max(gen_sec, 1e-6), 1),
        "categories": categories,
    }
    (prompt_out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OLMo-2-0425-1B prompting baselines on GSM8K via vLLM.")
    parser.add_argument("--model-path", type=str, required=True, help="Local model directory or HF model id")
    parser.add_argument("--data-path", type=Path, default=Path("data/gsm8k/test.jsonl"))
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=["question_only", "r1_zero", "r1_zero_three_shot"],
        choices=["question_only", "r1_zero", "r1_zero_three_shot"],
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/prompting_baselines"))
    parser.add_argument("--vllm-gpu", type=int, required=True, help="Physical GPU index for vLLM server")
    parser.add_argument("--vllm-port", type=int, default=18005, help="Non-default port to avoid colliding on shared host")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-examples", type=int, default=None, help="Limit examples for quick debug runs")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    model_path = str(Path(args.model_path).expanduser())
    examples = load_gsm8k_dataset(args.data_path, max_examples=args.max_examples)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    server = VLLMServer(
        model_id=model_path,
        port=args.vllm_port,
        gpu=args.vllm_gpu,
        seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    print(f"[start] Launching vLLM on physical GPU {args.vllm_gpu}, port {args.vllm_port}, model={model_path}", flush=True)
    server.start()
    summary: dict[str, dict] = {}
    try:
        for prompt_name in args.prompts:
            print(f"[eval] prompt={prompt_name}, n={len(examples)}...", flush=True)
            metrics = evaluate_prompt(
                server=server,
                prompt_name=prompt_name,
                examples=examples,
                out_dir=args.out_dir,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                seed=args.seed,
                batch_size=args.batch_size,
            )
            summary[prompt_name] = metrics
            print(
                f"  -> acc={metrics['answer_accuracy']:.4f}, fmt={metrics['format_reward']:.4f}, "
                f"avg_tok={metrics['avg_response_tokens']:.1f}, tok/s={metrics['inference_tokens_per_sec']:.1f}",
                flush=True,
            )
    finally:
        server.stop()

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] Saved prompting baseline summary to {args.out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
