"""GSM8K 数据加载、Prompt 构造、官方 Grader 路由与回答分类统计。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from cs336_alignment.drgrpo_grader import (
    extract_answer,
    question_only_reward_fn,
    r1_zero_reward_fn,
)

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

PROMPT_FILES: dict[str, Path] = {
    "question_only": PROMPTS_DIR / "question_only.prompt",
    "r1_zero": PROMPTS_DIR / "r1_zero.prompt",
    "r1_zero_three_shot": PROMPTS_DIR / "r1_zero_three_shot_gsm8k.prompt",
}


@dataclass
class GSM8KExample:
    question: str
    raw_answer: str
    ground_truth: str


def extract_gsm8k_ground_truth(answer_text: str) -> str:
    """按官方约定从 '{rationale} #### {answer}' 中提取标准答案。"""
    if "####" in answer_text:
        return answer_text.split("####")[-1].strip()
    return answer_text.strip()


def load_gsm8k_dataset(path: str | Path, max_examples: int | None = None) -> list[GSM8KExample]:
    """读取 GSM8K JSONL 文件。"""
    examples: list[GSM8KExample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            examples.append(
                GSM8KExample(
                    question=item["question"],
                    raw_answer=item["answer"],
                    ground_truth=extract_gsm8k_ground_truth(item["answer"]),
                )
            )
            if max_examples is not None and len(examples) >= max_examples:
                break
    return examples


def load_prompt_template(prompt_name: str) -> str:
    if prompt_name not in PROMPT_FILES:
        raise ValueError(f"Unknown prompt_name={prompt_name}. Expected one of {list(PROMPT_FILES)}")
    return PROMPT_FILES[prompt_name].read_text(encoding="utf-8")


def format_prompt(prompt_name: str, question: str) -> str:
    template = load_prompt_template(prompt_name)
    return template.format(question=question)


def get_reward_fn(prompt_name: str) -> Callable[[str, str], dict[str, float]]:
    """根据 Prompt 类型返回对应的官方判分函数。"""
    if prompt_name == "question_only":
        return question_only_reward_fn
    if prompt_name in ("r1_zero", "r1_zero_three_shot"):
        return r1_zero_reward_fn
    raise ValueError(f"Unknown prompt_name={prompt_name}")


def get_sampling_params(
    prompt_name: str,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    n: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """构造与官方 Section 3.4 / 4.2.2 一致的 vLLM 采样参数。"""
    params: dict[str, Any] = {
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "n": n,
        "seed": seed,
    }
    # 仅对 r1_zero 系列启用 </answer> 停止串，question_only 不加停止串
    if prompt_name in ("r1_zero", "r1_zero_three_shot"):
        params["stop"] = ["</answer>"]
        params["include_stop_str_in_output"] = True
    return params


def parse_extracted_answer(prompt_name: str, response: str) -> str | None:
    """提取模型回答中的候选最终答案字符串，方便人工错例分析。"""
    if prompt_name == "question_only":
        return extract_answer(response)
    if "</think> <answer>" in response and "</answer>" in response:
        ans = response.split("<answer>")[-1].replace("</answer>", "").strip()
        if "\\boxed" in ans:
            return extract_answer(ans)
        return ans
    return None


def classify_response_category(format_reward: float, answer_reward: float) -> str:
    """按官方 Section 3.4 三分法归类模型输出。"""
    fmt_ok = format_reward >= 0.5
    ans_ok = answer_reward >= 0.5
    if fmt_ok and ans_ok:
        return "correct_fmt1_ans1"
    if fmt_ok and not ans_ok:
        return "wrong_fmt1_ans0"
    return "unformatted_fmt0_ans0"
