"""AI Infra 性能剖析器（CUDA Event 零阻塞分段计时）与本地/WandB 统一日志记录器。"""

from __future__ import annotations

import json
import subprocess
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch


class StepProfiler:
    """记录单次迭代的 10 项细粒度耗时，避免在 microbatch 间引入额外 CUDA 同步开销。"""

    def __init__(self, device: torch.device | str | None = None) -> None:
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.use_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self._cpu_times: dict[str, float] = defaultdict(float)
        self._cuda_events: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = defaultdict(list)
        self._active_cuda: dict[str, torch.cuda.Event] = {}
        self._active_cpu: dict[str, float] = {}
        self._iter_start: float = time.perf_counter()

    def reset(self) -> None:
        self._cpu_times.clear()
        self._cuda_events.clear()
        self._active_cuda.clear()
        self._active_cpu.clear()
        self._iter_start = time.perf_counter()

    @contextmanager
    def cpu_section(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._cpu_times[name] += time.perf_counter() - t0

    def cuda_start(self, name: str) -> None:
        if self.use_cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self._active_cuda[name] = ev
        else:
            self._active_cpu[name] = time.perf_counter()

    def cuda_end(self, name: str) -> None:
        if self.use_cuda:
            start_ev = self._active_cuda.pop(name, None)
            if start_ev is None:
                return
            end_ev = torch.cuda.Event(enable_timing=True)
            end_ev.record()
            self._cuda_events[name].append((start_ev, end_ev))
        else:
            t0 = self._active_cpu.pop(name, None)
            if t0 is not None:
                self._cpu_times[name] += time.perf_counter() - t0

    @contextmanager
    def cuda_section(self, name: str):
        self.cuda_start(name)
        try:
            yield
        finally:
            self.cuda_end(name)

    def finalize_step(self) -> dict[str, float]:
        """在迭代末统一同步一次 CUDA 流并汇总全部 10 项耗时（单位：秒）。"""
        if self.use_cuda and self._cuda_events:
            torch.cuda.synchronize(self.device)

        times: dict[str, float] = {
            "time_rollout_s": 0.0,
            "time_reward_s": 0.0,
            "time_advantage_s": 0.0,
            "time_old_log_probs_s": 0.0,
            "time_forward_s": 0.0,
            "time_backward_s": 0.0,
            "time_optimizer_step_s": 0.0,
            "time_weight_sync_s": 0.0,
            "time_validation_s": 0.0,
            "time_total_iter_s": 0.0,
        }

        for name, val in self._cpu_times.items():
            key = f"time_{name}_s"
            times[key] = times.get(key, 0.0) + val

        for name, pairs in self._cuda_events.items():
            ms_total = sum(s.elapsed_time(e) for s, e in pairs)
            key = f"time_{name}_s"
            times[key] = times.get(key, 0.0) + ms_total / 1000.0

        times["time_total_iter_s"] = time.perf_counter() - self._iter_start
        return {k: round(v, 5) for k, v in times.items()}


def query_gpu_stats(gpu_indices: list[int]) -> dict[str, float]:
    """轻量读取指定物理 GPU 的利用率与显存占用（失败时静默返回空字典）。"""
    if not gpu_indices:
        return {}
    try:
        idx_arg = ",".join(str(i) for i in gpu_indices)
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={idx_arg}",
                "--query-gpu=index,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        )
        stats: dict[str, float] = {}
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 3:
                gid, util, mem = parts
                stats[f"gpu{gid}_util_pct"] = float(util)
                stats[f"gpu{gid}_mem_used_mib"] = float(mem)
        return stats
    except Exception:
        return {}


class ExperimentLogger:
    """同时支持本地 JSONL 落盘与可选 WandB（online / offline / disabled）的日志器。"""

    def __init__(
        self,
        out_dir: str | Path,
        run_name: str,
        config: dict[str, Any],
        wandb_mode: str = "offline",
        wandb_project: str = "cs336-a5-grpo",
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.out_dir / "metrics.jsonl"
        self.rollouts_dir = self.out_dir / "rollouts"
        self.rollouts_dir.mkdir(parents=True, exist_ok=True)

        (self.out_dir / "config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        self._wandb_run = None
        if wandb_mode in ("online", "offline"):
            try:
                import wandb

                self._wandb_run = wandb.init(
                    project=wandb_project,
                    name=run_name,
                    config=config,
                    mode=wandb_mode,
                    dir=str(self.out_dir),
                    reinit=True,
                )
            except Exception as exc:
                print(f"[warn] WandB init failed ({exc}); continuing with local JSONL logging only.", flush=True)

    def log_metrics(self, record: dict[str, Any], step: int | None = None) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self._wandb_run is not None:
            self._wandb_run.log(record, step=step)

    def log_rollouts(self, step: int, samples: list[dict[str, Any]]) -> None:
        path = self.rollouts_dir / f"step_{step:04d}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for item in samples:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    def save_summary(self, summary: dict[str, Any]) -> None:
        (self.out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def close(self) -> None:
        if self._wandb_run is not None:
            self._wandb_run.finish()
