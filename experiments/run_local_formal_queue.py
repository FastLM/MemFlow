"""Continue the runnable RTX 4060 supplementary evaluations overnight.

Wait for an already running LongBench process, score it if complete, then run
the prepared official RULER and SCROLLS datasets sequentially on the GPU.
Every command is resumable and every exit code is recorded. This queue does
not upload results or label supplementary runs as main-model measurements.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil


def wait_for_process(pid: int) -> None:
    while True:
        try:
            process = psutil.Process(pid)
            command = " ".join(process.cmdline())
            if "experiments.generate_formal_longbench" not in command:
                break
            if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
                break
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            break
        time.sleep(30)
    print(f"LongBench process {pid} is no longer running", flush=True)


def run_step(name: str, args: list[str], status_path: Path, status: dict) -> None:
    command = [sys.executable, "-m", *args]
    print(f"Starting {name}: {' '.join(command)}", flush=True)
    started = time.time()
    env = os.environ.copy()
    env["USE_TF"] = "0"
    result = subprocess.run(command, env=env, check=False)
    status[name] = {
        "exit_code": result.returncode,
        "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
    }
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(f"Finished {name}: exit code {result.returncode}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", type=int, required=True)
    parser.add_argument("--model", default="models/Qwen2.5-0.5B-ms")
    args = parser.parse_args()
    wait_for_process(args.wait_pid)
    status_path = Path("results/formal_eval/local_queue_status.json")
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    steps = [
        ("longbench_8k_score", [
            "experiments.score_formal_longbench", "--data-dir", "data/longbench",
            "--pred-dir", "results/formal_eval/qwen05b_longbench_8k_50",
            "--official-code-dir", "data/LongBench_official_config",
            "--context-window", "8192", "--expected-per-task", "50",
            "--out", "results/formal_eval/qwen05b_longbench_8k_50/score.json",
        ]),
        ("ruler_32k_generate", [
            "experiments.generate_formal_ruler", "--model", args.model,
            "--data-root", "data/ruler_qwen_32k_full",
            "--out-dir", "results/formal_eval/qwen05b_ruler_32k_full",
            "--context-window", "32768", "--max-new-tokens", "128",
        ]),
        ("ruler_32k_score", [
            "experiments.score_formal_ruler",
            "--data-root", "data/ruler_qwen_32k_full",
            "--pred-root", "results/formal_eval/qwen05b_ruler_32k_full",
            "--official-repo", "data/ruler_official", "--context-window", "32768",
            "--expected-per-task", "50",
            "--out", "results/formal_eval/qwen05b_ruler_32k_full/score.json",
        ]),
        ("scrolls_8k_generate", [
            "experiments.generate_formal_scrolls", "--model", args.model,
            "--data-root", "data/scrolls",
            "--out-dir", "results/formal_eval/qwen05b_scrolls_8k_50",
            "--context-window", "8192", "--max-new-tokens", "128",
            "--limit", "50",
        ]),
        ("scrolls_8k_score", [
            "experiments.score_formal_scrolls", "--data-root", "data/scrolls",
            "--pred-root", "results/formal_eval/qwen05b_scrolls_8k_50",
            "--official-metric-dir", "data/scrolls_official_metric",
            "--context-window", "8192", "--expected-per-task", "50",
            "--out", "results/formal_eval/qwen05b_scrolls_8k_50/score.json",
        ]),
    ]
    for name, command in steps:
        if status.get(name, {}).get("exit_code") == 0:
            continue
        run_step(name, command, status_path, status)


if __name__ == "__main__":
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
