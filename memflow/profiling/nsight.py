"""Nsight Compute helpers for MemFlow bandwidth / arithmetic profiling.

Primary workflow:
  1. ``suggest_ncu_command`` → shell line with ``--set full``
  2. Run under ``ncu`` / ``nsys``
  3. ``parse_ncu_csv`` → extract dram__bytes_* and sm__* utilization
"""

from __future__ import annotations

import csv
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class NsightConfig:
    app: str = "python -m memflow.examples.demo_decode --prompt-len 4096 --gen-len 128"
    output: str = "ncu_memflow"
    set_name: str = "full"
    kernel_regex: str = "attn|attention|gemm|memcpy"
    replay_mode: str = "kernel"


def suggest_ncu_command(cfg: Optional[NsightConfig] = None) -> str:
    """Return a copy-pasteable ``ncu`` command (A100-class node)."""
    c = cfg or NsightConfig()
    parts = [
        "ncu",
        f"--set {c.set_name}",
        f"--target-processes all",
        f"--kernel-name-base demangled",
        f"--replay-mode {c.replay_mode}",
        f"-o {c.output}",
        c.app,
    ]
    return " ".join(parts)


def suggest_nsys_command(
    app: str = "python -m memflow.examples.demo_decode --prompt-len 4096 --gen-len 128",
    output: str = "nsys_memflow",
) -> str:
    return (
        f"nsys profile -o {output} --trace=cuda,nvtx,osrt "
        f"--cuda-memory-usage=true {app}"
    )


def parse_ncu_csv(path: str | Path) -> Dict[str, float]:
    """Parse an ncu CSV export; aggregate DRAM bytes and util metrics.

    Looks for columns containing:
      dram__bytes_read.sum / dram__bytes_write.sum
      dram__throughput.avg.pct_of_peak_sustained_elapsed
      sm__throughput.avg.pct_of_peak_sustained_elapsed
    """
    path = Path(path)
    if not path.exists():
        return {}

    # ncu can emit .csv directly or via ``ncu --csv``
    text = path.read_text(encoding="utf-8", errors="ignore")
    # Skip banner lines until header
    lines = text.splitlines()
    header_idx = 0
    for i, line in enumerate(lines):
        if "ID" in line and ("Metric" in line or "Kernel" in line or "dram" in line.lower()):
            header_idx = i
            break
    reader = csv.DictReader(lines[header_idx:])
    dram_r = dram_w = 0.0
    hbm_utils: List[float] = []
    sm_utils: List[float] = []
    for row in reader:
        # Flexible key match
        items = {k.lower(): v for k, v in row.items() if k}
        metric = items.get("metric name") or items.get("metric") or ""
        metric_l = metric.lower()
        val_s = items.get("metric value") or items.get("value") or "0"
        try:
            val = float(str(val_s).replace(",", ""))
        except ValueError:
            continue
        if "dram__bytes_read" in metric_l:
            dram_r += val
        elif "dram__bytes_write" in metric_l:
            dram_w += val
        elif "dram__throughput" in metric_l and "pct" in metric_l:
            hbm_utils.append(val)
        elif "sm__throughput" in metric_l and "pct" in metric_l:
            sm_utils.append(val)

    out = {
        "dram_bytes_read": dram_r,
        "dram_bytes_write": dram_w,
        "dram_bytes_total": dram_r + dram_w,
    }
    if hbm_utils:
        out["hbm_util_pct_mean"] = sum(hbm_utils) / len(hbm_utils)
    if sm_utils:
        out["sm_util_pct_mean"] = sum(sm_utils) / len(sm_utils)
    return out


def nvml_power_sample_mj(
    duration_s: float,
    sample_hz: float = 10.0,
) -> Optional[float]:
    """Integrate NVML instantaneous power over ``duration_s`` → millijoules.

    Returns None if pynvml / GPU is unavailable.
    """
    try:
        import pynvml  # type: ignore
        import time

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        dt = 1.0 / sample_hz
        energy_j = 0.0
        t_end = time.time() + duration_s
        while time.time() < t_end:
            mw = pynvml.nvmlDeviceGetPowerUsage(handle)  # mW
            energy_j += (mw / 1000.0) * dt
            time.sleep(dt)
        pynvml.nvmlShutdown()
        return energy_j * 1e3
    except Exception:
        return None
