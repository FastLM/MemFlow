#!/usr/bin/env python3
"""BW-Sweep microbenchmark (attention + KV traffic isolation)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from memflow.profiling.bw_sweep import BWSweepConfig, run_bw_sweep
from memflow.profiling.nsight import suggest_ncu_command, suggest_nsys_command
from memflow.profiling.roofline import gqa_traffic_ratio


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="results/bw_sweep.json")
    p.add_argument("--print-ncu", action="store_true")
    args = p.parse_args()

    if args.print_ncu:
        print(suggest_ncu_command())
        print(suggest_nsys_command())
        return

    cfg = BWSweepConfig(device=args.device)
    # Keep CI / laptop runs short
    if args.device == "cpu":
        cfg.seq_lens = [1024, 2048, 4096]
        cfg.batches = [1, 4]
        cfg.T_end = 80
        cfg.T_warm = 10

    result = run_bw_sweep(cfg)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    print(f"{'S':>8} {'B':>4} {'ρ':>8} {'GB/s':>10} {'HBM%':>7} {'Arith%':>7}")
    for pt in result.points:
        print(
            f"{pt.seq_len:8d} {pt.batch:4d} {pt.rho:8.2f} {pt.gbps:10.2f} "
            f"{pt.hbm_util_pct:7.1f} {pt.arith_util_pct:7.1f}"
        )
    print(
        "example ρ(S=32768,B=8,LLaMA-3-8B)=",
        f"{gqa_traffic_ratio(32768, 8):.2f}",
    )
    print(f"Wrote {out.resolve()}")


if __name__ == "__main__":
    main()
