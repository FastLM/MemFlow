#!/usr/bin/env python3
"""Cluster-scale energy / cost table (8×A100 accounting)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from memflow.energy.cluster import ClusterConfig, ClusterEnergySimulator


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=65536)
    p.add_argument("--gen-tokens", type=int, default=128)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", type=str, default="results/energy.json")
    args = p.parse_args()

    sim = ClusterEnergySimulator(
        ClusterConfig(
            num_gpus=args.gpus,
            seq_len=args.seq_len,
            gen_tokens=args.gen_tokens,
            batch_per_gpu=args.batch,
        )
    )
    reports = sim.compare_all()
    payload = [r.to_dict() for r in reports]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"{'method':18} {'GPU':>6} {'DRAM':>6} {'PCIe+N':>7} {'Total':>6} "
        f"{'$/1M':>6} {'kW':>5}"
    )
    for r in reports:
        e = r.energy
        print(
            f"{r.method:18} {e.gpu_mj_per_tok:6.2f} {e.dram_mj_per_tok:6.2f} "
            f"{e.pcie_nvme_mj_per_tok:7.2f} {e.total_mj_per_tok:6.2f} "
            f"{e.usd_per_1m_tok:6.2f} {r.node_avg_power_kw:5.2f}"
        )
    print(f"Wrote {out.resolve()}")


if __name__ == "__main__":
    main()
