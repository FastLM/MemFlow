#!/usr/bin/env python3
"""Synthetic long-context decode demo exercising AEPD + PCRP + PPM.

Run::

    python -m memflow.examples.demo_decode --prompt-len 4096 --gen-len 500
"""

from __future__ import annotations

import argparse
import json

from memflow.config import GenerationPhase, MemFlowConfig
from memflow.controller import MemFlowController


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="MemFlow synthetic decode demo")
    p.add_argument("--prompt-len", type=int, default=4096)
    p.add_argument("--gen-len", type=int, default=500)
    p.add_argument("--m-max", type=int, default=None, help="HBM token budget M_max")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = p.parse_args(argv)

    cfg = MemFlowConfig(m_max_tokens=args.m_max or args.prompt_len)
    # LLaMA-3-8B-like GQA geometry for byte accounting
    ctrl = MemFlowController(
        cfg,
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
    )
    traces = ctrl.run_synthetic_episode(
        args.prompt_len,
        args.gen_len,
        seed=args.seed,
    )

    phase_spans = {ph.name: 0 for ph in GenerationPhase}
    for tr in traces:
        phase_spans[tr.phase.name] += 1

    summary = {
        "prompt_len": args.prompt_len,
        "gen_len": args.gen_len,
        "transitions": [
            {
                "step": e.step,
                "from": e.from_phase.name,
                "to": e.to_phase.name,
                "entropy": e.entropy,
            }
            for e in ctrl.cache.aepd.events
        ],
        "phase_steps": phase_spans,
        "final": {
            "phase": traces[-1].phase.name,
            "hbm_tokens": traces[-1].hbm_tokens,
            "budget": traces[-1].budget,
            "footprint": traces[-1].footprint,
            "entropy": traces[-1].entropy,
        },
        "controller": ctrl.cache.summary(),
    }

    if args.json:
        print(json.dumps(summary, indent=2))
        return

    print("MemFlow synthetic decode")
    print(f"  prompt={args.prompt_len}  gen={args.gen_len}  M_max={cfg.m_max_tokens}")
    print("  Phase transitions:")
    if not summary["transitions"]:
        print("    (none detected — try longer gen_len)")
    for e in summary["transitions"]:
        print(f"    t={e['step']}: {e['from']} → {e['to']}  (Ê={e['entropy']:.3f})")
    print("  Steps per phase:", phase_spans)
    f = summary["final"]
    print(
        f"  Final: phase={f['phase']}  HBM tokens={f['hbm_tokens']}/{f['budget']}  "
        f"E_t={f['entropy']:.3f}"
    )
    hbm = f["footprint"].get("hbm_fp16", 0.0)
    print(f"  HBM footprint ≈ {hbm / 1e6:.2f} MB (simulated KV bytes)")


if __name__ == "__main__":
    main()
