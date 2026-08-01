#!/usr/bin/env python3
"""Offline LSTM-lite calibration (paper §5.3 / Appendix C).

Generates synthetic three-phase entropy episodes, labels transitions within
horizon W, trains the PPM predictor, and writes weights.

Run::

    python -m memflow.examples.calibrate_lstm --episodes 200 --out ppm.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from memflow.config import MemFlowConfig
from memflow.controller import MemFlowController, _default_entropy_schedule
from memflow.prefetch import LSTMLite, ProactivePrefetchManager


def _collect_episode(
    prompt_len: int,
    gen_len: int,
    seed: int,
    cfg: MemFlowConfig,
) -> tuple[np.ndarray, np.ndarray]:
    ctrl = MemFlowController(
        cfg,
        num_layers=4,
        num_kv_heads=4,
        head_dim=32,
    )
    # Disable max transitions limit interference by using fresh AEPD
    traces = ctrl.run_synthetic_episode(prompt_len, gen_len, seed=seed)
    feats = []
    # Rebuild feature history as recorded by AEPD after each step
    # Re-run feature extraction from traces + detector state history
    aepd = ctrl.cache.aepd
    # Reconstruct per-step features from entropy + CUSUM path by replaying
    detector = type(aepd)(cfg)
    for tr in traces:
        detector.update(tr.entropy, tr.step)
        feats.append(detector.feature_vector())
    feats_arr = np.stack(feats, axis=0)
    transition_steps = [e.step for e in aepd.events]
    # Map absolute decode steps to episode indices
    step0 = traces[0].step
    rel = [s - step0 for s in transition_steps]
    labels = ProactivePrefetchManager.build_labels(
        rel, T=len(traces), horizon=cfg.ppm_horizon
    )
    return feats_arr, labels


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Calibrate MemFlow PPM LSTM-lite")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--prompt-len", type=int, default=1024)
    p.add_argument("--gen-len", type=int, default=400)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--out", type=str, default="ppm_lstm.pt")
    args = p.parse_args(argv)

    cfg = MemFlowConfig(m_max_tokens=args.prompt_len)
    episodes = []
    for i in range(args.episodes):
        episodes.append(
            _collect_episode(args.prompt_len, args.gen_len, seed=i, cfg=cfg)
        )

    ppm = ProactivePrefetchManager(cfg)
    stats = ppm.fit(episodes, epochs=args.epochs)
    out = Path(args.out)
    ppm.save_weights(str(out))
    print(f"Trained on n={int(stats['n'])} windows, last_loss={stats['loss']:.4f}")
    print(f"Wrote {out.resolve()}")


if __name__ == "__main__":
    main()
