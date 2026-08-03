#!/usr/bin/env python3
"""Offline PPM predictor calibration.

Generates synthetic three-phase entropy episodes, labels transitions within
horizon W, trains/fits the chosen predictor, and writes weights when applicable.

Run::

    python -m memflow.examples.calibrate_ppm --predictor lstm_lite --out ppm.pt
    python -m memflow.examples.calibrate_ppm --predictor gru_lite --out ppm_gru.pt
    python -m memflow.examples.calibrate_ppm --predictor hmm
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from memflow.config import MemFlowConfig, PrefetchPredictor
from memflow.controller import MemFlowController
from memflow.prefetch import ProactivePrefetchManager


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
    traces = ctrl.run_synthetic_episode(prompt_len, gen_len, seed=seed)
    detector = type(ctrl.cache.aepd)(cfg)
    feats = []
    for tr in traces:
        detector.update(tr.entropy, tr.step)
        feats.append(detector.feature_vector())
    feats_arr = np.stack(feats, axis=0)
    transition_steps = [e.step for e in ctrl.cache.aepd.events]
    step0 = traces[0].step
    rel = [s - step0 for s in transition_steps]
    labels = ProactivePrefetchManager.build_labels(
        rel, T=len(traces), horizon=cfg.ppm_horizon
    )
    return feats_arr, labels


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Calibrate MemFlow PPM predictor")
    p.add_argument(
        "--predictor",
        type=str,
        default="lstm_lite",
        choices=[k.value for k in PrefetchPredictor],
    )
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--prompt-len", type=int, default=1024)
    p.add_argument("--gen-len", type=int, default=400)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--out", type=str, default="ppm_predictor.pt")
    args = p.parse_args(argv)

    cfg = MemFlowConfig(
        m_max_tokens=args.prompt_len,
        ppm_predictor=PrefetchPredictor(args.predictor),
    )
    episodes = [
        _collect_episode(args.prompt_len, args.gen_len, seed=i, cfg=cfg)
        for i in range(args.episodes)
    ]

    ppm = ProactivePrefetchManager(cfg)
    stats = ppm.fit(episodes, epochs=args.epochs)
    print(
        f"predictor={args.predictor}  n={int(stats['n'])}  "
        f"last_loss={stats['loss']:.4f}"
    )
    if ppm.predictor.trainable and hasattr(ppm.predictor, "state_dict"):
        out = Path(args.out)
        ppm.save_weights(str(out))
        print(f"Wrote {out.resolve()}")
    else:
        print("(no learned weights to serialize for this predictor)")


if __name__ == "__main__":
    main()
