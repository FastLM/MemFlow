"""Trace replay harness tests."""

import json

import numpy as np

from memflow.config import MemFlowConfig
from memflow.eval.replay import load_traces, replay_baseline, replay_memflow, run_aepd, synthetic_trace


def test_replay_roundtrip(tmp_path):
    tr = synthetic_trace(200, 160, seed=0)
    cfg = MemFlowConfig()
    assert len(run_aepd(tr, cfg)["fires"]) == 2
    np.savez(tmp_path / "a.npz", entropy=tr.entropy, attn=tr.attn, prefill=tr.prefill,
             meta=json.dumps({"prompt_len": 200, "source": "x"}))
    (loaded,) = load_traces(tmp_path)
    r = replay_memflow(loaded, cfg)
    assert ((r.coverage >= 0) & (r.coverage <= 1.001)).all()
    assert r.hbm.max() <= cfg.resolve_m_max(360)
    for kind in ("h2o", "streaming", "topk"):
        b = replay_baseline(loaded, kind, 60)
        assert b.hbm.max() <= 60 and 0 < b.coverage.mean() <= 1.001
