"""BW-Sweep: isolate attention / KV-copy bandwidth effects.

Protocol (fixed across runs):
  T_end=1000, T_warm=50, window window τ ∈ [51, 1000]
  Synthetic KV ~ N(0,1) i.i.d.; bypass MLP / embeddings
  Effective DRAM bandwidth = mean(bytes) / kernel-only wall time
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from memflow.profiling.roofline import ModelGeom, estimate_kv_bytes, gqa_traffic_ratio


@dataclass
class BWSweepConfig:
    T_end: int = 1000
    T_warm: int = 50
    seq_lens: List[int] = field(default_factory=lambda: [4096, 8192, 16384, 32768, 65536])
    batches: List[int] = field(default_factory=lambda: [1, 4, 8, 16])
    geom: ModelGeom = field(default_factory=ModelGeom)
    device: str = "cuda"
    seed: int = 0


@dataclass
class BWSweepPoint:
    seq_len: int
    batch: int
    rho: float
    bytes_per_step: float
    ms_per_step: float
    gbps: float
    hbm_util_pct: float  # vs 2 TB/s A100 peak
    arith_util_pct: float  # proxy


@dataclass
class BWSweepResult:
    points: List[BWSweepPoint]
    peak_hbm_tb_s: float = 2.0
    peak_tflops: float = 312.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "peak_hbm_tb_s": self.peak_hbm_tb_s,
            "peak_tflops": self.peak_tflops,
            "points": [asdict(p) for p in self.points],
        }


def _attn_kv_step(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
) -> torch.Tensor:
    """Minimal decode attention over resident KV (bypass MLP)."""
    # q: (B, H, 1, D), k/v: (B, H, S, D)
    scale = q.shape[-1] ** -0.5
    logits = torch.matmul(q, k.transpose(-1, -2)) * scale
    probs = torch.softmax(logits, dim=-1)
    return torch.matmul(probs, v)


def run_bw_sweep(config: Optional[BWSweepConfig] = None) -> BWSweepResult:
    cfg = config or BWSweepConfig()
    device = cfg.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    g = cfg.geom
    points: List[BWSweepPoint] = []
    rng = np.random.default_rng(cfg.seed)

    for S in cfg.seq_lens:
        for B in cfg.batches:
            # Materialize synthetic KV once (N(0,1)); measure repeated decode reads
            H = g.num_kv_heads
            D = g.head_dim
            k = torch.randn(B, H, S, D, device=device, dtype=torch.float16)
            v = torch.randn(B, H, S, D, device=device, dtype=torch.float16)

            # Warmup
            for _ in range(min(cfg.T_warm, 10)):
                q = torch.randn(B, H, 1, D, device=device, dtype=torch.float16)
                _ = _attn_kv_step(k, v, q)
            if device == "cuda":
                torch.cuda.synchronize()

            n_steps = max(1, cfg.T_end - cfg.T_warm)
            if device == "cuda":
                starter = torch.cuda.Event(enable_timing=True)
                ender = torch.cuda.Event(enable_timing=True)
                starter.record()
                for _ in range(n_steps):
                    q = torch.randn(B, H, 1, D, device=device, dtype=torch.float16)
                    _ = _attn_kv_step(k, v, q)
                ender.record()
                torch.cuda.synchronize()
                ms_total = starter.elapsed_time(ender)
            else:
                t0 = time.perf_counter()
                for _ in range(min(n_steps, 50)):  # CPU: shorter
                    q = torch.randn(B, H, 1, D, device=device, dtype=torch.float16)
                    _ = _attn_kv_step(k, v, q)
                ms_total = (time.perf_counter() - t0) * 1e3
                n_steps = min(n_steps, 50)

            ms_per = ms_total / n_steps
            # bytes: read K+V each step (bf16)
            b_step = estimate_kv_bytes(S, B, g)
            gbps = (b_step / 1e9) / max(ms_per / 1e3, 1e-12)
            hbm_util = 100.0 * min(gbps / (cfg.peak_hbm_tb_s * 1e3), 1.0) if device == "cuda" else 0.0
            # Arithmetic util proxy from attention FLOPs / peak
            flops = 2.0 * B * H * S * D  # matmul approx
            tflops = (flops / 1e12) / max(ms_per / 1e3, 1e-12)
            arith = 100.0 * min(tflops / 312.0, 1.0)

            points.append(
                BWSweepPoint(
                    seq_len=S,
                    batch=B,
                    rho=gqa_traffic_ratio(
                        S, B, hidden_size=g.hidden_size,
                        num_q_heads=g.num_q_heads, num_kv_heads=g.num_kv_heads,
                    ),
                    bytes_per_step=b_step,
                    ms_per_step=ms_per,
                    gbps=gbps,
                    hbm_util_pct=hbm_util,
                    arith_util_pct=arith,
                )
            )
            _ = rng  # silence unused in CPU path

    return BWSweepResult(points=points)
