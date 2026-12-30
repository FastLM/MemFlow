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

import torch

from memflow.profiling.roofline import (
    HARDWARE,
    ModelGeom,
    detect_profile,
    estimate_kv_bytes,
    gqa_traffic_ratio,
)


@dataclass
class BWSweepConfig:
    T_end: int = 1000
    T_warm: int = 50
    seq_lens: List[int] = field(default_factory=lambda: [4096, 8192, 16384, 32768, 65536])
    batches: List[int] = field(default_factory=lambda: [1, 4, 8, 16])
    geom: ModelGeom = field(default_factory=ModelGeom)
    device: str = "cuda"
    seed: int = 0
    hardware: Optional[str] = None  # key of HARDWARE; auto-detected on CUDA
    peak_hbm_tb_s: Optional[float] = None
    peak_tflops: Optional[float] = None


@dataclass
class BWSweepPoint:
    seq_len: int
    batch: int
    rho: float
    bytes_per_step: float
    ms_per_step: float
    gbps: float
    hbm_util_pct: float  # vs profile peak
    arith_util_pct: float  # vs profile peak


@dataclass
class BWSweepResult:
    points: List[BWSweepPoint]
    peak_hbm_tb_s: float = 2.0
    peak_tflops: float = 312.0
    device: str = "cuda"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "peak_hbm_tb_s": self.peak_hbm_tb_s,
            "peak_tflops": self.peak_tflops,
            "device": self.device,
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


def measure_cpu_peaks() -> tuple[float, float]:
    """Measured host read bandwidth (TB/s) and matmul throughput (TFLOPS)."""
    x = torch.ones(32 * 1024 * 1024)
    x.sum()
    t0 = time.perf_counter()
    for _ in range(5):
        x.sum()
    bw = 5 * x.numel() * 4 / (time.perf_counter() - t0) / 1e12
    a = torch.randn(1024, 1024)
    a @ a
    t0 = time.perf_counter()
    for _ in range(5):
        a @ a
    return bw, 5 * 2 * 1024**3 / (time.perf_counter() - t0) / 1e12


@torch.no_grad()
def run_bw_sweep(config: Optional[BWSweepConfig] = None) -> BWSweepResult:
    cfg = config or BWSweepConfig()
    device = cfg.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    is_cuda = device.startswith("cuda")

    g = cfg.geom
    if is_cuda:
        prof = HARDWARE[cfg.hardware] if cfg.hardware else detect_profile(torch.cuda.get_device_name())
        peak_bw, peak_fl = prof.hbm_tb_s, prof.tflops
    else:
        peak_bw, peak_fl = measure_cpu_peaks()
    peak_bw = cfg.peak_hbm_tb_s or peak_bw
    peak_fl = cfg.peak_tflops or peak_fl

    dtype = torch.float16 if is_cuda else torch.float32
    elem = 2 if is_cuda else 4
    layer = ModelGeom(1, g.hidden_size, g.num_q_heads, g.num_kv_heads, g.head_dim, elem)
    group = max(1, g.num_q_heads // g.num_kv_heads)
    torch.manual_seed(cfg.seed)
    points: List[BWSweepPoint] = []

    for S in cfg.seq_lens:
        for B in cfg.batches:
            H, D = g.num_kv_heads, g.head_dim
            k = torch.randn(B, H, S, D, device=device, dtype=dtype)
            v = torch.randn(B, H, S, D, device=device, dtype=dtype)
            q = torch.randn(B, H, group, D, device=device, dtype=dtype)  # GQA
            for _ in range(min(cfg.T_warm, 10 if is_cuda else 2)):
                _attn_kv_step(k, v, q)

            n_steps = max(1, cfg.T_end - cfg.T_warm)
            if is_cuda:
                starter = torch.cuda.Event(enable_timing=True)
                ender = torch.cuda.Event(enable_timing=True)
                starter.record()
                for _ in range(n_steps):
                    _attn_kv_step(k, v, q)
                ender.record()
                torch.cuda.synchronize()
                ms_total = starter.elapsed_time(ender)
            else:
                n_steps = min(n_steps, 20)
                t0 = time.perf_counter()
                for _ in range(n_steps):
                    _attn_kv_step(k, v, q)
                ms_total = (time.perf_counter() - t0) * 1e3

            ms_per = ms_total / n_steps
            sec = max(ms_per / 1e3, 1e-12)
            b_step = estimate_kv_bytes(S, B, layer)  # one layer is timed
            gbps = b_step / 1e9 / sec
            flops = 4.0 * B * H * group * S * D  # QK^T + AV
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
                    hbm_util_pct=100.0 * gbps / (peak_bw * 1e3),
                    arith_util_pct=100.0 * (flops / 1e12 / sec) / peak_fl,
                )
            )
            del k, v

    return BWSweepResult(points=points, peak_hbm_tb_s=peak_bw, peak_tflops=peak_fl, device=device)
