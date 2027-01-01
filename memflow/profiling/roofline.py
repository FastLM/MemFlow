"""GQA-corrected traffic ratio and KV footprint helpers.

ρ(S, B, g) = (B · S) / (g · d)
BW_KV = 4 · L · H_kv · d_k · b_e · S
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelGeom:
    num_layers: int = 32
    hidden_size: int = 4096
    num_q_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    dtype_bytes: int = 2  # bf16 / fp16


def gqa_traffic_ratio(
    seq_len: int,
    batch: int,
    *,
    hidden_size: int = 4096,
    num_q_heads: int = 32,
    num_kv_heads: int = 8,
) -> float:
    """ρ(S, B, g) = B S / (g d), g = H / H_kv."""
    g = num_q_heads / max(num_kv_heads, 1)
    return (batch * seq_len) / (g * hidden_size)


def estimate_kv_bytes(
    seq_len: int,
    batch: int = 1,
    geom: ModelGeom | None = None,
) -> float:
    """Total KV bytes for batch × seq (keys+values, all layers)."""
    g = geom or ModelGeom()
    per_tok = 2 * g.num_layers * g.num_kv_heads * g.head_dim * g.dtype_bytes
    return float(batch * seq_len * per_tok)


def bandwidth_bound(
    seq_len: int,
    batch: int,
    *,
    threshold: float = 1.0,
    **kwargs,
) -> bool:
    """Heuristic: ρ > threshold ⇒ KV-bandwidth dominated."""
    return gqa_traffic_ratio(seq_len, batch, **kwargs) > threshold


@dataclass(frozen=True)
class HardwareProfile:
    """Vendor-spec peaks (dense bf16 tensor TFLOPS, not measured)."""

    name: str
    hbm_gb: float
    hbm_tb_s: float
    tflops: float
    tdp_w: float


HARDWARE = {
    p.name: p
    for p in (
        HardwareProfile("A100", 80, 2.0, 312, 400),
        HardwareProfile("H100", 80, 3.35, 989, 700),
        HardwareProfile("B200", 180, 8.0, 2250, 1000),
        HardwareProfile("RTX4090", 24, 1.008, 165, 450),
        # RTX 4060 Laptop: 8 GB GDDR6, 256 GB/s, dense FP16 tensor ~23.22 TFLOPS.
        HardwareProfile("RTX4060", 8, 0.256, 23.22, 115),
    )
}


def detect_profile(device_name: str) -> HardwareProfile:
    """Match a CUDA device name to a vendor-spec profile.

    Longer keys are tried first so ``RTX4060`` is not confused with a
    shorter substring. Unknown devices raise instead of silently using A100.
    """
    key = device_name.upper().replace(" ", "").replace("-", "")
    for name, prof in sorted(HARDWARE.items(), key=lambda kv: -len(kv[0])):
        if name in key:
            return prof
    if "4060" in key:
        return HARDWARE["RTX4060"]
    if "4090" in key:
        return HARDWARE["RTX4090"]
    raise KeyError(f"no hardware profile for device {device_name!r}")
