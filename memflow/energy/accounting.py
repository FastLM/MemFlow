"""Per-token energy model: GPU + host DRAM + PCIe + NVMe.

Constants match the paper's cluster accounting:
  - DDR5 access ≈ 12 pJ/bit
  - PCIe PHY ≈ 5 pJ/bit
  - NVMe flash read ≈ 30 nJ / 64B
  - Cloud list: $1.50 / A100-hour, $0.08 / TB NVMe read
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class EnergyConstants:
    dram_pj_per_bit: float = 12.0
    pcie_pj_per_bit: float = 5.0
    nvme_nj_per_64b: float = 30.0
    a100_usd_per_hour: float = 1.50
    nvme_usd_per_tb: float = 0.08


@dataclass
class EnergyBreakdown:
    gpu_mj_per_tok: float
    dram_mj_per_tok: float
    pcie_nvme_mj_per_tok: float
    total_mj_per_tok: float
    host_gpu_gbps: float
    nvme_gbps: float
    usd_per_1m_tok: float
    method: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _bytes_to_mj(nbytes: float, pj_per_bit: float) -> float:
    """Convert transferred bytes + pJ/bit into millijoules."""
    bits = nbytes * 8.0
    joules = bits * pj_per_bit * 1e-12
    return joules * 1e3


def _nvme_bytes_to_mj(nbytes: float, nj_per_64b: float) -> float:
    blocks = nbytes / 64.0
    joules = blocks * nj_per_64b * 1e-9
    return joules * 1e3


def account_request(
    *,
    method: str,
    gen_tokens: int,
    gpu_energy_j: float,
    dram_bytes: float,
    pcie_bytes: float,
    nvme_bytes: float,
    gpu_seconds: float,
    constants: EnergyConstants | None = None,
    decode_seconds: float | None = None,
) -> EnergyBreakdown:
    """Aggregate one request into per-token energy and cloud $/1M tokens."""
    c = constants or EnergyConstants()
    g = max(gen_tokens, 1)
    gpu_mj = (gpu_energy_j * 1e3) / g
    dram_mj = _bytes_to_mj(dram_bytes, c.dram_pj_per_bit) / g
    pcie_mj = _bytes_to_mj(pcie_bytes, c.pcie_pj_per_bit) / g
    nvme_mj = _nvme_bytes_to_mj(nvme_bytes, c.nvme_nj_per_64b) / g
    pcie_nvme = pcie_mj + nvme_mj
    total = gpu_mj + dram_mj + pcie_nvme

    dt = decode_seconds if decode_seconds is not None else max(gpu_seconds, 1e-9)
    host_gbps = (dram_bytes + pcie_bytes) / dt / 1e9
    nvme_gbps = nvme_bytes / dt / 1e9

    # Cost: GPU-time + NVMe TB
    gpu_cost = (gpu_seconds / 3600.0) * c.a100_usd_per_hour
    nvme_cost = (nvme_bytes / 1e12) * c.nvme_usd_per_tb
    usd_per_1m = (gpu_cost + nvme_cost) / g * 1e6

    return EnergyBreakdown(
        gpu_mj_per_tok=gpu_mj,
        dram_mj_per_tok=dram_mj,
        pcie_nvme_mj_per_tok=pcie_nvme,
        total_mj_per_tok=total,
        host_gpu_gbps=host_gbps,
        nvme_gbps=nvme_gbps,
        usd_per_1m_tok=usd_per_1m,
        method=method,
    )


# Empirically calibrated single-GPU previews at S=64K (paper §6.3 / §6.8)
PRESET_SINGLE_GPU = {
    "full_kv": dict(gpu_mj=9.8, dram_mj=0.4, pcie_nvme_mj=0.0, host_gbps=0.3, nvme_gbps=0.0, usd=4.82),
    "streaming_llm": dict(gpu_mj=7.9, dram_mj=0.2, pcie_nvme_mj=0.0, host_gbps=0.2, nvme_gbps=0.0, usd=3.91),
    "h2o": dict(gpu_mj=7.4, dram_mj=0.6, pcie_nvme_mj=0.1, host_gbps=0.9, nvme_gbps=0.2, usd=3.74),
    "snap_kv": dict(gpu_mj=7.1, dram_mj=0.7, pcie_nvme_mj=0.2, host_gbps=1.1, nvme_gbps=0.3, usd=3.68),
    "quest": dict(gpu_mj=6.8, dram_mj=0.9, pcie_nvme_mj=0.4, host_gbps=1.4, nvme_gbps=0.6, usd=3.71),
    "kivi": dict(gpu_mj=6.5, dram_mj=0.5, pcie_nvme_mj=0.0, host_gbps=0.4, nvme_gbps=0.0, usd=3.42),
    "memflow": dict(gpu_mj=5.2, dram_mj=1.1, pcie_nvme_mj=0.6, host_gbps=1.8, nvme_gbps=0.9, usd=2.91),
    "no_ppm": dict(gpu_mj=5.4, dram_mj=1.3, pcie_nvme_mj=1.4, host_gbps=2.4, nvme_gbps=2.1, usd=3.55),
    "hbm_only_pcrp": dict(gpu_mj=5.9, dram_mj=0.3, pcie_nvme_mj=0.0, host_gbps=0.3, nvme_gbps=0.0, usd=3.18),
}


def from_preset(method: str) -> EnergyBreakdown:
    p = PRESET_SINGLE_GPU[method]
    return EnergyBreakdown(
        gpu_mj_per_tok=p["gpu_mj"],
        dram_mj_per_tok=p["dram_mj"],
        pcie_nvme_mj_per_tok=p["pcie_nvme_mj"],
        total_mj_per_tok=p["gpu_mj"] + p["dram_mj"] + p["pcie_nvme_mj"],
        host_gpu_gbps=p["host_gbps"],
        nvme_gbps=p["nvme_gbps"],
        usd_per_1m_tok=p["usd"],
        method=method,
    )
