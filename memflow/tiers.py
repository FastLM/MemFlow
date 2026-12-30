"""KV tier hierarchy: HBM(fp16) → CPU(int8) → NVMe(int4/int2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch

from memflow.config import QuantTier


_BYTES = {
    QuantTier.HBM_FP16: 2,  # per element (bf16/fp16)
    QuantTier.CPU_INT8: 1,
    QuantTier.CPU_INT4: 0.5,
    QuantTier.NVME_INT4: 0.5,
    QuantTier.NVME_INT2: 0.25,
    QuantTier.EVICTED: 0.0,
}


@dataclass
class QuantizedBlock:
    """Packed KV block at a given tier."""

    token_id: int
    tier: QuantTier
    # Device / host tensors (one of key/value may be None when evicted)
    key: Optional[torch.Tensor] = None
    value: Optional[torch.Tensor] = None
    scale_k: Optional[torch.Tensor] = None
    scale_v: Optional[torch.Tensor] = None
    shape: Tuple[int, ...] = ()


@dataclass
class TierStore:
    """In-memory simulation of GPU/CPU/NVMe KV residency."""

    blocks: Dict[int, QuantizedBlock] = field(default_factory=dict)
    # Simulated NVMe spill directory contents (token_id → nbytes)
    nvme_bytes: Dict[int, int] = field(default_factory=dict)

    def put_fp16(
        self,
        token_id: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        self.blocks[token_id] = QuantizedBlock(
            token_id=token_id,
            tier=QuantTier.HBM_FP16,
            key=key.detach().to(dtype=torch.float16),
            value=value.detach().to(dtype=torch.float16),
            shape=tuple(key.shape),
        )
        self.nvme_bytes.pop(token_id, None)

    def quantize_to(
        self,
        token_id: int,
        target: QuantTier,
    ) -> QuantizedBlock:
        blk = self.blocks[token_id]
        if target == QuantTier.EVICTED:
            self.blocks[token_id] = QuantizedBlock(
                token_id=token_id,
                tier=QuantTier.EVICTED,
                shape=blk.shape,
            )
            self.nvme_bytes.pop(token_id, None)
            return self.blocks[token_id]

        if blk.key is None or blk.value is None or blk.tier == target:
            # Evicted data cannot come back; same tier is a no-op.
            return blk
        k, v = self.dequantize(token_id)

        if target == QuantTier.HBM_FP16:
            blk.key = k.to(torch.float16)
            blk.value = v.to(torch.float16)
            blk.scale_k = blk.scale_v = None
            blk.tier = target
            self.nvme_bytes.pop(token_id, None)
            return blk

        qk, sk = _symmetric_quantize(k.float(), target.bits)
        qv, sv = _symmetric_quantize(v.float(), target.bits)
        blk.key, blk.scale_k = qk, sk
        blk.value, blk.scale_v = qv, sv
        blk.tier = target

        if target.location == "nvme":
            self.nvme_bytes[token_id] = int((qk.numel() + qv.numel()) * _BYTES[target])
        else:
            self.nvme_bytes.pop(token_id, None)
        return blk

    def dequantize(self, token_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        blk = self.blocks[token_id]
        if blk.tier == QuantTier.EVICTED or blk.key is None or blk.value is None:
            raise KeyError(f"token {token_id} not materializable")
        if blk.tier == QuantTier.HBM_FP16:
            return blk.key, blk.value
        k = _symmetric_dequantize(blk.key, blk.scale_k)
        v = _symmetric_dequantize(blk.value, blk.scale_v)
        return k, v

    def footprint(self) -> Dict[str, float]:
        out: Dict[str, float] = {t.value: 0.0 for t in QuantTier}
        for blk in self.blocks.values():
            if blk.key is None:
                continue
            n = blk.key.numel() + (blk.value.numel() if blk.value is not None else 0)
            out[blk.tier.value] += n * _BYTES[blk.tier]
        return out


def _symmetric_quantize(
    x: torch.Tensor,
    bits: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor symmetric quantization to int8 storage (packed logically)."""
    if bits == 2:  # four symmetric levels {-1.5, -0.5, 0.5, 1.5}·scale
        scale = x.abs().amax().clamp(min=1e-8) / 1.5
        q = torch.clamp(torch.floor(x / scale), -2, 1).to(torch.int8)
        return q, torch.stack([scale, torch.tensor(0.5, device=x.device)]).detach()
    qmax = (1 << (bits - 1)) - 1
    scale = x.abs().amax().clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(x / scale), -qmax, qmax).to(torch.int8)
    return q, scale.detach()


def _symmetric_dequantize(
    q: torch.Tensor,
    scale: Optional[torch.Tensor],
) -> torch.Tensor:
    if scale is None:
        return q.float()
    if scale.numel() == 2:
        return (q.float() + scale[1]) * scale[0]
    return q.float() * scale


def bytes_per_token_kv(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
) -> float:
    """KV bytes per token: b_KV = 2 · L · H_kv · d_k · dtype_bytes."""
    return float(2 * num_layers * num_kv_heads * head_dim * dtype_bytes)
