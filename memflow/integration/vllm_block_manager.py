"""vLLM-style block manager shim.

Production MemFlow replaces the default block scheduler with this controller.
This module is a drop-in *interface sketch* that mirrors PagedAttention block
tables while delegating residency decisions to ``MemFlowController``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from memflow.config import MemFlowConfig, QuantTier
from memflow.controller import MemFlowController


@dataclass
class BlockMeta:
    block_id: int
    token_ids: List[int]
    tier: QuantTier = QuantTier.HBM_FP16
    refcount: int = 1


@dataclass
class MemFlowBlockManager:
    """Phase-aware block table over fixed-size KV pages."""

    block_size: int = 16
    num_gpu_blocks: int = 1024
    controller: MemFlowController = field(default_factory=MemFlowController)
    blocks: Dict[int, BlockMeta] = field(default_factory=dict)
    free_gpu: Set[int] = field(default_factory=set)
    _next_id: int = 0

    def __post_init__(self) -> None:
        self.free_gpu = set(range(self.num_gpu_blocks))
        if self.controller.cfg.m_max_tokens is None:
            self.controller.cfg.m_max_tokens = self.num_gpu_blocks * self.block_size

    def allocate(self, token_ids: List[int]) -> List[int]:
        """Allocate GPU blocks for ``token_ids`` (page-aligned)."""
        allocated: List[int] = []
        for i in range(0, len(token_ids), self.block_size):
            chunk = token_ids[i : i + self.block_size]
            if not self.free_gpu:
                self._reclaim()
            if not self.free_gpu:
                raise RuntimeError("OOM: no free GPU blocks after reclaim")
            bid = self.free_gpu.pop()
            self.blocks[bid] = BlockMeta(block_id=bid, token_ids=list(chunk))
            allocated.append(bid)
        self.controller.cache.pcrp.register_tokens(token_ids)
        return allocated

    def on_decode_attention(self, step: int, attn_probs) -> None:
        self.controller.on_decode_step(step, attn_probs)
        # Sync block tiers from PCRP token tiers (block inherits coldest token)
        for blk in self.blocks.values():
            tiers = [
                self.controller.cache.pcrp.tokens[t].tier
                for t in blk.token_ids
                if t in self.controller.cache.pcrp.tokens
            ]
            if not tiers:
                continue
            # Coldest wins for demotion
            order = [
                QuantTier.HBM_FP16,
                QuantTier.CPU_INT8,
                QuantTier.CPU_INT4,
                QuantTier.NVME_INT4,
                QuantTier.NVME_INT2,
                QuantTier.EVICTED,
            ]
            blk.tier = max(tiers, key=lambda t: order.index(t))
            if blk.tier != QuantTier.HBM_FP16 and blk.block_id not in self.free_gpu:
                # Return GPU slot when demoted
                if blk.block_id < self.num_gpu_blocks:
                    self.free_gpu.add(blk.block_id)

    def _reclaim(self) -> None:
        """Force PCRP under current phase to free GPU blocks."""
        phase = self.controller.cache.phase
        step = max(1, self.controller.cache._step)
        decision = self.controller.cache.pcrp.evict(phase, step)
        self.controller.cache._apply_tiers(decision)

    def gpu_resident_blocks(self) -> List[int]:
        return [
            bid
            for bid, b in self.blocks.items()
            if b.tier == QuantTier.HBM_FP16
        ]


def build_default_manager(config: Optional[MemFlowConfig] = None) -> MemFlowBlockManager:
    ctrl = MemFlowController(config)
    return MemFlowBlockManager(controller=ctrl)
