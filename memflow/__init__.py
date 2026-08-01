"""MemFlow: generation-phase–aware KV cache retention for LLM inference."""

from memflow.config import GenerationPhase, MemFlowConfig, QuantTier
from memflow.controller import MemFlowController
from memflow.phase import AttentionEntropyPhaseDetector
from memflow.retention import PhaseConditionedRetentionPolicy
from memflow.prefetch import ProactivePrefetchManager
from memflow.cache import MemFlowKVCache
from memflow import cuda_ext

__version__ = "0.1.0"
__all__ = [
    "MemFlowConfig",
    "QuantTier",
    "MemFlowController",
    "GenerationPhase",
    "AttentionEntropyPhaseDetector",
    "PhaseConditionedRetentionPolicy",
    "ProactivePrefetchManager",
    "MemFlowKVCache",
    "cuda_ext",
]
