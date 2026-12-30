"""MemFlow: generation-phase–aware KV cache retention for LLM inference."""

from memflow.config import GenerationPhase, MemFlowConfig, PrefetchPredictor, QuantTier
from memflow.controller import MemFlowController
from memflow.phase import AttentionEntropyPhaseDetector
from memflow.retention import PhaseConditionedRetentionPolicy
from memflow.prefetch import ProactivePrefetchManager
from memflow.predictors import build_predictor
from memflow.cache import MemFlowKVCache
from memflow import cuda_ext


def __getattr__(name: str):
    # Lazy: memflow.gpu imports torch CUDA helpers but only requires a GPU
    # at GpuMemFlowController construction time.
    if name in ("GpuMemFlowController", "GpuStepTrace"):
        from memflow import gpu

        return getattr(gpu, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = "0.2.0"
__all__ = [
    "MemFlowConfig",
    "QuantTier",
    "PrefetchPredictor",
    "MemFlowController",
    "GpuMemFlowController",
    "GpuStepTrace",
    "GenerationPhase",
    "AttentionEntropyPhaseDetector",
    "PhaseConditionedRetentionPolicy",
    "ProactivePrefetchManager",
    "build_predictor",
    "MemFlowKVCache",
    "cuda_ext",
]
