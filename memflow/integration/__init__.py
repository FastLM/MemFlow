"""Optional integration adapters (HuggingFace Transformers / vLLM-style)."""

from memflow.integration.transformers_hook import MemFlowAttentionHook

__all__ = ["MemFlowAttentionHook"]
