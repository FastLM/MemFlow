"""HuggingFace Transformers hook that drives MemFlow from attention probs.

Enable with ``output_attentions=True`` (or a custom attention processor that
exposes probabilities). For FlashAttention paths that do not materialize the
full attention matrix, feed kernel-side entropy reductions via
``controller.cache.aepd.update(e_t, step)`` instead.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from memflow.config import MemFlowConfig
from memflow.controller import MemFlowController


class MemFlowAttentionHook:
    """Register on a causal LM; call ``begin_generate`` / ``on_forward``.

    Example::

        ctrl = MemFlowController(num_layers=32, num_kv_heads=8, head_dim=128)
        hook = MemFlowAttentionHook(ctrl)
        hook.begin_generate(prompt_len=len(input_ids[0]))
        # inside generate loop after each forward with output_attentions=True:
        hook.on_forward(outputs.attentions, step=current_len)
    """

    def __init__(
        self,
        controller: Optional[MemFlowController] = None,
        config: Optional[MemFlowConfig] = None,
        **controller_kwargs: Any,
    ) -> None:
        self.controller = controller or MemFlowController(config, **controller_kwargs)
        self._prompt_len = 0
        self._started = False

    def begin_generate(self, prompt_len: int) -> None:
        self._prompt_len = prompt_len
        self._started = True
        self.controller.on_prefill(prompt_len)

    def on_forward(
        self,
        attentions: tuple,
        step: int,
        *,
        layer_index: int = -1,
    ) -> None:
        """Update MemFlow from a tuple of per-layer attention tensors.

        Each tensor is typically ``(batch, heads, q_len, kv_len)``. We use the
        last query position of batch 0 and stack layers → (L, H, kv_len).
        """
        if not self._started:
            raise RuntimeError("call begin_generate() before on_forward()")
        if attentions is None:
            raise ValueError(
                "attentions is None; set output_attentions=True or pass entropy"
            )

        layers = []
        for attn in attentions:
            # attn: (B, H, q, kv)
            a = attn[0, :, -1, :].detach().float().cpu()  # (H, kv)
            layers.append(a)
        stacked = torch.stack(layers, dim=0).numpy()  # (L, H, kv)
        self.controller.on_decode_step(step, stacked)

    @property
    def retained_mask(self) -> torch.Tensor:
        return self.controller.attention_mask_over_prefix(
            max(self._prompt_len, 1)
        )
