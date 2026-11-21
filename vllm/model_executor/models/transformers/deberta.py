# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused DeBERTa-v2 attention for the Transformers modeling backend."""

import torch
from torch import Tensor
from transformers.models.deberta_v2.modeling_deberta_v2 import (
    DisentangledSelfAttention,
)

from vllm.model_executor.layers.attention.flash_deberta_attention import (
    flash_deberta_attention,
)
from vllm.triton_utils import HAS_TRITON


class FusedDebertaV2Attention(DisentangledSelfAttention):
    """Preserve Transformers' projections while fusing relative attention."""

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        output_attentions: bool = False,
        query_states: Tensor | None = None,
        relative_pos: Tensor | None = None,
        rel_embeddings: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        batch, length, _ = hidden_states.shape
        if (
            not hidden_states.is_cuda
            or not HAS_TRITON
            or output_attentions
            or query_states is not None
            or self.training
            or not self.share_att_key
            or not {"p2c", "c2p"}.issubset(self.pos_att_type)
            or rel_embeddings is None
            or relative_pos is None
            or relative_pos.shape != (1, length, length)
        ):
            return super().forward(
                hidden_states,
                attention_mask,
                output_attentions=output_attentions,
                query_states=query_states,
                relative_pos=relative_pos,
                rel_embeddings=rel_embeddings,
            )

        def heads(x: Tensor) -> Tensor:
            return x.unflatten(-1, (self.num_attention_heads, -1)).transpose(1, 2)

        query = heads(self.query_proj(hidden_states))
        key = heads(self.key_proj(hidden_states))
        value = heads(self.value_proj(hidden_states))
        relative = rel_embeddings[: 2 * self.pos_ebd_size].unsqueeze(0)
        pos_key = query @ heads(self.key_proj(relative)).transpose(-1, -2)
        pos_query = key @ heads(self.query_proj(relative)).transpose(-1, -2)
        # The encoder expands the right-padding mask to [batch, 1, length, length].
        lengths = attention_mask[:, 0, 0].sum(-1, dtype=torch.int32)
        context = flash_deberta_attention(
            query,
            key,
            value,
            lengths,
            pos_key,
            pos_query,
            relative_pos[0],
        )
        return context.transpose(1, 2).reshape(batch, length, -1), None
