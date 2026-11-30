# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-local DeBERTa-v2 attention and encoder adaptation."""

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.deberta_v2.modeling_deberta_v2 import (
    DebertaV2Model,
    DisentangledSelfAttention,
    make_log_bucket_position,
)

from vllm.model_executor.layers.attention.flash_deberta_attention import (
    flash_deberta_attention,
)
from vllm.triton_utils import HAS_TRITON


def deberta_attention_forward(
    module: DisentangledSelfAttention,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor,
    relative_pos: Tensor | None,
    rel_embeddings: Tensor | None,
) -> tuple[Tensor, None]:
    """Dispatch to FlashDeBERTa on supported CUDA shapes, otherwise bias-aware SDPA."""
    batch, num_heads, length, width = query.shape
    if relative_pos is not None and relative_pos.shape != (1, length, length):
        raise ValueError("DeBERTa requires a shared square relative position table")
    if attention_mask.shape != (batch, 1, length, length):
        raise ValueError("DeBERTa requires a [batch, 1, length, length] mask")
    modes = set(module.pos_att_type)
    if not modes <= {"c2p", "p2c"}:
        raise ValueError(f"Unsupported DeBERTa position modes: {module.pos_att_type}")
    scale_factor = 1 + len(modes)
    if module.relative_attention and rel_embeddings is None:
        raise ValueError("DeBERTa relative attention requires position embeddings")

    # This module is only called with the right-padded mask built by the batch adapter.
    if (
        query.is_cuda
        and HAS_TRITON
        and module.relative_attention
        and rel_embeddings is not None
        and relative_pos is not None
        and module.share_att_key
        and modes == {"c2p", "p2c"}
    ):
        relative = rel_embeddings[: 2 * module.pos_ebd_size]

        # Batch by head, not by (batch, head), so bmm doesn't copy the position table.
        def position_scores(states: Tensor, projected: Tensor) -> Tensor:
            rows = states.transpose(0, 1).flatten(1, 2)
            weights = projected.view(-1, num_heads, width).permute(1, 2, 0)
            return rows.bmm(weights).unflatten(1, (batch, length)).transpose(0, 1)

        pos_key = position_scores(query, module.key_proj(relative))
        pos_query = position_scores(key, module.query_proj(relative))
        lengths = attention_mask[:, 0, 0].sum(-1, dtype=torch.int32)
        result = flash_deberta_attention(
            query, key, value, lengths, pos_key, pos_query, relative_pos[0]
        )
    else:
        mask = attention_mask.bool()
        if module.relative_attention and modes:
            bias = module.disentangled_attention_bias(
                query.flatten(0, 1),
                key.flatten(0, 1),
                relative_pos,
                rel_embeddings,
                scale_factor,
            ).reshape(batch, num_heads, length, length)
            mask = bias.masked_fill_(~mask, torch.finfo(query.dtype).min)
        result = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, scale=(width * scale_factor) ** -0.5
        )
    return result.transpose(1, 2).reshape(batch, length, -1), None


ALL_ATTENTION_FUNCTIONS.register("vllm_deberta", deberta_attention_forward)


class FusedDebertaV2Attention(DisentangledSelfAttention):
    """Preserve Transformers' parameters and dispatch through its registry."""

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        output_attentions: bool = False,
        query_states: Tensor | None = None,
        relative_pos: Tensor | None = None,
        rel_embeddings: Tensor | None = None,
    ) -> tuple[Tensor, None]:
        if output_attentions or query_states is not None or self.training:
            raise NotImplementedError(
                "vLLM DeBERTa attention does not support attention weights, "
                "cross-query states, or training"
            )

        head_shape = (self.num_attention_heads, -1)
        query, key, value = (
            projection(hidden_states).unflatten(-1, head_shape).transpose(1, 2)
            for projection in (self.query_proj, self.key_proj, self.value_proj)
        )
        return ALL_ATTENTION_FUNCTIONS["vllm_deberta"](
            self, query, key, value, attention_mask, relative_pos, rel_embeddings
        )


def adapt_deberta_encoder(
    model: DebertaV2Model, max_model_len: int, device: torch.device
) -> None:
    """Patch attention and cache buckets before vLLM's attention fusers run.

    Safe to call with meta parameters during `Base._create_model`: the bucket
    buffer is explicitly placed on the runtime device, not on `model.device`.
    """
    if not isinstance(model, DebertaV2Model):
        raise TypeError("Expected Transformers' DebertaV2Model")
    encoder = model.encoder
    for layer in encoder.layer:
        # Preserve projection names and parameters for checkpoint loading.
        layer.attention.self.__class__ = FusedDebertaV2Attention
    buckets = None
    if encoder.relative_attention and encoder.position_buckets > 0:
        # HF's log bucketing uses CPU scalars. Cache one ID per signed offset.
        with torch.device("cpu"):
            offsets = torch.arange(1 - max_model_len, max_model_len)
            buckets = make_log_bucket_position(
                offsets, encoder.position_buckets, encoder.max_relative_positions
            ).long()
        buckets = buckets.to(device)
    model.register_buffer("relative_buckets", buckets, persistent=False)


def encode_deberta(
    model: DebertaV2Model, inputs: dict[str, Tensor], mask: Tensor
) -> Tensor:
    """Encode a padded batch without retaining hidden states from every layer.

    `inputs` supplies HF embedding inputs (e.g. `input_ids` or `inputs_embeds`);
    `mask` is the right-padded `[batch, length]` validity mask.
    """
    embedded = model.embeddings(**inputs, mask=mask)
    relative_pos = None
    if model.relative_buckets is not None:
        width = mask.shape[1]
        center = model.relative_buckets.numel() // 2
        offsets = model.relative_buckets[center + 1 - width : center + width]
        # Row q holds the buckets for q - k in ascending key order.
        relative_pos = offsets.unfold(0, width, 1).flip([-1]).unsqueeze(0)
    return model.encoder(
        embedded,
        mask,
        relative_pos=relative_pos,
        output_hidden_states=False,
        return_dict=False,
    )[0]
