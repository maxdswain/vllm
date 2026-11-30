# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeBERTa-v2 model with vLLM-dispatched disentangled attention."""

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.deberta_v2.modeling_deberta_v2 import (
    DebertaV2Model as HFDebertaV2Model,
)
from transformers.models.deberta_v2.modeling_deberta_v2 import (
    DisentangledSelfAttention,
    make_log_bucket_position,
)

from vllm import envs
from vllm.model_executor.layers.attention.flash_deberta_attention import (
    flash_deberta_attention,
)
from vllm.model_executor.models.interfaces_base import attn_type
from vllm.model_executor.models.transformers.base import Base
from vllm.model_executor.models.transformers.pooling import EmbeddingMixin
from vllm.model_executor.offloader.base import NoopOffloader
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import async_tensor_h2d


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

    # This module is only called with the right-padded mask built by _encode.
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


@attn_type("encoder_only")
class DebertaV2Backbone(Base):
    """Adapt vLLM's packed pooling batches to the padded Transformers encoder."""

    def __init__(self, *, vllm_config, prefix: str = ""):
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError("DeBERTa requires tensor and pipeline parallel size 1")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.max_batch_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        encoder = self.model.encoder
        buckets = None
        if encoder.relative_attention and encoder.position_buckets > 0:
            # HF's log bucketing uses CPU scalars. Cache one ID per signed offset.
            limit = self.model_config.max_model_len
            with torch.device("cpu"):
                offsets = torch.arange(1 - limit, limit)
                buckets = make_log_bucket_position(
                    offsets, encoder.position_buckets, encoder.max_relative_positions
                ).long()
            buckets = buckets.to(self.model.device)
        self.register_buffer("relative_buckets", buckets, persistent=False)
        if not current_platform.uses_standalone_cpu_model_runner():
            self.get_model_state_cls = self._model_state_cls

    @staticmethod
    def _model_state_cls():
        from vllm.v1.worker.gpu.model_states.default import DefaultModelState

        class DebertaModelState(DefaultModelState):
            def prepare_inputs(self, input_batch, req_states) -> dict[str, Tensor]:
                lengths = torch.from_numpy(input_batch.num_scheduled_tokens)
                return {"sequence_lengths_cpu": lengths}

        return DebertaModelState

    def recursive_replace(self) -> None:
        # For ordinary single-GPU inference the HF layers already run the same GEMMs.
        if (
            not current_platform.is_cuda()
            or self.quant_config
            or self.vllm_config.lora_config
            or envs.VLLM_BATCH_INVARIANT
            or not isinstance(self._offloader(), NoopOffloader)
        ):
            super().recursive_replace()

    def _decorate_for_torch_compile(self) -> None:
        return

    def _create_attention_instances(self, prefix: str = "") -> None:
        # Disentangled attention needs neither a KV cache nor a vLLM Attention.
        return

    def _create_model(self) -> HFDebertaV2Model:
        model = super()._create_model()
        if not isinstance(model, HFDebertaV2Model):
            raise TypeError("Expected Transformers' DebertaV2Model")
        for layer in model.encoder.layer:
            # Only replace forward; keep the HF projections and buffers in place.
            layer.attention.self.__class__ = FusedDebertaV2Attention
        return model

    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        intermediate_tensors=None,
        inputs_embeds: Tensor | None = None,
        *,
        sequence_lengths_cpu: Tensor | None = None,
        **kwargs,
    ) -> Tensor:
        if kwargs.get("token_type_ids") is not None:
            raise ValueError("DeBERTa pooling does not support token_type_ids")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError(
                "DeBERTa expects exactly one of input_ids or inputs_embeds"
            )
        tokens = input_ids if input_ids is not None else inputs_embeds
        assert tokens is not None
        if sequence_lengths_cpu is not None:
            lengths = sequence_lengths_cpu.tolist()
        elif positions.is_cpu:
            starts = (positions.flatten() == 0).nonzero().flatten()
            lengths = starts.diff(append=starts.new_tensor([tokens.shape[0]])).tolist()
        else:
            raise ValueError("DeBERTa requires scheduled sequence lengths")
        total = sum(lengths)
        if not lengths or min(lengths) < 1 or total > tokens.shape[0]:
            raise ValueError("DeBERTa requires positive sequence lengths within input")
        packed = self._encode(tokens[:total], lengths)
        padding = tokens.shape[0] - total
        return F.pad(packed, (0, 0, 0, padding)) if padding else packed

    def _encode(self, tokens: Tensor, lengths: list[int]) -> Tensor:
        batch, width = len(lengths), max(lengths)
        if batch > 1 and batch * width > self.max_batch_tokens:
            mid = len(lengths) // 2
            cut = sum(lengths[:mid])
            left = self._encode(tokens[:cut], lengths[:mid])
            right = self._encode(tokens[cut:], lengths[mid:])
            return torch.cat((left, right))
        uniform = tokens.shape[0] == batch * width
        if uniform:
            padded = tokens.unflatten(0, (batch, width))
            mask = tokens.new_ones((batch, width), dtype=torch.uint8)
        else:
            padded = torch.nn.utils.rnn.pad_sequence(
                tokens.split(lengths), batch_first=True
            )
            sizes = async_tensor_h2d(lengths, tokens.device, torch.long)
            mask = (torch.arange(width, device=tokens.device) < sizes[:, None]).byte()
        inputs = {"input_ids" if tokens.ndim == 1 else "inputs_embeds": padded}
        # Bypass HF's z-step refinement, which retains every layer's output.
        embedded = self.model.embeddings(**inputs, mask=mask)
        relative_pos = None
        if self.relative_buckets is not None:
            center = self.relative_buckets.numel() // 2
            offsets = self.relative_buckets[center + 1 - width : center + width]
            # Row q holds the buckets for q - k in ascending key order.
            relative_pos = offsets.unfold(0, width, 1).flip([-1]).unsqueeze(0)
        hidden = self.model.encoder(
            embedded,
            mask,
            relative_pos=relative_pos,
            output_hidden_states=False,
            return_dict=False,
        )[0]
        if uniform:
            return hidden.flatten(0, 1)
        return torch.cat([row[:n] for row, n in zip(hidden, lengths, strict=True)])


class DebertaV2Model(DebertaV2Backbone, EmbeddingMixin):
    """Standalone DeBERTa with the Transformers backend's embedding pooler."""

    # Microsoft also publishes a separate pretraining generator in a .bin file.
    allow_patterns_overrides = [
        "model.safetensors",
        "model-*.safetensors",
        "*.safetensors",
        "pytorch_model.bin",
        "pytorch_model-*.bin",
        "*.pt",
    ]

    def __init__(self, *, vllm_config, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.ignore_unexpected_prefixes.extend(("lm_predictions.", "mask_predictions."))
        self.ignore_unexpected_suffixes.append("embeddings.word_embeddings._weight")
