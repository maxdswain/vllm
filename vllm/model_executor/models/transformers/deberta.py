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
)

from vllm.model_executor.layers.attention.flash_deberta_attention import (
    flash_deberta_attention,
)
from vllm.model_executor.models.interfaces_base import attn_type
from vllm.model_executor.models.transformers.base import Base
from vllm.model_executor.models.transformers.pooling import EmbeddingMixin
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
    if relative_pos is None and module.relative_attention:
        from transformers.models.deberta_v2.modeling_deberta_v2 import (
            build_relative_position,
        )

        relative_pos = build_relative_position(
            query, key, module.position_buckets, module.max_relative_positions
        )
    if relative_pos is not None and relative_pos.shape != (1, length, length):
        raise ValueError("DeBERTa requires a shared square relative position table")
    if attention_mask.shape != (batch, 1, length, length):
        raise ValueError("DeBERTa requires a [batch, 1, length, length] mask")
    modes = set(module.pos_att_type)
    if not modes <= {"c2p", "p2c"}:
        raise ValueError(f"Unsupported DeBERTa position modes: {module.pos_att_type}")
    scale = (width * (1 + len(modes))) ** -0.5
    if module.relative_attention and (rel_embeddings is None or relative_pos is None):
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
        relative = rel_embeddings[: 2 * module.pos_ebd_size].unsqueeze(0)

        def heads(x: Tensor) -> Tensor:
            return x.unflatten(-1, (num_heads, width)).transpose(1, 2)

        pos_key = query @ heads(module.key_proj(relative)).transpose(-1, -2)
        pos_query = key @ heads(module.query_proj(relative)).transpose(-1, -2)
        lengths = attention_mask[:, 0, 0].sum(-1, dtype=torch.int32)
        result = flash_deberta_attention(
            query, key, value, lengths, pos_key, pos_query, relative_pos[0]
        )
    else:
        if module.relative_attention and modes:
            bias = module.disentangled_attention_bias(
                query.flatten(0, 1),
                key.flatten(0, 1),
                relative_pos,
                rel_embeddings,
                1 + len(modes),
            ).reshape(batch, num_heads, length, length)
            mask = bias.masked_fill_(
                ~attention_mask.bool(), torch.finfo(query.dtype).min
            )
        else:
            mask = attention_mask.bool()
        result = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, scale=scale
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

        def heads(x: Tensor) -> Tensor:
            return x.unflatten(-1, (self.num_attention_heads, -1)).transpose(1, 2)

        query, key, value = (
            heads(projection(hidden_states))
            for projection in (self.query_proj, self.key_proj, self.value_proj)
        )
        return ALL_ATTENTION_FUNCTIONS["vllm_deberta"](
            self, query, key, value, attention_mask, relative_pos, rel_embeddings
        )


class DebertaV2Backbone(Base):
    """Shared Transformers backbone for standalone DeBERTa and GLiNER2 heads.

    Token type IDs are not accepted by the vLLM pooling runner. This encoder uses
    the Transformers default (all-zero token type IDs) for every request.
    """

    def __init__(self, *, vllm_config, prefix: str = ""):
        if (
            vllm_config.parallel_config.tensor_parallel_size != 1
            or vllm_config.parallel_config.pipeline_parallel_size != 1
        ):
            raise ValueError("DeBERTa requires tensor and pipeline parallel size 1")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.max_batch_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        from vllm.platforms import current_platform

        if not current_platform.uses_standalone_cpu_model_runner():
            self.get_model_state_cls = self._model_state_cls

    @staticmethod
    def _model_state_cls():
        from vllm.v1.worker.gpu.model_states.default import DefaultModelState

        class DebertaModelState(DefaultModelState):
            def prepare_inputs(self, input_batch, req_states) -> dict[str, Tensor]:
                return {
                    "sequence_lengths_cpu": torch.from_numpy(
                        input_batch.num_scheduled_tokens
                    )
                }

        return DebertaModelState

    def _decorate_for_torch_compile(self) -> None:
        return

    def _create_attention_instances(self, prefix: str = "") -> None:
        # DeBERTa dispatches with its own bias-aware Transformers interface;
        # there is no KV cache or vLLM Attention instance to allocate.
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
        packed = self._encode(tokens[:total], lengths, is_embeds=input_ids is None)
        padding = tokens.shape[0] - total
        return F.pad(packed, (0, 0, 0, padding)) if padding else packed

    def _encode(self, tokens: Tensor, lengths: list[int], *, is_embeds: bool) -> Tensor:
        width = max(lengths)
        if len(lengths) > 1 and len(lengths) * width > self.max_batch_tokens:
            mid = len(lengths) // 2
            cut = sum(lengths[:mid])
            return torch.cat(
                (
                    self._encode(tokens[:cut], lengths[:mid], is_embeds=is_embeds),
                    self._encode(tokens[cut:], lengths[mid:], is_embeds=is_embeds),
                )
            )
        if min(lengths) == width:
            padded = tokens.reshape(len(lengths), width, *tokens.shape[1:])
            mask = torch.ones(
                (len(lengths), width), dtype=torch.uint8, device=tokens.device
            )
        else:
            padded = torch.nn.utils.rnn.pad_sequence(
                tokens.split(lengths), batch_first=True, padding_value=0
            )
            mask = (
                torch.arange(width, device=tokens.device)[None, :]
                < async_tensor_h2d(lengths, tokens.device, torch.long)[:, None]
            ).byte()
        inputs = {"inputs_embeds" if is_embeds else "input_ids": padded}
        # HF's top-level forward retains every layer for optional z-step refinement.
        # Pooling consumes only the final layer and does not run refinement steps.
        embedded = self.model.embeddings(**inputs, mask=mask)
        hidden = self.model.encoder(
            embedded, mask, output_hidden_states=False, return_dict=False
        )[0]
        if tokens.shape[0] == padded.shape[0] * padded.shape[1]:
            return hidden.flatten(0, 1)
        return torch.cat(
            [row[:n] for row, n in zip(hidden.unbind(), lengths, strict=True)]
        )


@attn_type("encoder_only")
class DebertaV2Model(EmbeddingMixin, DebertaV2Backbone):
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
