# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLiNER2.5 Decide's DeBERTa encoder and classification head."""

from collections.abc import Set
from functools import cached_property

import torch
from torch import Tensor, nn
from transformers import DebertaV2Config
from transformers.models.deberta_v2.modeling_deberta_v2 import DebertaV2Model

from vllm.config import VllmConfig
from vllm.model_executor.layers.pooler.abstract import Pooler
from vllm.model_executor.models.interfaces_base import VllmModelForPooling, attn_type
from vllm.model_executor.models.transformers.base import Base
from vllm.model_executor.models.transformers.deberta import FusedDebertaV2Attention
from vllm.model_executor.models.utils import WeightsMapper
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.tasks import PoolingTask
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.pool.metadata import PoolingMetadata


class GLiNER2DecidePooler(Pooler):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 2 * hidden_size),
            nn.ReLU(),
            nn.Linear(2 * hidden_size, 1),
        )

    def get_supported_tasks(self) -> Set[PoolingTask]:
        return {"classify"}

    def forward(
        self, hidden_states: Tensor, pooling_metadata: PoolingMetadata
    ) -> list[Tensor]:
        indices: list[int] = []
        counts: list[int] = []
        offset = 0
        for length, params in zip(
            pooling_metadata.prompt_lens.tolist(),
            pooling_metadata.pooling_params,
            strict=True,
        ):
            # The runner calls the pooler with a synthetic prompt at startup.
            if params.extra_kwargs is None:
                counts.append(0)
            else:
                labels = params.extra_kwargs.get("label_positions")
                if not labels or any(
                    not isinstance(i, int) or not 0 <= i < length for i in labels
                ):
                    raise ValueError("GLiNER2.5 Decide requires valid label_positions")
                indices.extend(offset + i for i in labels)
                counts.append(len(labels))
            offset += length
        if not indices:
            return [hidden_states.new_zeros(1) for _ in counts]
        index = async_tensor_h2d(indices, hidden_states.device, torch.long)
        scores = self.classifier(hidden_states.index_select(0, index)).flatten()
        return [
            part if part.numel() else scores.new_zeros(1)
            for part in scores.split(counts)
        ]


@attn_type("encoder_only")
class Gliner2ForSchemaExtraction(VllmModelForPooling, Base):
    """Serve GLiNER2.5 Decide with the Transformers modeling backend."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        config = vllm_config.model_config.hf_config
        if config.architecture != "span" or config.counting_layer != "count_lstm":
            raise ValueError("Only the GLiNER2.5 Decide span checkpoint is supported")
        if (
            vllm_config.parallel_config.tensor_parallel_size != 1
            or vllm_config.parallel_config.pipeline_parallel_size != 1
        ):
            raise ValueError(
                "GLiNER2.5 Decide requires tensor and pipeline parallel size 1"
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.pooler = GLiNER2DecidePooler(self.model.config.hidden_size)
        self.max_batch_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        if not current_platform.uses_standalone_cpu_model_runner():
            self.get_model_state_cls = self._model_state_cls

    @staticmethod
    def _model_state_cls():
        from vllm.v1.worker.gpu.input_batch import InputBatch
        from vllm.v1.worker.gpu.model_states.default import DefaultModelState
        from vllm.v1.worker.gpu.states import RequestState

        class GLiNER2DecideModelState(DefaultModelState):
            def prepare_inputs(
                self, input_batch: InputBatch, req_states: RequestState
            ) -> dict[str, torch.Tensor | None]:
                lengths = input_batch.num_scheduled_tokens
                return {"sequence_lengths_cpu": torch.from_numpy(lengths)}

        return GLiNER2DecideModelState

    @cached_property
    def _from_config_kwargs(self) -> dict:
        return {
            "config": DebertaV2Config(**self.config.encoder_config),
            "dtype": self.model_config.dtype,
        }

    def _decorate_for_torch_compile(self) -> None:
        # DeBERTa's embedding mask specializes the padded sequence length.
        return

    def _create_model(self) -> DebertaV2Model:
        model = super()._create_model()
        if not isinstance(model, DebertaV2Model):
            raise TypeError("Expected Transformers' DebertaV2Model")
        for layer in model.encoder.layer:
            layer.attention.self = FusedDebertaV2Attention(model.config)
        return model

    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: Tensor | None = None,
        *,
        sequence_lengths_cpu: Tensor | None = None,
        **kwargs,
    ) -> Tensor:
        if input_ids is None or inputs_embeds is not None:
            raise ValueError(
                "GLiNER2.5 Decide requires input_ids without inputs_embeds"
            )
        if sequence_lengths_cpu is not None:
            lengths = sequence_lengths_cpu.tolist()
        elif positions.is_cpu:
            # The standalone CPU runner supplies unpadded tokens and does not
            # support model-specific states. A final zero is a real singleton.
            starts = (positions.flatten() == 0).nonzero().flatten()
            lengths = starts.diff(
                append=starts.new_tensor([input_ids.numel()])
            ).tolist()
        else:
            raise ValueError("GLiNER2.5 Decide requires scheduled sequence lengths")
        total = sum(lengths)
        tokens = input_ids.flatten()[:total]
        packed = self._encode(tokens, lengths)
        padding = input_ids.numel() - total
        return nn.functional.pad(packed, (0, 0, 0, padding)) if padding else packed

    def _encode(self, tokens: Tensor, lengths: list[int]) -> Tensor:
        width = max(lengths)
        # A single long prompt must not inflate a padded batch past the token budget.
        if len(lengths) > 1 and len(lengths) * width > self.max_batch_tokens:
            mid = len(lengths) // 2
            cut = sum(lengths[:mid])
            return torch.cat(
                (
                    self._encode(tokens[:cut], lengths[:mid]),
                    self._encode(tokens[cut:], lengths[mid:]),
                )
            )
        if min(lengths) == width:
            ids = tokens.view(len(lengths), width)
            mask = torch.ones_like(ids, dtype=torch.uint8)
        else:
            # Negative IDs distinguish padding from a real token with pad_token_id.
            ids = nn.utils.rnn.pad_sequence(
                tokens.split(lengths), batch_first=True, padding_value=-1
            )
            # HF's optional convolution subtracts the mask from 1.
            mask = (ids >= 0).byte()
            ids = ids.clamp_min_(0)
        hidden = self.model(input_ids=ids, attention_mask=mask, return_dict=False)[0]
        if tokens.numel() == ids.numel():
            return hidden.flatten(0, 1)
        return torch.cat(
            [row[:n] for row, n in zip(hidden.unbind(), lengths, strict=True)]
        )

    def _create_hf_to_vllm_mapper(self) -> None:
        self.hf_to_vllm_mapper = WeightsMapper(
            orig_to_new_prefix={
                "encoder.": "model.",
                "classifier.": "pooler.classifier.",
                "count_embed.": None,
                "count_pred.": None,
                "span_rep.": None,
            }
        )
        self._maybe_apply_model_mapping()
