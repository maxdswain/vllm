# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLiNER2.5 Decide's classification head over the DeBERTa-v2 backbone."""

from collections.abc import Set
from functools import cached_property

import torch
from torch import Tensor, nn
from transformers import DebertaV2Config

from vllm.config import VllmConfig
from vllm.model_executor.layers.pooler.abstract import Pooler
from vllm.model_executor.models.interfaces_base import VllmModelForPooling, attn_type
from vllm.model_executor.models.transformers.deberta import DebertaV2Backbone
from vllm.model_executor.models.utils import WeightsMapper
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
class Gliner2ForSchemaExtraction(DebertaV2Backbone, VllmModelForPooling):
    """Serve the Decide classifier, not the checkpoint's extraction heads."""

    default_seq_pooling_type = "CLS"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        config = vllm_config.model_config.hf_config
        if config.architecture != "span" or config.counting_layer != "count_lstm":
            raise ValueError("Only the GLiNER2.5 Decide span checkpoint is supported")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.pooler = GLiNER2DecidePooler(self.model.config.hidden_size)

    @cached_property
    def _from_config_kwargs(self) -> dict:
        config = self.config.encoder_config
        if config.get("model_type", "deberta-v2") != "deberta-v2":
            raise ValueError("Only GLiNER2 checkpoints with DeBERTa-v2 are supported")
        if getattr(self.config, "token_pooling", "first") != "first":
            raise ValueError("GLiNER2 requires first-subtoken pooling")
        return {"config": DebertaV2Config(**config), "dtype": self.model_config.dtype}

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
