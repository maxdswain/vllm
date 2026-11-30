# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2024 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Transformers modeling backend mixins for pooling models."""

from copy import deepcopy
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    PreTrainedModel,
)
from transformers.modeling_outputs import BaseModelOutput

import vllm.envs as envs
from vllm.config.utils import getattr_iter
from vllm.model_executor.layers.pooler import ClassifierFn, DispatchPooler
from vllm.model_executor.layers.pooler.seqwise import SequencePoolerHead
from vllm.model_executor.layers.pooler.tokwise import (
    AllPool,
    StepPool,
    TokenClassifierPoolerHead,
    TokenPoolingMethod,
    pooler_for_token_classify,
)
from vllm.model_executor.models.interfaces import SupportsCrossEncoding
from vllm.model_executor.models.interfaces_base import VllmModelForPooling
from vllm.model_executor.models.utils import WeightsMapper
from vllm.tasks import PoolingTask
from vllm.transformers_utils.dynamic_module import get_transformers_model_class
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.pool.metadata import PoolingMetadata

from .base import Base

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class ClassifierWithReshape(nn.Module):
    """Token extraction has already been applied in `pooler.pooling`.

    Add dim to match expected input shape of `classifier.forward`, and remove it
    again if the classifier is applied at every position (e.g. LayoutLMv3's).
    """

    def forward(self, *args, **kwargs):
        if len(args) > 0:
            args = (args[0].unsqueeze(1), *args[1:])
        output = super().forward(*args, **kwargs)
        return output.squeeze(1) if output.dim() == 3 else output


class EmbeddingMixin(VllmModelForPooling, Base):
    default_seq_pooling_type = "CLS"

    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = ""):
        # Skip VllmModelForPooling.__init__ and call the next class in MRO
        super(VllmModelForPooling, self).__init__(
            vllm_config=vllm_config, prefix=prefix
        )

        pooler_config = vllm_config.model_config.pooler_config
        assert pooler_config is not None

        self.pooler = DispatchPooler.for_embedding(pooler_config)


class SequenceClassificationMixin(SupportsCrossEncoding, VllmModelForPooling, Base):
    default_seq_pooling_type = "CLS"

    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = ""):
        # Skip VllmModelForPooling.__init__ and call the next class in MRO
        super(VllmModelForPooling, self).__init__(
            vllm_config=vllm_config, prefix=prefix
        )

        pooler_config = vllm_config.model_config.pooler_config
        assert pooler_config is not None

        # Certain information about the model and classifier can only be
        # inferred from the `ForSequenceClassification` class. Therefore, we
        # instantiate it on the "meta" device to avoid allocating GPU memory.
        with torch.device("meta"):
            seq_cls_model = AutoModelForSequenceClassification.from_config(
                self.config,
                dtype=self.model_config.dtype,
                trust_remote_code=self.model_config.trust_remote_code,
            )

        # When used for sequence classification, some models have their
        # pooling layers removed. Make sure this is reflected in vLLM.
        for module in seq_cls_model.modules():
            if hasattr(module, "pooler") and module.pooler is None:
                self.model.pooler = None
                break

        # Unlike `lm_head`, `classifier` is not always `nn.Linear`.
        self.classifier = getattr_iter(seq_cls_model, ["classifier", "score"], None)
        if self.classifier is None:
            raise ValueError(
                "Could not find `classifier` or `score` layer in the "
                "`AutoModelForSequenceClassification` instance."
            )
        self.init_parameters(self.classifier, dtype=self.model_config.head_dtype)

        # `nn.Linear` heads need no reshape. For other heads, order
        # `ClassifierWithReshape` ahead of the classifier's own class so that
        # its `super().forward(...)` reaches the original implementation.
        if not isinstance(self.classifier, nn.Linear):
            self.classifier.__class__ = type(
                "ClassifierWithReshape",
                (ClassifierWithReshape, type(self.classifier)),
                {},
            )

        self.pooler = DispatchPooler.for_seq_cls(
            pooler_config,
            classifier=self.classifier,
        )


class SelectedTokenScores(SequencePoolerHead):
    """One scalar logit per requested token position, grouped by request."""

    def __init__(self, classifier: nn.Module, positions_key: str):
        super().__init__()
        self.classifier = classifier
        self.positions_key = positions_key

    def get_supported_tasks(self) -> set[PoolingTask]:
        return {"classify"}

    def select(
        self, hidden_states: torch.Tensor, metadata: PoolingMetadata
    ) -> torch.Tensor:
        cursor = metadata.get_pooling_cursor()
        if cursor.is_partial_prefill():
            raise ValueError("Selected-token scoring requires complete prompts")
        indices: list[int] = []
        offset = 0
        for length, params in zip(
            cursor.num_scheduled_tokens_cpu.tolist(),
            metadata.pooling_params,
            strict=True,
        ):
            if params.extra_kwargs is not None:
                positions = params.extra_kwargs.get(self.positions_key)
                if (
                    not isinstance(positions, list)
                    or not positions
                    or any(type(i) is not int or not 0 <= i < length for i in positions)
                ):
                    raise ValueError(
                        f"Expected valid {self.positions_key} within the prompt"
                    )
                indices.extend(offset + i for i in positions)
            offset += length
        return hidden_states.index_select(
            0, async_tensor_h2d(indices, hidden_states.device, torch.long)
        )

    def forward(
        self,
        pooled_data: torch.Tensor | list[torch.Tensor],
        pooling_metadata: PoolingMetadata,
    ) -> list[torch.Tensor]:
        assert isinstance(pooled_data, torch.Tensor)
        scores = self.classifier(pooled_data).squeeze(-1)
        counts = [
            0 if p.extra_kwargs is None else len(p.extra_kwargs[self.positions_key])
            for p in pooling_metadata.pooling_params
        ]
        # Runner warmup requests have no positions but still need one output score.
        return [s if s.numel() else scores.new_zeros(1) for s in scores.split(counts)]


class _EncodedTokens(nn.Module):
    """The token head consumes vLLM's encoder output instead of running HF twice."""

    def forward(self, *args, inputs_embeds: torch.Tensor, **kwargs):
        return BaseModelOutput(last_hidden_state=inputs_embeds)


def _token_logits(head: PreTrainedModel, rows: torch.Tensor) -> torch.Tensor:
    return head(inputs_embeds=rows.unsqueeze(0), return_dict=True).logits[0]


def _tokens_are_independent(head: PreTrainedModel) -> bool:
    from transformers import (
        DistilBertForTokenClassification,
        ModernBertForTokenClassification,
    )

    # A numerical probe is not proof for arbitrary model code. Only pack known
    # row-wise HF heads, and check the installed implementation on split inputs.
    if type(head) not in (
        DistilBertForTokenClassification,
        ModernBertForTokenClassification,
    ):
        return False
    with torch.device("cpu"), torch.no_grad():
        generator = torch.Generator().manual_seed(0)
        probe = deepcopy(head).to_empty(device="cpu").float().eval()
        for p in probe.parameters():
            p.normal_(generator=generator)
        rows = torch.randn(
            5, head.config.hidden_size, generator=generator, dtype=torch.float32
        )
        logits = _token_logits(probe, rows)
        separate = torch.cat(
            [_token_logits(probe, part) for part in rows.split([2, 3])]
        )
        return logits.shape == (5, head.config.num_labels) and torch.allclose(
            logits, separate, rtol=1e-4, atol=1e-5
        )


class _ClassifyBeforePooling(TokenPoolingMethod):
    """Classify before ALL/STEP; STEP selects columns from label logits."""

    def __init__(self, pooling: AllPool, classify: ClassifierFn):
        super().__init__()
        self.pooling = pooling
        self.classify = classify

    def get_pooling_updates(self, task: PoolingTask):
        return self.pooling.get_pooling_updates(task)

    def forward(self, hidden_states: torch.Tensor, pooling_metadata: PoolingMetadata):
        if isinstance(self.pooling, StepPool):
            cursor = pooling_metadata.get_pooling_cursor()
            rows = hidden_states.split(cursor.num_scheduled_tokens_cpu.tolist())
            logits = torch.cat([self.classify(part) for part in rows])
        else:
            logits = self.classify(hidden_states)
        return self.pooling(logits, pooling_metadata)


class TokenClassificationMixin(VllmModelForPooling, Base):
    """Run the HF token head, including any transforms before its classifier."""

    def _create_model(self) -> PreTrainedModel:
        architecture = self.model_config.architectures[0]
        head_cls = get_transformers_model_class(architecture, self.model_config)
        head = (
            head_cls._from_config(self.config, dtype=self.model_config.dtype)
            if head_cls is not None
            else AutoModelForTokenClassification.from_config(**self._from_config_kwargs)
        )
        encoder = head.base_model
        if encoder is head or not isinstance(
            getattr(head, "classifier", None), nn.Module
        ):
            raise ValueError(
                f"Cannot separate the token classifier from {type(head).__name__}."
            )
        setattr(head, head.base_model_prefix, _EncodedTokens())
        self.token_head = head.eval()
        return encoder

    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = ""):
        super(VllmModelForPooling, self).__init__(
            vllm_config=vllm_config, prefix=prefix
        )
        pooler_config = self.model_config.pooler_config
        assert pooler_config is not None
        chunked = vllm_config.scheduler_config.enable_chunked_prefill
        pooling = None
        if pooler_config.get_tok_pooling_type() == "STEP":
            if chunked and not _tokens_are_independent(self.token_head):
                raise ValueError("Chunked STEP pooling requires a row-wise token head.")
            pooling = _ClassifyBeforePooling(StepPool(), self._classify_tokens)
        elif (
            not chunked
            and not envs.VLLM_BATCH_INVARIANT
            and not vllm_config.lora_config
            and not self.model_config.trust_remote_code
            and _tokens_are_independent(self.token_head)
        ):
            pooling = _ClassifyBeforePooling(AllPool(), self._classify_tokens)
        self.hf_to_vllm_mapper |= WeightsMapper(
            orig_to_new_prefix={
                f"{name}.": f"token_head.{name}."
                for name, child in self.token_head.named_children()
                if not isinstance(child, _EncodedTokens)
            }
        )
        head_dtype = self.model_config.head_dtype
        self.init_parameters(self.token_head.classifier, dtype=head_dtype)
        self.init_parameters(self.token_head)
        if head_dtype != self.model_config.dtype:
            self.token_head.classifier.register_forward_pre_hook(
                lambda module, args: (args[0].to(head_dtype), *args[1:])
            )
        self.pooler = pooler_for_token_classify(
            pooler_config,
            pooling=pooling,
            classifier=self._classify_tokens if pooling is None else None,
        )
        # The HF head handles the dtype of the final projection in both paths.
        assert isinstance(self.pooler.head, TokenClassifierPoolerHead)
        self.pooler.head.head_dtype = None

    def _classify_tokens(self, rows: torch.Tensor) -> torch.Tensor:
        return _token_logits(self.token_head, rows.to(self.model_config.dtype))
