# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression coverage for the GLiNER2.5 Decide classification path."""

from dataclasses import replace

import pytest
import requests
import torch
from transformers import AutoTokenizer, DebertaV2Config, DebertaV2Model
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from tests.utils import RemoteOpenAIServer
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.models.gliner2 import Gliner2ForSchemaExtraction
from vllm.model_executor.models.transformers import TransformersPaddedEmbeddingModel
from vllm.model_executor.models.transformers.adapters.disentangled_attention import (
    FusedDebertaV2Attention,
    deberta_attention_forward,
)
from vllm.pooling_params import PoolingParams
from vllm.transformers_utils.configs.gliner2 import GLiNER2Config
from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates

pytestmark = pytest.mark.core_model


def _tiny_encoder(hidden_size=16, num_hidden_layers=1, **kwargs):
    return DebertaV2Config(
        vocab_size=32,
        hidden_size=hidden_size,
        num_attention_heads=4,
        num_hidden_layers=num_hidden_layers,
        intermediate_size=2 * hidden_size,
        max_position_embeddings=32,
        position_biased_input=False,
        type_vocab_size=0,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        **kwargs,
    )


@pytest.fixture
def dispatched_positions(monkeypatch):
    positions = []

    def record(module, query, key, value, attention_mask, relative_pos, rel_embeddings):
        positions.append(relative_pos)
        return deberta_attention_forward(
            module, query, key, value, attention_mask, relative_pos, rel_embeddings
        )

    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "vllm_deberta", record)
    return positions


def _save_decide_config(tmp_path, encoder_config: DebertaV2Config) -> None:
    GLiNER2Config(
        encoder_config=encoder_config.to_dict(),
        architectures=["Gliner2ForSchemaExtraction"],
        architecture="span",
        counting_layer="count_lstm",
    ).save_pretrained(tmp_path)


def test_decide_cpu_batch_keeps_bidirectional_sequences_separate(tmp_path, dist_init):
    _save_decide_config(tmp_path, _tiny_encoder(relative_attention=False))
    model_config = ModelConfig(model=str(tmp_path), dtype="float32", runner="pooling")
    vllm_config = VllmConfig(model_config=model_config)
    # Ten scheduled tokens fit, but fully padding [5, 4, 1] would need fifteen.
    vllm_config.scheduler_config.max_num_batched_tokens = 12
    with set_current_vllm_config(vllm_config):
        model = Gliner2ForSchemaExtraction(vllm_config=vllm_config)
    for param in model.parameters():
        torch.nn.init.normal_(param, std=0.02)
    classifier = torch.nn.Sequential(
        torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)
    )
    model.load_weights(
        (f"classifier.{k}", v) for k, v in classifier.state_dict().items()
    )
    process_weights_after_loading(model, model_config, torch.device("cpu"))
    model.eval()
    assert model.pooler.get_supported_tasks() == {"classify"}

    first = torch.tensor([1, 2, 3, 4, 5])
    second = torch.tensor([6, 7, 8, 9])
    # The final request and runner padding both start at position zero.
    singleton = torch.tensor([10])
    ids = torch.cat([first, second, singleton, torch.zeros(1, dtype=torch.long)])
    positions = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 3, 0, 0])
    with torch.no_grad():
        hidden = model(
            input_ids=ids,
            positions=positions,
            sequence_lengths_cpu=torch.tensor([5, 4, 1]),
        )
        expected = torch.cat(
            [
                model.model(input_ids=row[None], return_dict=False)[0][0]
                for row in (first, second, singleton)
            ]
        )
        unpadded = model(input_ids=ids[:-1], positions=positions[:-1])
    torch.testing.assert_close(unpadded, expected)
    torch.testing.assert_close(hidden[:10], expected)
    assert torch.count_nonzero(hidden[10]) == 0

    metadata = PoolingMetadata(
        prompt_lens=torch.tensor([5, 4]),
        prompt_token_ids=None,
        prompt_token_ids_cpu=None,
        pooling_params=[
            PoolingParams(task="classify", extra_kwargs={"label_positions": [3, 1, 4]}),
            PoolingParams(task="classify", extra_kwargs={"label_positions": [0, 2]}),
        ],
        pooling_states=[PoolingStates(), PoolingStates()],
    )
    metadata.build_pooling_cursor(
        metadata.prompt_lens.numpy(), metadata.prompt_lens, device=hidden.device
    )
    outputs = model.pooler(hidden, metadata)
    for output, rows in zip(
        outputs, (expected[[3, 1, 4]], expected[[5, 7]]), strict=True
    ):
        torch.testing.assert_close(output, classifier(rows).flatten())

    # Position 5 exists in the packed tensor, but belongs to the second request.
    invalid = PoolingParams(task="classify", extra_kwargs={"label_positions": [5]})
    with pytest.raises(ValueError, match="label_positions"):
        model.pooler(hidden, replace(metadata, pooling_params=[invalid, invalid]))

    warmup = PoolingParams(task="classify")
    assert all(
        out.tolist() == [0.0]
        for out in model.pooler(
            hidden, replace(metadata, pooling_params=[warmup, warmup])
        )
    )
    mixed = replace(metadata, pooling_params=[warmup, metadata.pooling_params[1]])
    empty, scored = model.pooler(hidden, mixed)
    assert empty.tolist() == [0.0]
    torch.testing.assert_close(scored, classifier(expected[[5, 7]]).flatten())


@pytest.mark.parametrize(
    "device,dtype,conv_kernel_size",
    [
        ("cpu", torch.float32, 0),
        ("cpu", torch.float32, 3),
        ("cuda", torch.float32, 0),
        ("cuda", torch.bfloat16, 0),
    ],
)
def test_backend_deberta_relative_attention_matches_transformers(
    tmp_path, dist_init, dispatched_positions, device, dtype, conv_kernel_size
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("bfloat16 requires Ampere or newer")
    torch.manual_seed(42)
    config = _tiny_encoder(
        hidden_size=32,
        num_hidden_layers=2,
        relative_attention=True,
        pos_att_type=["p2c", "c2p"],
        position_buckets=8,
        norm_rel_ebd="layer_norm",
        share_att_key=True,
        conv_kernel_size=conv_kernel_size,
    )
    _save_decide_config(tmp_path, config)
    model_config = ModelConfig(model=str(tmp_path), dtype=dtype, runner="pooling")
    vllm_config = VllmConfig(model_config=model_config)
    with set_current_vllm_config(vllm_config):
        model = (
            Gliner2ForSchemaExtraction(vllm_config=vllm_config)
            .to(device=device, dtype=dtype)
            .eval()
        )
    reference = DebertaV2Model(config).to(device=device, dtype=dtype).eval()
    assert isinstance(
        model.model.encoder.layer[0].attention.self, FusedDebertaV2Attention
    )
    model.load_weights((f"encoder.{k}", v) for k, v in reference.state_dict().items())
    process_weights_after_loading(model, model_config, torch.device(device))

    # Cover both signs of every bucket transition up to the maximum prompt length.
    width = config.max_position_embeddings
    ids = torch.randint(config.vocab_size, (2, width), device=device)
    lengths = torch.tensor([width, 3])
    valid = torch.arange(width, device=device) < lengths.to(device)[:, None]
    with torch.inference_mode():
        actual = model(
            input_ids=ids[valid],
            positions=valid.cumsum(1)[valid] - 1,
            sequence_lengths_cpu=lengths,
        )
        expected = reference(
            input_ids=ids, attention_mask=valid.long()
        ).last_hidden_state
    atol = (
        1e-5 if device == "cpu" else {torch.float32: 3e-3, torch.bfloat16: 3e-2}[dtype]
    )
    torch.testing.assert_close(actual, expected[valid], atol=atol, rtol=atol)
    expected_positions = reference.encoder.get_rel_pos(ids.unsqueeze(-1))
    assert len(dispatched_positions) == config.num_hidden_layers
    for positions in dispatched_positions:
        torch.testing.assert_close(positions, expected_positions, atol=0, rtol=0)


@pytest.mark.parametrize(
    "modes,share_att_key,relative_attention",
    [
        (["c2p", "p2c"], False, True),
        (["c2p"], False, True),
        (["p2c"], True, True),
        ([], False, True),
        ([], False, False),
    ],
)
def test_standalone_deberta_dispatches_and_matches_transformers(
    tmp_path, dist_init, dispatched_positions, modes, share_att_key, relative_attention
):
    config = _tiny_encoder(
        relative_attention=relative_attention,
        pos_att_type=modes,
        share_att_key=share_att_key,
    )
    config.save_pretrained(tmp_path)
    model_config = ModelConfig(model=str(tmp_path), dtype="float32", runner="pooling")
    vllm_config = VllmConfig(model_config=model_config)
    with set_current_vllm_config(vllm_config):
        model = TransformersPaddedEmbeddingModel(vllm_config=vllm_config).eval()
    reference = DebertaV2Model(config).eval()
    model.load_weights(reference.state_dict().items())
    process_weights_after_loading(model, model_config, torch.device("cpu"))
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 0, 0]])
    valid = ids.ne(0)
    with torch.inference_mode():
        actual = model(
            input_ids=ids[valid],
            positions=valid.cumsum(1)[valid] - 1,
            sequence_lengths_cpu=torch.tensor([4, 2]),
        )
        expected = reference(input_ids=ids, attention_mask=valid.long())
    torch.testing.assert_close(
        actual, expected.last_hidden_state[valid], atol=1e-5, rtol=1e-5
    )
    assert len(dispatched_positions) == config.num_hidden_layers

    with torch.inference_mode():
        embeds = reference.get_input_embeddings()(ids)
        embeds[0, 0, 0] = -1
        embedded = model(
            input_ids=None,
            inputs_embeds=embeds[valid],
            positions=valid.cumsum(1)[valid] - 1,
            sequence_lengths_cpu=torch.tensor([4, 2]),
        )
        expected_embedded = reference(
            inputs_embeds=embeds, attention_mask=valid.long()
        ).last_hidden_state
    torch.testing.assert_close(embedded, expected_embedded[valid], atol=1e-5, rtol=1e-5)


def test_standalone_deberta_public_embed_keeps_prompts_independent(vllm_runner):
    model = "microsoft/deberta-v3-xsmall"
    reference = DebertaV2Model.from_pretrained(model, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(model)
    prompts = ["Barack Obama was born in Hawaii.", "Hello!"]
    with torch.inference_mode():
        expected = [
            reference(**tokenizer(text, return_tensors="pt")).last_hidden_state[0, 0]
            for text in prompts
        ]
    del reference
    with vllm_runner(
        model,
        dtype="float32",
        max_model_len=32,
    ) as runner:
        assert (
            runner.llm.llm_engine.model_config.architecture
            == "TransformersPaddedEmbeddingModel"
        )
        outputs = runner.llm.embed(prompts, use_tqdm=False)
    for output, embedding in zip(outputs, expected, strict=True):
        # The default embedding pooler L2-normalizes the first token.
        torch.testing.assert_close(
            torch.tensor(output.outputs.embedding),
            torch.nn.functional.normalize(embedding, dim=0),
            atol=1e-4,
            rtol=1e-4,
        )


def test_decide_scores_a_real_checkpoint(vllm_runner):
    model = "fastino/GLiNER2.5-Decide"
    with vllm_runner(model, max_model_len=128, dtype="float32") as vllm_model:
        tokenizer = vllm_model.llm.get_tokenizer()
        pieces = ["(", "[P]", "route: Which action?", "("]
        pieces += ["[L]", "cancel", "[L]", "refund", ")", ")", "[SEP_TEXT]"]
        pieces += ["please", "cancel", "the", "order", "."]
        encoded = tokenizer(pieces, add_special_tokens=False)["input_ids"]
        positions = [sum(map(len, encoded[:index])) for index in (4, 6)]
        ids = [token_id for chunk in encoded for token_id in chunk]
        output = vllm_model.llm.classify(
            [{"prompt_token_ids": ids}],
            pooling_params=PoolingParams(
                task="classify",
                use_activation=False,
                extra_kwargs={"label_positions": positions},
            ),
            use_tqdm=False,
        )[0]
    logits = torch.tensor(output.outputs.probs)
    assert logits.shape == (2,)
    assert logits[0] > logits[1]


def test_decide_serves_both_endpoints_with_default_flags():
    """Default serving must load the checkpoint and score request-specific labels."""
    model = "fastino/GLiNER2.5-Decide"
    state = "Please cancel my subscription."
    question = {"type": "choice", "instructions": "What does the customer want?"}
    with RemoteOpenAIServer(
        model, [], env_dict={"VLLM_GPU_SYNC_CHECK": "error"}
    ) as server:
        for endpoint, payload in (
            (
                "decisions",
                {
                    "input": state,
                    "questions": [
                        {
                            **question,
                            "name": "intent",
                            "choices": [{"value": "cancel"}, {"value": "refund"}],
                        }
                    ],
                },
            ),
            (
                "systemone",
                {
                    "state": state,
                    "questions": {
                        "intent": {
                            **question,
                            "criteria": {"cancel": None, "refund": None},
                        }
                    },
                },
            ),
        ):
            response = requests.post(
                server.url_for(f"v1/{endpoint}"),
                json={"model": model, **payload},
                timeout=120,
            )
            assert response.status_code == 200, response.text
            body = response.json()
            answer = body["answers"][0 if endpoint == "decisions" else "intent"]
            assert answer["choice"] == "cancel"
            assert 0 <= answer["confidence"] <= 1
            assert body["usage"]["input_tokens"] > 0
            assert body["usage"]["output_tokens"] == 0
