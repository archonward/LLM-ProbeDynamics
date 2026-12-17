import json
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from probe_dynamics.activations import (
    extract_final_token,
    extract_published_representations,
    hidden_state_indices,
    save_activations,
)
from probe_dynamics.modeling import LoadedModel


@pytest.fixture
def tiny_model():
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    return LoadedModel(
        LlamaForCausalLM(config), Mock(), torch.device("cpu"), "tiny", "revision"
    )


@pytest.mark.parametrize("indices", [[], [0], [-1], [3], [1, 1], [True], [1.0]])
def test_rejects_invalid_block_depths(indices):
    with pytest.raises(ValueError):
        hidden_state_indices(indices, 2)


def test_native_embedding_block_index_and_final_normalisation(tiny_model):
    decoder = tiny_model.model.model
    captured = {}

    def hook(key):
        def record(_module, _inputs, output):
            captured[key] = output.detach()

        return record

    layers = [decoder.embed_tokens, *decoder.layers, decoder.norm]
    handles = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
    try:
        result = extract_final_token(tiny_model, [2, 4, 6])
    finally:
        for handle in handles:
            handle.remove()
    assert result.hidden_state_count == 3
    assert result.hidden_state_indices == (1, 2)
    assert result.values.shape == (2, 16)
    assert result.values.device.type == "cpu"
    assert result.values.grad_fn is None and not result.values.requires_grad
    assert not tiny_model.model.training
    assert result.model_revision == "revision"
    torch.testing.assert_close(result.values[0], captured[1][0, -1])
    torch.testing.assert_close(result.values[1], captured[3][0, -1])
    assert not torch.equal(result.values[1], captured[2][0, -1])
    with torch.inference_mode():
        native = decoder(
            input_ids=torch.tensor([[2, 4, 6]]),
            output_hidden_states=True,
            use_cache=False,
        )
    torch.testing.assert_close(native.hidden_states[0], captured[0])


def test_last_valid_position_and_right_padding(tiny_model):
    baseline = extract_final_token(tiny_model, [2, 4], [2])
    padded = extract_final_token(
        tiny_model, [2, 4, 0, 0], [2], attention_mask=[1, 1, 0, 0]
    )
    assert padded.token_position == 1
    assert padded.token_ids == (2, 4)
    assert padded.metadata()["token_id"] == 4
    torch.testing.assert_close(padded.values, baseline.values, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("ids", "options"),
    [
        ([], {}),
        ([[1, 2]], {}),
        ([32], {}),
        ([1, 2], {"score_from": 2}),
        ([1, 2], {"score_from": 0}),
        ([1, 0], {"attention_mask": [0, 0]}),
        ([1, 0], {"attention_mask": [0, 1]}),
        ([1, 0], {"attention_mask": [1]}),
    ],
)
def test_rejects_invalid_sequences(tiny_model, ids, options):
    with pytest.raises(ValueError):
        extract_final_token(tiny_model, ids, **options)


def test_prompt_and_predicted_answer_follow_exact_scoring_tokens(
    tiny_model, monkeypatch
):
    tiny_model.tokenizer.apply_chat_template.return_value = "prompt\n"
    tiny_model.tokenizer.encode.side_effect = lambda text, **_: {
        "prompt": [4, 5],
        "prompt\n predicted": [4, 5, 6, 7],
    }[text]
    monkeypatch.setattr(
        "probe_dynamics.activations.score_published_recipe",
        Mock(
            return_value=[
                {"char_normalised_log_likelihood": -9},
                {"char_normalised_log_likelihood": -1},
            ]
        ),
    )
    question, answer, index, _ = extract_published_representations(
        tiny_model, "Question?", ["gold", "predicted"], (2,)
    )
    assert index == 1
    assert question.token_ids == (4, 5) and question.token_position == 1
    assert answer.token_ids == (4, 5, 6, 7) and answer.token_position == 3
    assert answer.score["token_count"] == 2
    assert question.score is None
    assert question.values.shape == answer.values.shape == (1, 16)
    assert all(
        "gold" not in call.args[0]
        for call in tiny_model.tokenizer.encode.call_args_list
    )
    assert tiny_model.tokenizer.apply_chat_template.call_args.args[0] == [
        {"role": "user", "content": "Question: Question?\nAnswer:"}
    ]


def test_npz_round_trip_and_id_alignment(tmp_path):
    metadata = {
        "model": {"hidden_size": 3},
        "block_depths": [1, 5],
        "questions": [{"sample_id": "ARC/first"}, {"sample_id": "PIQA/second"}],
    }
    array = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
    output = tmp_path / "bundle"
    save_activations(output, metadata, array, -array)
    with np.load(output / "representations.npz", allow_pickle=False) as loaded:
        assert loaded["sample_ids"].tolist() == ["ARC/first", "PIQA/second"]
        np.testing.assert_array_equal(loaded["question_only"], array)
        np.testing.assert_array_equal(loaded["selected_answer"], -array)
    assert (
        json.loads((output / "metadata.json").read_text(encoding="utf-8")) == metadata
    )
    with pytest.raises(ValueError, match="finite float32"):
        save_activations(
            tmp_path / "invalid", metadata, array.astype(np.float64), -array
        )
