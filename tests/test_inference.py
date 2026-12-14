from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import BatchEncoding

from probe_dynamics.inference import forward_logits, generate
from probe_dynamics.modeling import LoadedModel


def test_chat_and_greedy_generation_decode_only_completion():
    tokenizer = Mock(return_value=BatchEncoding({"input_ids": torch.tensor([[1, 2]])}))
    tokenizer.apply_chat_template.return_value = "rendered chat"
    tokenizer.decode.return_value = "Hello"
    model = Mock()

    def generate_ids(input_ids, **kwargs):
        assert not torch.is_grad_enabled()
        assert input_ids.tolist() == [[1, 2]]
        assert kwargs == {
            "max_new_tokens": 4,
            "do_sample": False,
            "num_beams": 1,
            "return_dict_in_generate": False,
        }
        return torch.tensor([[1, 2, 3, 4]])

    model.generate.side_effect = generate_ids
    loaded = LoadedModel(model, tokenizer, torch.device("cpu"), "model", "revision")
    result = generate(loaded, "Say hello.", max_new_tokens=4)

    tokenizer.apply_chat_template.assert_called_once_with(
        [{"role": "user", "content": "Say hello."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    tokenizer.assert_called_once_with(
        "rendered chat", add_special_tokens=False, return_tensors="pt"
    )
    tokenizer.decode.assert_called_once_with([3, 4], skip_special_tokens=True)
    assert result.text == "Hello"
    assert result.input_token_count == result.output_token_count == 2
    assert result.output_token_ids == [3, 4]
    assert result.inference_seconds >= 0


@pytest.mark.parametrize("last_only", [False, True])
def test_forward_validates_dimensions_and_disables_gradient_tracking(last_only):
    def forward(**kwargs):
        assert not torch.is_grad_enabled()
        assert kwargs["logits_to_keep"] == int(last_only)
        assert kwargs["use_cache"] is False
        return SimpleNamespace(logits=torch.zeros(1, 1 if last_only else 2, 5))

    model = Mock(side_effect=forward, config=SimpleNamespace(vocab_size=5))
    loaded = LoadedModel(model, None, torch.device("cpu"), "model", "revision")
    assert forward_logits(
        loaded, {"input_ids": torch.ones(1, 2)}, last_only=last_only
    ).shape == (1, 1 if last_only else 2, 5)


@pytest.mark.parametrize(
    ("logits", "error"),
    [
        (torch.zeros(1, 2, 4), "shape"),
        (torch.full((1, 2, 5), float("nan")), "non-finite"),
    ],
)
def test_rejects_invalid_logits(logits, error):
    model = Mock(
        return_value=SimpleNamespace(logits=logits),
        config=SimpleNamespace(vocab_size=5),
    )
    loaded = LoadedModel(model, None, torch.device("cpu"), "model", "revision")
    with pytest.raises(ValueError, match=error):
        forward_logits(loaded, {"input_ids": torch.ones(1, 2)})


def test_invalid_requests_stop_before_inference():
    loaded = LoadedModel(Mock(), Mock(), torch.device("cpu"), "model", "revision")
    with pytest.raises(ValueError, match="non-empty"):
        generate(loaded, " ")
    with pytest.raises(ValueError, match="positive integer"):
        generate(loaded, "prompt", max_new_tokens=0)
    with pytest.raises(ValueError, match="input_ids"):
        forward_logits(loaded, {"input_ids": torch.empty(1, 0)})
    loaded.model.assert_not_called()
