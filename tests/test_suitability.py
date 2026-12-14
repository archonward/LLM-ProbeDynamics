from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import BatchEncoding

from probe_dynamics.modeling import LoadedModel
from probe_dynamics.suitability import (
    answer_token_ids,
    assess_suitability,
    score_question,
    select_indices,
    summarise,
    wilson_interval,
)


def test_scores_only_candidate_logits_and_normalises_probabilities():
    tokenizer = Mock(return_value=BatchEncoding({"input_ids": torch.tensor([[1, 2]])}))
    tokenizer.apply_chat_template.return_value = "prefix:"
    tokenizer.encode.side_effect = [[1, 2, 3], [1, 2, 1]]
    model = Mock(
        return_value=SimpleNamespace(logits=torch.tensor([[[100.0, 2.0, 12.0, 0.0]]])),
        config=SimpleNamespace(vocab_size=4),
    )
    loaded = LoadedModel(model, tokenizer, torch.device("cpu"), "model", "revision")
    result = score_question(loaded, "Which is larger?", ["Five", "Six"], 1)

    assert result["candidate_scores"] == {"A": 0, "B": 2}
    assert result["candidate_token_ids"] == {"A": 3, "B": 1}
    assert result["reference_answer"] == result["predicted_answer"] == "B"
    assert result["correct"] is True
    assert result["confidence"] == pytest.approx(0.880797)
    assert sum(result["candidate_probabilities"].values()) == pytest.approx(1)
    assert [call.args[0] for call in tokenizer.encode.call_args_list] == [
        "prefix:A",
        "prefix:B",
    ]


@pytest.mark.parametrize(
    ("tokens", "error"),
    [
        ([[1, 2, 3, 4]], "one token"),
        ([[1, 4, 3]], "one token"),
        ([[1, 2, 3], [1, 2, 3]], "duplicate"),
    ],
)
def test_rejects_multitoken_retokenised_and_duplicate_labels(tokens, error):
    tokenizer = Mock()
    tokenizer.encode.side_effect = tokens
    with pytest.raises(ValueError, match=error):
        answer_token_ids(tokenizer, "prefix", [1, 2], "AB")


@pytest.mark.parametrize(
    ("question", "options", "index"),
    [("", ["A", "B"], 0), ("Question", [""], 0), ("Question", ["A", "B"], 2)],
)
def test_invalid_questions_are_rejected_before_inference(question, options, index):
    loaded = LoadedModel(Mock(), Mock(), torch.device("cpu"), "model", "revision")
    with pytest.raises(ValueError):
        score_question(loaded, question, options, index)
    loaded.model.assert_not_called()


def test_sampling_is_reproducible_and_without_replacement():
    indices = select_indices(570, 200, 42)
    assert indices == select_indices(570, 200, 42)
    assert indices != select_indices(570, 200, 43)
    assert len(set(indices)) == 200
    assert 0 <= min(indices) < max(indices) < 570
    with pytest.raises(ValueError, match="sample size"):
        select_indices(3, 4, 42)


def test_summary_and_wilson_interval():
    rows = [
        {
            "correct": True,
            "confidence": 0.8,
            "candidate_scores": "ABCD",
            "inference_seconds": 0.1,
        },
        {
            "correct": False,
            "confidence": 0.6,
            "candidate_scores": "AB",
            "inference_seconds": 0.3,
        },
    ]
    summary = summarise(rows, [{"error": "invalid row"}])
    assert summary["evaluated"] == 2
    assert summary["correct"] == summary["incorrect"] == 1
    assert summary["accuracy"] == 0.5
    assert summary["nominal_chance"] == 0.375
    assert summary["mean_confidence"] == pytest.approx(0.7)
    assert summary["confidence_std"] == pytest.approx(0.1)
    assert summary["mean_inference_seconds"] == pytest.approx(0.2)
    assert summary["failure_count"] == 1
    assert assess_suitability([summary])["classification"] == "Inconclusive"
    assert wilson_interval(1, 2) == pytest.approx((0.09453, 0.90547), abs=1e-5)
    assert wilson_interval(0, 10) == pytest.approx((0, 0.27753), abs=1e-5)
    with pytest.raises(ValueError, match="positive count"):
        wilson_interval(0, 0)
