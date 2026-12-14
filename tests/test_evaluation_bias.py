import math
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from probe_dynamics.evaluation_bias import (
    candidate_log_likelihood,
    continuation_ids,
    paired_summary,
    permute_options,
    prediction_summary,
    score_continuation,
    score_published_recipe,
    semantic_index,
)


def test_reversal_remaps_reference_and_tracks_answer_identity():
    choices, reference, order = permute_options(
        ["First", "Second"], 0, "piqa-1", reverse=True
    )
    assert choices == ["Second", "First"]
    assert reference == 1
    assert semantic_index("B", order) == 0
    assert semantic_index("A", order) == 1
    with pytest.raises(ValueError, match="invalid answer label"):
        semantic_index("C", order)


def test_arc_permutation_is_reproducible_nonidentity_and_preserves_options():
    options = ["One", "Two", "Three", "Four", "Five"]
    first = permute_options(options, 2, "arc-1", reverse=False)
    assert first == permute_options(options, 2, "arc-1", reverse=False)
    choices, reference, order = first
    assert order != list(range(len(options)))
    assert sorted(order) == list(range(len(options)))
    assert choices[reference] == "Three"
    assert choices == [options[index] for index in order]
    with pytest.raises(ValueError, match="valid reference"):
        permute_options(options, 5, "arc-1", reverse=False)


def test_continuation_uses_joint_tokenization():
    tokenizer = Mock()
    tokenizer.encode.side_effect = [[5, 6], [5, 6, 7, 8]]
    assert continuation_ids(tokenizer, "prefix\n", "answer") == ([5, 6, 7, 8], 2)
    assert tokenizer.encode.call_args_list == [
        call("prefix\n", add_special_tokens=False),
        call("prefix\nanswer", add_special_tokens=False),
    ]


@pytest.mark.parametrize("joint", [[1, 3, 4], [1, 2]])
def test_invalid_boundary_fails(joint):
    tokenizer = Mock()
    tokenizer.encode.side_effect = [[1, 2], joint]
    with pytest.raises(ValueError, match="boundary"):
        continuation_ids(tokenizer, "prefix", "candidate")


def test_teacher_forced_scorer_uses_previous_logits_and_masks_prompt(monkeypatch):
    tokenizer = Mock()
    tokenizer.encode.side_effect = [[0, 1, 1], [0, 1, 1, 0, 1]]
    loaded = SimpleNamespace(tokenizer=tokenizer, device=torch.device("cpu"))
    probabilities = [[0.99, 0.01], [0.99, 0.01], [0.8, 0.2], [0.25, 0.75], [0.99, 0.01]]
    logits = torch.tensor([probabilities]).log()
    forward = Mock(return_value=logits)
    monkeypatch.setattr("probe_dynamics.evaluation_bias.forward_logits", forward)

    scores = score_continuation(loaded, "prompt\n", "option")

    assert forward.call_args.args[0] is loaded
    assert forward.call_args.args[1]["input_ids"].tolist() == [[0, 1, 1, 0, 1]]
    assert scores["token_count"] == 2
    assert scores["sum_log_likelihood"] == pytest.approx(math.log(0.8) + math.log(0.75))
    assert scores["mean_log_likelihood"] == pytest.approx(
        (math.log(0.8) + math.log(0.75)) / 2
    )


def test_length_normalisation_can_reverse_ranking():
    logits = torch.tensor([[0.6, 0.4], [0.6, 0.4], [0.6, 0.4], [0.6, 0.4]]).log()
    long = candidate_log_likelihood(logits, torch.tensor([0, 0, 0, 0]), 1)
    short = candidate_log_likelihood(logits[:2], torch.tensor([0, 1]), 1)
    assert short["sum_log_likelihood"] > long["sum_log_likelihood"]
    assert long["mean_log_likelihood"] > short["mean_log_likelihood"]
    with pytest.raises(ValueError, match="candidate token"):
        candidate_log_likelihood(logits, torch.tensor([0, 0, 0, 0]), 4)


def test_published_recipe_uses_hidden_options_and_character_length(monkeypatch):
    loaded = SimpleNamespace(tokenizer=Mock())
    render = Mock(return_value="assistant\n")
    monkeypatch.setattr("probe_dynamics.evaluation_bias.render_chat", render)
    score = Mock(return_value={"sum_log_likelihood": -12.0, "token_count": 2})
    monkeypatch.setattr("probe_dynamics.evaluation_bias.score_continuation", score)

    results = score_published_recipe(loaded, "A question?", ["longer", "cat"])

    render.assert_called_once_with(loaded.tokenizer, "Question: A question?\nAnswer:")
    assert score.call_args_list == [
        call(loaded, "assistant", "\n longer", published=True),
        call(loaded, "assistant", "\n cat", published=True),
    ]
    assert [result["char_normalised_log_likelihood"] for result in results] == [-2, -4]


def test_paired_statistics_use_semantic_identity_and_correctness():
    correct_a = {"predicted_label": "A", "semantic_index": 0, "correct": True}
    wrong_b = {"predicted_label": "B", "semantic_index": 1, "correct": False}
    correct_b = {"predicted_label": "B", "semantic_index": 0, "correct": True}
    wrong_a = {"predicted_label": "A", "semantic_index": 1, "correct": False}
    pairs = [
        (correct_a, correct_b),
        (correct_a, wrong_a),
        (wrong_b, correct_b),
        (wrong_b, wrong_a),
    ]

    result = paired_summary(pairs)
    assert result["paired_questions"] == 4
    assert result["correctness_transitions"] == {
        "correct_to_correct": 1,
        "correct_to_incorrect": 1,
        "incorrect_to_correct": 1,
        "incorrect_to_incorrect": 1,
    }
    assert (
        result["same_semantic_answer_rate"]
        == result["changed_semantic_answer_rate"]
        == 0.5
    )
    assert result["same_label"] == 2
    summary = prediction_summary([right for _, right in pairs])
    assert summary["label_counts"] == {"A": 2, "B": 2}
    assert summary["original_position_counts"] == {1: 2, 2: 2}
    assert summary["accuracy"] == 0.5
    assert summary["accuracy_wilson_95"] == pytest.approx((0.1500, 0.8500), abs=0.0001)
