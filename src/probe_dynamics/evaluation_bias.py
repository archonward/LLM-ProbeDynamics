"""Measure answer-order sensitivity and teacher-forced answer likelihood."""

from collections import Counter
from random import Random
from string import ascii_uppercase

import torch

from probe_dynamics.inference import forward_logits, render_chat
from probe_dynamics.modeling import LoadedModel
from probe_dynamics.suitability import wilson_interval

CONTENT_INSTRUCTION = (
    "Choose the best answer. Reply with the exact text of your choice."
)


def permute_options(
    options: list[str], reference_index: int, question_id: str, *, reverse: bool
) -> tuple[list[str], int, list[int]]:
    """Return new choices, the new reference position and a new-to-original index map."""
    if len(options) < 2 or not 0 <= reference_index < len(options):
        raise ValueError("expected at least two options and a valid reference index")
    original = list(range(len(options)))
    order = original[::-1] if reverse else original.copy()
    if not reverse:
        rng = Random(f"42:{question_id}")
        while order == original:
            rng.shuffle(order)
    return [options[index] for index in order], order.index(reference_index), order


def semantic_index(label: str, order: list[int]) -> int:
    """Recover the original answer identity from a displayed label."""
    if len(label) != 1 or label not in ascii_uppercase[: len(order)]:
        raise ValueError(f"invalid answer label {label!r}")
    return order[ascii_uppercase.index(label)]


def continuation_ids(
    tokenizer, prefix: str, continuation: str, *, add_special_tokens: bool = False
) -> tuple[list[int], int]:
    """Tokenize the joint text and verify that it preserves the prompt-token boundary."""
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=add_special_tokens)
    full_ids = tokenizer.encode(
        prefix + continuation, add_special_tokens=add_special_tokens
    )
    count = len(prefix_ids)
    if not count or len(full_ids) <= count or full_ids[:count] != prefix_ids:
        raise ValueError(
            "continuation does not start at a stable non-empty token boundary"
        )
    return full_ids, count


def candidate_log_likelihood(
    logits: torch.Tensor, input_ids: torch.Tensor, prompt_tokens: int
) -> dict:
    """Score one unpadded sequence using positions immediately before candidate tokens."""
    if input_ids.ndim != 1 or logits.ndim != 2 or len(logits) != len(input_ids):
        raise ValueError(
            "expected one sequence and aligned position-by-vocabulary logits"
        )
    if not 0 < prompt_tokens < len(input_ids):
        raise ValueError("expected at least one prompt and one candidate token")
    candidate_ids = input_ids[prompt_tokens:].unsqueeze(-1)
    # Logits at position k predict the token at position k+1.
    predicting_logits = logits[prompt_tokens - 1 : -1].float()
    token_log_probs = predicting_logits.log_softmax(dim=-1).gather(-1, candidate_ids)
    total = token_log_probs.sum().item()
    return {
        "token_count": len(candidate_ids),
        "sum_log_likelihood": total,
        "mean_log_likelihood": total / len(candidate_ids),
    }


def score_continuation(
    loaded: LoadedModel, prefix: str, continuation: str, *, published: bool = False
) -> dict:
    ids, prompt_tokens = continuation_ids(
        loaded.tokenizer, prefix, continuation, add_special_tokens=published
    )
    if published and len(ids) > 2048:
        raise ValueError("candidate exceeds the published 2048-token context limit")
    input_ids = torch.tensor([ids], device=loaded.device)
    logits = forward_logits(loaded, {"input_ids": input_ids})
    return candidate_log_likelihood(logits[0], input_ids[0], prompt_tokens)


def score_content(loaded: LoadedModel, question: str, options: list[str]) -> list[dict]:
    choices = "\n".join(
        f"{label}. {text}" for label, text in zip(ascii_uppercase, options)
    )
    prefix = render_chat(
        loaded.tokenizer, f"{CONTENT_INSTRUCTION}\n\n{question}\n{choices}"
    )
    return [score_continuation(loaded, prefix, text.strip()) for text in options]


def published_prompt(loaded: LoadedModel, question: str) -> str:
    return render_chat(loaded.tokenizer, f"Question: {question}\nAnswer:")


def published_answer_parts(rendered: str, text: str) -> tuple[str, str]:
    prefix = rendered.rstrip()
    # LightEval moves trailing context whitespace into the scored continuation.
    return prefix, rendered[len(prefix) :] + " " + text


def score_published_recipe(
    loaded: LoadedModel, question: str, options: list[str]
) -> list[dict]:
    """Apply the published LightEval chat and character-normalisation recipe."""
    rendered = published_prompt(loaded, question)
    candidates = []
    for text in options:
        prefix, continuation = published_answer_parts(rendered, text)
        scored = score_continuation(loaded, prefix, continuation, published=True)
        candidates.append(
            {
                **scored,
                "character_count": len(text),
                "char_normalised_log_likelihood": scored["sum_log_likelihood"]
                / len(text),
            }
        )
    return candidates


def prediction_summary(predictions: list[dict]) -> dict:
    count = len(predictions)
    correct = sum(row["correct"] for row in predictions)
    return {
        "evaluated": count,
        "correct": correct,
        "incorrect": count - correct,
        "accuracy": correct / count if count else None,
        "accuracy_wilson_95": wilson_interval(correct, count) if count else None,
        "label_counts": dict(
            sorted(Counter(row["predicted_label"] for row in predictions).items())
        ),
        "original_position_counts": dict(
            sorted(Counter(row["semantic_index"] + 1 for row in predictions).items())
        ),
    }


def paired_summary(pairs: list[tuple[dict, dict]]) -> dict:
    transitions = {
        "correct_to_correct": 0,
        "correct_to_incorrect": 0,
        "incorrect_to_correct": 0,
        "incorrect_to_incorrect": 0,
    }
    same_answer = same_label = 0
    for before, after in pairs:
        left = "correct" if before["correct"] else "incorrect"
        right = "correct" if after["correct"] else "incorrect"
        transitions[f"{left}_to_{right}"] += 1
        same_answer += before["semantic_index"] == after["semantic_index"]
        same_label += before["predicted_label"] == after["predicted_label"]
    count = len(pairs)
    return {
        "paired_questions": count,
        "same_semantic_answer": same_answer,
        "changed_semantic_answer": count - same_answer,
        "same_semantic_answer_rate": same_answer / count if count else None,
        "changed_semantic_answer_rate": (count - same_answer) / count
        if count
        else None,
        "same_label": same_label,
        "same_label_rate": same_label / count if count else None,
        "correctness_transitions": transitions,
    }
