"""Score constrained answer choices and summarise the exploratory pilot."""

import math
from random import Random
from statistics import mean, pstdev
from string import ascii_uppercase
from time import perf_counter

from probe_dynamics.inference import forward_logits, render_chat
from probe_dynamics.modeling import LoadedModel

PROMPT_INSTRUCTION = (
    "Choose the best answer. Reply with only the letter of your choice."
)


def select_indices(size: int, count: int, seed: int) -> list[int]:
    if not 0 < count <= size:
        raise ValueError("sample size must be positive and at most the split size")
    return sorted(Random(seed).sample(range(size), count))


def answer_token_ids(
    tokenizer, rendered: str, prefix_ids: list[int], labels: str
) -> list[int]:
    """Check that every candidate appends one distinct token to the same prefix."""
    ids = []
    for label in labels:
        encoded = tokenizer.encode(rendered + label, add_special_tokens=False)
        if len(encoded) != len(prefix_ids) + 1 or encoded[:-1] != prefix_ids:
            raise ValueError(
                f"Answer label {label!r} does not append exactly one token"
            )
        ids.append(encoded[-1])
    if len(set(ids)) != len(ids):
        raise ValueError("Answer labels map to duplicate token IDs")
    return ids


def score_question(
    loaded: LoadedModel, question: str, options: list[str], reference_index: int
) -> dict:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be non-empty text")
    if not 2 <= len(options) <= len(ascii_uppercase) or any(
        not isinstance(option, str) or not option.strip() for option in options
    ):
        raise ValueError("expected 2 to 26 non-empty answer choices")
    if type(reference_index) is not int or not 0 <= reference_index < len(options):
        raise ValueError("reference answer index is out of range")

    labels = ascii_uppercase[: len(options)]
    choices = "\n".join(
        f"{label}. {option}" for label, option in zip(labels, options, strict=True)
    )
    prompt = f"{PROMPT_INSTRUCTION}\n\n{question}\n{choices}"
    tokenizer = loaded.tokenizer
    rendered = render_chat(tokenizer, prompt)
    inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(
        loaded.device
    )
    token_ids = answer_token_ids(
        tokenizer, rendered, inputs["input_ids"][0].tolist(), labels
    )

    start = perf_counter()
    logits = forward_logits(loaded, inputs, last_only=True)[0, 0, token_ids].float()
    probabilities = logits.softmax(dim=0).tolist()
    prediction_index = logits.argmax().item()
    candidate_scores = dict(zip(labels, logits.tolist(), strict=True))
    duration = perf_counter() - start
    return {
        "reference_answer": labels[reference_index],
        "predicted_answer": labels[prediction_index],
        "correct": prediction_index == reference_index,
        "candidate_scores": candidate_scores,
        "candidate_probabilities": dict(zip(labels, probabilities, strict=True)),
        "candidate_token_ids": dict(zip(labels, token_ids, strict=True)),
        "confidence": probabilities[prediction_index],
        "inference_seconds": duration,
    }


def wilson_interval(correct: int, count: int) -> tuple[float, float]:
    if not 0 <= correct <= count or count == 0:
        raise ValueError("expected 0 <= correct <= count and positive count")
    z = 1.959963984540054
    rate = correct / count
    denominator = 1 + z**2 / count
    center = (rate + z**2 / (2 * count)) / denominator
    half_width = (
        z * math.sqrt((rate * (1 - rate) + z**2 / (4 * count)) / count) / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def summarise(results: list[dict], failures: list[dict]) -> dict:
    count = len(results)
    correct = sum(row["correct"] for row in results)
    confidence = [row["confidence"] for row in results]
    return {
        "evaluated": count,
        "correct": correct,
        "incorrect": count - correct,
        "accuracy": correct / count if count else None,
        "nominal_chance": mean(1 / len(row["candidate_scores"]) for row in results)
        if count
        else None,
        "accuracy_wilson_95": wilson_interval(correct, count) if count else None,
        "mean_confidence": mean(confidence) if count else None,
        "confidence_std": pstdev(confidence) if count else None,
        "mean_inference_seconds": mean(row["inference_seconds"] for row in results)
        if count
        else None,
        "failure_count": len(failures),
    }


def assess_suitability(summaries: list[dict]) -> dict:
    """Apply the fixed engineering criteria. A failed row makes the pilot inconclusive."""
    valid = [row for row in summaries if row["evaluated"]]
    above_chance = any(row["accuracy"] - row["nominal_chance"] >= 0.05 for row in valid)
    interval_above_chance = any(
        row["accuracy_wilson_95"][0] > row["nominal_chance"] for row in valid
    )
    balance = any(row["correct"] >= 30 and row["incorrect"] >= 30 for row in valid)
    variation = bool(valid) and all(row["confidence_std"] > 1e-6 for row in valid)
    manageable = bool(valid) and all(
        row["mean_inference_seconds"] <= 1 for row in valid
    )
    if len(valid) != len(summaries) or any(row["failure_count"] for row in summaries):
        classification = "Inconclusive"
    elif (
        above_chance and interval_above_chance and balance and variation and manageable
    ):
        classification = "Promising"
    elif (
        not balance
        or not variation
        or all(row["accuracy"] <= row["nominal_chance"] for row in valid)
    ):
        classification = "Unsuitable under the tested protocol"
    else:
        classification = "Inconclusive"
    return {
        "classification": classification,
        "accuracy_at_least_five_points_above_chance_on_any_dataset": above_chance,
        "wilson_lower_bound_above_chance_on_any_dataset": interval_above_chance,
        "at_least_30_correct_and_30_incorrect_on_any_dataset": balance,
        "confidence_std_above_1e_6_on_each_dataset": variation,
        "mean_inference_at_most_one_second_on_each_dataset": manageable,
    }
