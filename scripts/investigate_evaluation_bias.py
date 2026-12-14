"""Run the M1.2A diagnostics using the pinned CPU model and cached pilot data."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from statistics import mean
from string import ascii_uppercase
from time import perf_counter

import torch
from evaluate_suitability import (
    ARC,
    PIQA,
    ROOT,
    load_arc,
    load_piqa,
    unpack_arc,
    unpack_piqa,
)

from probe_dynamics.config import load_config
from probe_dynamics.environment import get_environment
from probe_dynamics.evaluation_bias import (
    CONTENT_INSTRUCTION,
    paired_summary,
    permute_options,
    prediction_summary,
    score_content,
    score_published_recipe,
    semantic_index,
)
from probe_dynamics.modeling import load_model
from probe_dynamics.reproducibility import set_seed
from probe_dynamics.suitability import PROMPT_INSTRUCTION, score_question

BASELINE_COMMIT = "dfc0f1a7ad3d3224ecc7b1f69941a6fc13d30450"
PILOT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
PILOT_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
MANIFEST = ROOT / "docs/m1.2-pilot-question-ids.json"
METHODS = ("original_letters", "permuted_letters", "summed_content", "mean_content")


def letter_prediction(scored: dict, order: list[int]) -> dict:
    label = scored["predicted_answer"]
    return {
        "predicted_label": label,
        "semantic_index": semantic_index(label, order),
        "correct": scored["correct"],
        "choice_confidence": scored["confidence"],
        "candidate_scores": scored["candidate_scores"],
    }


def pilot_records(name, rows, source, baseline, manifest):
    if (
        len(rows) != source["split_size"]
        or baseline["source"] != source
        or manifest["source"] != source
        or baseline["failures"]
    ):
        raise ValueError(f"{name} does not match the pinned M1.2 dataset and pilot")
    previous = baseline["results"]
    ids = [row["question_id"] for row in previous]
    if (
        len(ids) != 200
        or len(set(ids)) != 200
        or ids != manifest["selected_question_ids"]
    ):
        raise ValueError(
            f"{name} question identities do not match the exclusion manifest"
        )

    for recorded in previous:
        index = recorded["row_index"]
        row = rows[index]
        question_id = recorded["question_id"]
        if question_id != (row.get("id") or f"validation:{index}"):
            raise ValueError(f"{name} row {index} does not match {question_id}")
        yield recorded, row


def evaluate_dataset(loaded, name, records, source, unpack) -> dict:
    results, failures = [], []
    for number, (recorded, row) in enumerate(records, start=1):
        question_id = recorded["question_id"]
        question, options, reference = unpack(row)
        original_order = list(range(len(options)))
        shuffled, new_reference, order = permute_options(
            options, reference, question_id, reverse=name == "PIQA"
        )
        original = score_question(loaded, question, options, reference)
        if any(
            original[key] != recorded[key]
            for key in ("correct", "predicted_answer", "reference_answer")
        ):
            raise ValueError(
                f"{name} {question_id} original labels differ from the saved pilot"
            )
        permuted = score_question(loaded, question, shuffled, new_reference)
        result = {
            "question_id": question_id,
            "row_index": recorded["row_index"],
            "reference_semantic_index": reference,
            "reference_label_original": original["reference_answer"],
            "reference_label_permuted": permuted["reference_answer"],
            "permutation_new_to_original": order,
            "original_letters": letter_prediction(original, original_order),
            "permuted_letters": letter_prediction(permuted, order),
        }
        try:
            content = score_content(loaded, question, options)
            result["content_candidate_scores"] = content
            for method, key in (
                ("summed_content", "sum_log_likelihood"),
                ("mean_content", "mean_log_likelihood"),
            ):
                prediction = max(
                    original_order, key=lambda position: content[position][key]
                )
                result[method] = {
                    "predicted_label": ascii_uppercase[prediction],
                    "semantic_index": prediction,
                    "correct": prediction == reference,
                }
        except ValueError as exc:
            failures.append(
                {"question_id": question_id, "method": "content", "error": str(exc)}
            )
        results.append(result)
        if number % 50 == 0:
            print(f"{name}: {number}/200 questions scored", flush=True)

    summaries = {
        method: prediction_summary([row[method] for row in results if method in row])
        for method in METHODS
    }
    for method in ("original_letters", "permuted_letters"):
        summaries[method]["mean_choice_confidence"] = mean(
            row[method]["choice_confidence"] for row in results
        )
    return {
        "source": source,
        "summaries": summaries,
        "paired_vs_original": {
            method: paired_summary(
                [
                    (row["original_letters"], row[method])
                    for row in results
                    if method in row
                ]
            )
            for method in METHODS[1:]
        },
        "questions": results,
        "failures": failures,
    }


def evaluate_published(loaded, name, records, source, unpack) -> dict:
    results, failures = [], []
    for number, (recorded, row) in enumerate(records, start=1):
        question_id = recorded["question_id"]
        question, options, reference = unpack(row)
        try:
            candidates = score_published_recipe(loaded, question, options)
            prediction = max(
                range(len(options)),
                key=lambda position: candidates[position][
                    "char_normalised_log_likelihood"
                ],
            )
            results.append(
                {
                    "question_id": question_id,
                    "row_index": recorded["row_index"],
                    "candidate_scores": candidates,
                    "reference_semantic_index": reference,
                    "predicted_label": ascii_uppercase[prediction],
                    "semantic_index": prediction,
                    "correct": prediction == reference,
                }
            )
        except ValueError as exc:
            failures.append({"question_id": question_id, "error": str(exc)})
        if number % 50 == 0:
            print(
                f"{name} (published recipe): {number}/200 questions scored", flush=True
            )
    return {
        "source": source,
        "summary": prediction_summary(results),
        "questions": results,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument(
        "--published-only",
        action="store_true",
        help="run only the published LightEval recipe on the pilot validation subset",
    )
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    try:
        config = replace(
            load_config(args.config),
            device="cpu",
            local_files_only=True,
            model_dtype="float32",
        )
        if (config.model_id, config.model_revision) != (
            PILOT_MODEL,
            PILOT_REVISION,
        ):
            raise ValueError("M1.2A requires the pinned SmolLM2-135M-Instruct model")
        baseline_path = args.baseline or config.artifact_dir / "m1.2-suitability.json"
        filename = (
            "m1.2a-published-subset.json"
            if args.published_only
            else "m1.2a-evaluation-bias.json"
        )
        output = args.output or config.artifact_dir / filename
        if output.exists():
            raise FileExistsError(f"{output} exists. Choose a new --output path")
        prior_bytes = baseline_path.read_bytes()
        baseline = json.loads(prior_bytes)
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))["datasets"]
        if any(
            baseline["model"][key] != expected
            for key, expected in (
                ("model_id", config.model_id),
                ("model_revision", config.model_revision),
                ("tokenizer_revision", config.model_revision),
                ("device", "cpu"),
                ("dtype", "torch.float32"),
            )
        ):
            raise ValueError("baseline model, tokenizer or compute settings differ")
        torch.set_num_threads(args.cpu_threads)
        set_seed(42)
        loaded = load_model(config)
        start = perf_counter()
        datasets = {}
        evaluate = evaluate_published if args.published_only else evaluate_dataset
        for name, loader, source, unpack in (
            ("ARC-Easy", load_arc, ARC, unpack_arc),
            ("PIQA", load_piqa, PIQA, unpack_piqa),
        ):
            records = pilot_records(
                name, loader(config), source, baseline["datasets"][name], manifest[name]
            )
            datasets[name] = evaluate(loaded, name, records, source, unpack)
        if baseline_path.read_bytes() != prior_bytes:
            raise ValueError("the baseline report changed during the diagnostic")
        report = {
            "baseline_commit": BASELINE_COMMIT,
            "baseline_report_sha256": hashlib.sha256(prior_bytes).hexdigest(),
            "model": loaded.metadata(),
            "environment": get_environment(config.device),
            "cpu_threads": torch.get_num_threads(),
            "elapsed_seconds": perf_counter() - start,
            "protocol": {
                "few_shot": 0,
                "input_format": "{instruction}\n\n{question}\n{letter}. {choice}\n... in the official user chat template with an assistant generation marker",
                "letter_instruction": PROMPT_INSTRUCTION,
                "letter_scoring": "next-token logit for each verified single-token letter; candidate softmax",
                "content_instruction": CONTENT_INSTRUCTION,
                "content_continuation": "stripped verbatim option text directly after the assistant marker; no added EOS",
                "content_scoring": "sum and mean token log likelihood over the continuation only",
                "arc_order": "Python Random(f'42:{question_id}').shuffle until different from original",
                "piqa_order": "reverse",
                "semantic_index": "zero-based original option position",
                "tie_break": "first choice in presented order",
            },
            "datasets": datasets,
        }
        if args.published_only:
            report["protocol"] = {
                "few_shot": 0,
                "input_format": "Question: {question}\nAnswer: in the official user chat template; options are hidden",
                "continuation": "trailing assistant-marker whitespace followed by one space and verbatim answer text",
                "scoring": "summed token log likelihood divided by Python len(answer text), excluding the added space",
                "light_eval_revision": "ea46419a93fb390e8f694f7c6c64c1e684487c9d",
                "smollm_recipe_revision": "d3bb683bc123a1954b289b70dd8119b51c358018",
                "published_splits": {"ARC-Easy": "test", "PIQA": "validation"},
                "local_scope": "200 validation questions per dataset; Transformers float32 CPU",
                "tie_break": "first choice in original order",
            }
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Evaluation bias investigation failed: {exc}\n")
    print(output)
    if any(item["failures"] for item in datasets.values()):
        parser.exit(1, "Some evaluations failed. See the diagnostic report.\n")


if __name__ == "__main__":
    main()
