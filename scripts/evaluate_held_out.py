"""Freeze and score the M1.3 validation sample using the pinned CPU environment."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from random import Random
from string import ascii_uppercase

import numpy as np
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
from investigate_evaluation_bias import BASELINE_COMMIT as M12_COMMIT
from investigate_evaluation_bias import MANIFEST as PILOT_MANIFEST
from investigate_evaluation_bias import PILOT_MODEL, PILOT_REVISION

from probe_dynamics.config import load_config
from probe_dynamics.environment import get_environment
from probe_dynamics.evaluation_bias import (
    paired_summary,
    prediction_summary,
    score_published_recipe,
)
from probe_dynamics.modeling import load_model
from probe_dynamics.suitability import PROMPT_INSTRUCTION, score_question

BASELINE = "d773974651bd0067d2b2bde9ffd3c9d3a07f4807"
MANIFEST = ROOT / "docs/m1.3-held-out-question-ids.json"
DATASETS = {
    "ARC-Easy": (ARC, load_arc, unpack_arc),
    "PIQA": (PIQA, load_piqa, unpack_piqa),
}
PROTOCOL = {
    "baseline_commit": BASELINE,
    "pilot_commit": M12_COMMIT,
    "model_id": PILOT_MODEL,
    "model_revision": PILOT_REVISION,
    "sampling_seed": 43,
    "sample_size_per_dataset": 200,
    "sampling": "Python Random(43).sample independently on each split after filtering pilot IDs, then sorted by row index",
    "activation_sample": "first 20 frozen rows by original dataset order per dataset",
    "bootstrap_seed": 4301,
    "bootstrap_resamples": 10000,
    "bootstrap_interval": "95% percentile interval for published minus letter accuracy, resampling paired questions",
    "accuracy_interval": "95% Wilson",
    "scoring": {
        "few_shot": 0,
        "letter_instruction": PROMPT_INSTRUCTION,
        "letter_scoring": "original M1.2 prompt and next-token answer-letter logits",
        "published_prompt": "Question: {question}\nAnswer: inside the pinned chat template, with choices hidden",
        "published_scoring": "M1.2A character-normalised log likelihood, with assistant-marker trailing whitespace and one space before verbatim answer text",
        "tie_break": "first candidate in original option order",
    },
    "gate": {
        "required_datasets": ["ARC-Easy", "PIQA"],
        "min_accuracy_margin_above_chance": 0.05,
        "wilson_lower_bound_must_exceed_chance": True,
        "max_failed_evaluations": 0,
    },
}


def cpu_config(path: Path):
    config = load_config(path)
    if (config.model_id, config.model_revision) != (PILOT_MODEL, PILOT_REVISION):
        raise ValueError("M1.3 requires the pinned SmolLM2 model and revision")
    return replace(config, device="cpu", model_dtype="float32", local_files_only=True)


def freeze_sample(datasets: dict) -> dict:
    pilot = json.loads(PILOT_MANIFEST.read_text(encoding="utf-8"))["datasets"]
    frozen = {}
    for name, rows in datasets.items():
        source = DATASETS[name][0]
        if len(rows) != source["split_size"] or pilot[name]["source"] != source:
            raise ValueError(f"{name} dataset disagrees with the pinned pilot source")
        identities = [
            row.get("id") or f"validation:{index}" for index, row in enumerate(rows)
        ]
        excluded = set(pilot[name]["selected_question_ids"])
        if len(set(identities)) != len(rows) or not excluded <= set(identities):
            raise ValueError(f"{name} question identity validation failed")
        available = [
            index for index, name_id in enumerate(identities) if name_id not in excluded
        ]
        selected = sorted(
            Random(PROTOCOL["sampling_seed"]).sample(
                available, PROTOCOL["sample_size_per_dataset"]
            )
        )
        frozen[name] = {
            "source": source,
            "questions": [
                {"question_id": identities[index], "row_index": index}
                for index in selected
            ],
        }
    return {"protocol": PROTOCOL, "datasets": frozen}


def paired_bootstrap(pairs: list[tuple[dict, dict]]) -> dict:
    if not pairs:
        return {"accuracy_difference": None, "accuracy_difference_bootstrap_95": None}
    delta = np.array(
        [int(right["correct"]) - int(left["correct"]) for left, right in pairs]
    )
    rng = np.random.default_rng(PROTOCOL["bootstrap_seed"])
    indices = rng.integers(
        len(delta), size=(PROTOCOL["bootstrap_resamples"], len(delta))
    )
    means = delta[indices].mean(axis=1)
    return {
        "accuracy_difference": float(delta.mean()),
        "accuracy_difference_bootstrap_95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def score_dataset(loaded, name, rows, frozen) -> dict:
    unpack = DATASETS[name][2]
    results, failures, chance_rates = [], [], []
    for number, identity in enumerate(frozen["questions"], start=1):
        entry = dict(identity)
        try:
            question, options, reference = unpack(rows[entry["row_index"]])
            chance_rates.append(1 / len(options))
            entry["reference_index"] = reference
            for method in ("letters", "published"):
                try:
                    if method == "letters":
                        letter = score_question(loaded, question, options, reference)
                        label = letter["predicted_answer"]
                        candidate_scores = list(letter["candidate_scores"].values())
                    else:
                        scores = score_published_recipe(loaded, question, options)
                        candidate_scores = [
                            candidate["char_normalised_log_likelihood"]
                            for candidate in scores
                        ]
                        label = ascii_uppercase[
                            max(range(len(options)), key=candidate_scores.__getitem__)
                        ]
                        entry["published_candidate_details"] = scores
                    index = ascii_uppercase.index(label)
                    top, second = sorted(candidate_scores, reverse=True)[:2]
                    entry[method] = {
                        "predicted_label": label,
                        "semantic_index": index,
                        "correct": index == reference,
                        "candidate_scores": candidate_scores,
                        "top_two_margin": top - second,
                    }
                except (KeyError, ValueError, RuntimeError) as exc:
                    failures.append({**identity, "method": method, "error": str(exc)})
        except (KeyError, ValueError) as exc:
            failures.append({**identity, "method": "dataset", "error": str(exc)})
        results.append(entry)
        if number % 50 == 0:
            print(f"{name} held-out: {number}/{len(frozen['questions'])}", flush=True)
    summaries = {
        method: prediction_summary([row[method] for row in results if method in row])
        for method in ("letters", "published")
    }
    pairs = [
        (row["letters"], row["published"])
        for row in results
        if "letters" in row and "published" in row
    ]
    chance = float(np.mean(chance_rates)) if chance_rates else None
    published = summaries["published"]
    gate_pass = (
        not failures
        and published["accuracy"] - chance
        >= PROTOCOL["gate"]["min_accuracy_margin_above_chance"]
        and published["accuracy_wilson_95"][0] > chance
    )
    return {
        "source": frozen["source"],
        "nominal_chance": chance,
        "summaries": summaries,
        "paired": {**paired_summary(pairs), **paired_bootstrap(pairs)},
        "gate_pass": gate_pass,
        "questions": results,
        "failures": failures,
    }


def write_json(path: Path, report: dict) -> None:
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    try:
        config = cpu_config(args.config)
        rows = {name: load(config) for name, (_, load, _) in DATASETS.items()}
        expected = freeze_sample(rows)
        if args.freeze:
            write_json(args.manifest, expected)
            print(args.manifest)
            return
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if manifest != expected:
            raise ValueError(
                "held-out manifest differs from the frozen protocol and question selection"
            )
        output = args.output or config.artifact_dir / "m1.3-held-out.json"
        if output.exists():
            raise FileExistsError(f"{output} exists. Choose a new --output path")
        torch.set_num_threads(args.cpu_threads)
        loaded = load_model(config)
        datasets = {
            name: score_dataset(loaded, name, questions, manifest["datasets"][name])
            for name, questions in rows.items()
        }
        passed = all(item["gate_pass"] for item in datasets.values())
        write_json(
            output,
            {
                "protocol": manifest["protocol"],
                "model": loaded.metadata(),
                "environment": get_environment(config.device),
                "cpu_threads": torch.get_num_threads(),
                "activation_gate_pass": passed,
                "datasets": datasets,
            },
        )
        print(output)
        print(f"Activation gate passed: {passed}")
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Held-out evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
