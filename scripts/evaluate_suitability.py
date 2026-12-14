"""Run the fixed ARC-Easy and PIQA validation pilot and save per-question results."""

import argparse
import hashlib
import json
import platform
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import torch
from datasets import Dataset
from huggingface_hub import hf_hub_download

from probe_dynamics.config import Config, load_config
from probe_dynamics.environment import get_environment
from probe_dynamics.modeling import LoadedModel, load_model
from probe_dynamics.reproducibility import set_seed
from probe_dynamics.suitability import (
    PROMPT_INSTRUCTION,
    assess_suitability,
    score_question,
    select_indices,
    summarise,
)

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
COUNT = 200
ARC = {
    "dataset": "allenai/ai2_arc",
    "config": "ARC-Easy",
    "revision": "210d026faf9955653af8916fad021475a3f00453",
    "split": "validation",
    "split_size": 570,
}
PIQA = {
    "dataset": "ybisk/piqa",
    "config": "plain_text",
    "revision": "2e8ac2dffd59bac8c3c6714948f4c551a0848bb0",
    "source_repository": "ybisk/ybisk.github.io",
    "source_revision": "21edab439af693b961be2f069e8690a88d3b4e37",
    "split": "validation",
    "split_size": 1838,
}
PIQA_BLOBS = {
    "valid.jsonl": "da35972044f4a35e0053ff09a97ed7926ed3b8b4",
    "valid-labels.lst": "2cec30af5415a24647d70417db4df35c202c6c34",
}


def load_arc(config: Config) -> Dataset:
    path = hf_hub_download(
        ARC["dataset"],
        "ARC-Easy/validation-00000-of-00001.parquet",
        repo_type="dataset",
        revision=ARC["revision"],
        cache_dir=config.data_dir / "hub",
        local_files_only=config.local_files_only,
        token=False,
    )
    return Dataset.from_parquet(path, cache_dir=str(config.data_dir / "arrow"))


def read_piqa_file(config: Config, filename: str) -> list[str]:
    revision = PIQA["source_revision"]
    path = config.data_dir / "piqa" / revision / filename
    cached = path.is_file()
    if cached:
        content = path.read_bytes()
    else:
        if config.local_files_only:
            raise FileNotFoundError(f"Missing offline PIQA validation file {path}")
        repository = PIQA["source_repository"]
        url = f"https://raw.githubusercontent.com/{repository}/{revision}/piqa/data/{filename}"
        with urlopen(url, timeout=30) as response:
            content = response.read()
    git_blob = f"blob {len(content)}\0".encode() + content
    if (
        hashlib.sha1(git_blob, usedforsecurity=False).hexdigest()
        != PIQA_BLOBS[filename]
    ):
        raise ValueError(
            f"PIQA file {filename} does not match the pinned upstream Git blob"
        )
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return content.decode("utf-8").splitlines()


def load_piqa(config: Config) -> list[dict]:
    questions = read_piqa_file(config, "valid.jsonl")
    labels = read_piqa_file(config, "valid-labels.lst")
    return [
        {**json.loads(question), "label": int(label)}
        for question, label in zip(questions, labels, strict=True)
    ]


def unpack_arc(row: dict) -> tuple[str, list[str], int]:
    choices = row["choices"]
    labels, options = choices["label"], choices["text"]
    if len(labels) != len(options) or len(set(labels)) != len(labels):
        raise ValueError("ARC row has inconsistent answer labels")
    return row["question"], options, labels.index(row["answerKey"])


def unpack_piqa(row: dict) -> tuple[str, list[str], int]:
    return row["goal"], [row["sol1"], row["sol2"]], row["label"]


def evaluate(loaded: LoadedModel, rows, source: dict, unpack) -> dict:
    if len(rows) != source["split_size"]:
        raise ValueError(f"Unexpected split size for {source['dataset']}: {len(rows)}")
    results, failures, selected_ids = [], [], []
    for index in select_indices(len(rows), COUNT, SEED):
        row = rows[index]
        question_id = row.get("id") or f"validation:{index}"
        selected_ids.append(question_id)
        identity = {
            "question_id": question_id,
            "row_index": index,
            "dataset": source["dataset"],
            "revision": source.get("source_revision", source["revision"]),
        }
        try:
            results.append({**identity, **score_question(loaded, *unpack(row))})
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            failures.append({**identity, "error": f"{type(exc).__name__}: {exc}"})
    return {
        "source": source,
        "selected_question_ids": selected_ids,
        "summary": summarise(results, failures),
        "results": results,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")

    try:
        config = load_config(args.config)
        if args.local_files_only:
            config = replace(config, local_files_only=True)
        torch.set_num_threads(args.cpu_threads)
        set_seed(SEED)
        loaded = load_model(config)
        dataset_inputs = {
            "ARC-Easy": (load_arc(config), ARC, unpack_arc),
            "PIQA": (load_piqa(config), PIQA, unpack_piqa),
        }
        start = perf_counter()
        datasets = {}
        for name, inputs in dataset_inputs.items():
            print(f"Scoring {COUNT} {name} validation questions", flush=True)
            datasets[name] = evaluate(loaded, *inputs)
        report = {
            "model": loaded.metadata(),
            "environment": get_environment(config.device),
            "processor": platform.processor(),
            "cpu_threads": torch.get_num_threads(),
            "selection_seed": SEED,
            "sample_per_dataset": COUNT,
            "prompt_instruction": PROMPT_INSTRUCTION,
            "scoring": "next-token logits with softmax over verified single-token labels",
            "evaluation_seconds": perf_counter() - start,
            "datasets": datasets,
            "suitability": assess_suitability(
                [item["summary"] for item in datasets.values()]
            ),
        }
        output = args.output or config.artifact_dir / "m1.2-suitability.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Suitability pilot failed: {exc}\n")
    print(output)
    if any(item["failures"] for item in datasets.values()):
        parser.exit(1, "Pilot has failed evaluations. See the report.\n")


if __name__ == "__main__":
    main()
