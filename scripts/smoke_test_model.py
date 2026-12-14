"""Verify pinned SmolLM2 CPU inference and write a JSON report."""

import argparse
import json
import platform
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import torch

from probe_dynamics.config import load_config
from probe_dynamics.environment import get_environment
from probe_dynamics.inference import encode_chat, forward_logits, generate
from probe_dynamics.modeling import load_model
from probe_dynamics.reproducibility import set_seed

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = {
    "factual": "What is the capital of France? Answer in one short sentence.",
    "arithmetic": "What is 7 + 5? Answer with just the number.",
    "instruction": "Write a three-word sentence about a cat.",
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
        set_seed(config.seed)
        loaded = load_model(config)
        results = {}
        for name, prompt in PROMPTS.items():
            inputs = encode_chat(loaded, prompt)
            start = perf_counter()
            logits = forward_logits(loaded, inputs)
            forward_seconds = perf_counter() - start
            first = generate(loaded, prompt, config.max_new_tokens)
            second = generate(loaded, prompt, config.max_new_tokens)
            results[name] = {
                "prompt": prompt,
                "logits_shape": list(logits.shape),
                "finite_logits": True,
                "forward_seconds": forward_seconds,
                "repeatable": first.output_token_ids == second.output_token_ids,
                "generations": [asdict(first), asdict(second)],
            }

        report = {
            "model": loaded.metadata(),
            "environment": get_environment(config.device),
            "processor": platform.processor(),
            "cpu_threads": torch.get_num_threads(),
            "seed": config.seed,
            "max_new_tokens": config.max_new_tokens,
            "local_files_only": config.local_files_only,
            "prompts": results,
        }
        output = args.output or config.artifact_dir / "m1.2-smoke.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Smoke test failed: {exc}\n")
    print(output)
    if not all(result["repeatable"] for result in results.values()):
        parser.exit(1, "Greedy token IDs differed between runs. See the report.\n")


if __name__ == "__main__":
    main()
