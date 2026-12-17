"""Verify M1.3 representations on 20 frozen held-out questions per dataset."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from evaluate_held_out import DATASETS, MANIFEST, PROTOCOL, ROOT, cpu_config

from probe_dynamics.activations import (
    SCORE_ATOL,
    SMOKE_BLOCKS,
    SUM_ATOL,
    extract_final_token,
    extract_published_representations,
    hidden_state_indices,
    save_activations,
)
from probe_dynamics.environment import get_environment
from probe_dynamics.evaluation_bias import (
    continuation_ids,
    published_answer_parts,
    published_prompt,
)
from probe_dynamics.modeling import load_model


@torch.inference_mode()
def verify_indexing(loaded, token_ids) -> dict:
    """Compare the native tuple with observed embedding, block and norm outputs."""
    decoder = loaded.model.model
    observed = {}
    modules = {"embedding": decoder.embed_tokens, "norm": decoder.norm}
    modules.update(
        {index: layer for index, layer in enumerate(decoder.layers, start=1)}
    )

    def collect(key):
        def hook(_module, _inputs, output):
            observed[key] = output[0, -1].detach().clone()

        return hook

    hooks = [
        module.register_forward_hook(collect(key)) for key, module in modules.items()
    ]
    try:
        inputs = torch.tensor([token_ids], device=loaded.device)
        output = decoder(input_ids=inputs, output_hidden_states=True, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    states = output.hidden_states
    count = len(decoder.layers)
    if len(states) != count + 1:
        raise ValueError("unexpected native hidden-state tuple length")
    torch.testing.assert_close(states[0][0, -1], observed["embedding"], atol=0, rtol=0)
    for block in range(1, count):
        torch.testing.assert_close(
            states[block][0, -1], observed[block], atol=0, rtol=0
        )
    torch.testing.assert_close(states[-1], output.last_hidden_state, atol=0, rtol=0)
    torch.testing.assert_close(states[-1][0, -1], observed["norm"], atol=0, rtol=0)
    norm_difference = (states[-1][0, -1] - observed[count]).abs().max().item()
    if norm_difference == 0:
        raise ValueError(
            "expected to distinguish the final RMSNorm from the raw final block output"
        )
    return {
        "hidden_state_count": len(states),
        "embedding_matches_index_zero": True,
        "intermediate_block_indices_verified": list(range(1, count)),
        "final_index_matches_final_rmsnorm": True,
        "final_index_max_abs_difference_from_raw_block": norm_difference,
    }


def verify_candidate_scores(
    loaded, question, options, prompt, answer, selected, scores, held_out
):
    rendered = published_prompt(loaded, question)
    max_rank_diff = max_sum_diff = 0.0
    for index, text in enumerate(options):
        prefix, continuation = published_answer_parts(rendered, text)
        ids, boundary = continuation_ids(
            loaded.tokenizer, prefix, continuation, add_special_tokens=True
        )
        if tuple(ids[:boundary]) != prompt.token_ids:
            raise ValueError("question-only input is not the scoring prefix")
        if index == selected:
            if tuple(ids) != answer.token_ids:
                raise ValueError(
                    "selected-answer input differs from the scored candidate"
                )
            captured = answer
        else:
            captured = extract_final_token(loaded, ids, (1,), score_from=boundary)
        rank = captured.score["sum_log_likelihood"] / len(text)
        rank_diff = max(
            abs(rank - scores[index]["char_normalised_log_likelihood"]),
            abs(rank - held_out["published"]["candidate_scores"][index]),
        )
        sum_diff = max(
            abs(
                captured.score["sum_log_likelihood"]
                - scores[index]["sum_log_likelihood"]
            ),
            abs(
                captured.score["sum_log_likelihood"]
                - held_out["published_candidate_details"][index]["sum_log_likelihood"]
            ),
        )
        if not (rank_diff <= SCORE_ATOL and sum_diff <= SUM_ATOL):
            raise ValueError(
                "native hidden-state capture changed candidate scores beyond tolerance"
            )
        max_rank_diff = max(max_rank_diff, rank_diff)
        max_sum_diff = max(max_sum_diff, sum_diff)
    return max_rank_diff, max_sum_diff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--held-out", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cpu-threads", type=int, default=4)
    layers = parser.add_mutually_exclusive_group()
    layers.add_argument("--layers", type=int, nargs="+")
    layers.add_argument("--all-layers", action="store_true")
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    try:
        config = cpu_config(args.config)
        report_path = args.held_out or config.artifact_dir / "m1.3-held-out.json"
        output_dir = args.output_dir or config.artifact_dir / "m1.3-activations"
        if output_dir.exists():
            raise FileExistsError(f"{output_dir} exists. Choose a new --output-dir")
        held_out = json.loads(report_path.read_text(encoding="utf-8"))
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if held_out["protocol"] != PROTOCOL or not held_out["activation_gate_pass"]:
            raise ValueError(
                "the frozen held-out activation gate must pass before extraction"
            )
        for name, frozen in manifest["datasets"].items():
            scored = held_out["datasets"][name]
            scored_ids = [
                {"question_id": row["question_id"], "row_index": row["row_index"]}
                for row in scored["questions"]
            ]
            if (
                scored_ids != frozen["questions"]
                or scored["source"] != frozen["source"]
                or not scored["gate_pass"]
            ):
                raise ValueError(
                    f"{name} suitability report does not match the frozen manifest"
                )

        torch.set_num_threads(args.cpu_threads)
        loaded = load_model(config)
        model = loaded.metadata()
        if model != held_out["model"]:
            raise ValueError("suitability and activation model metadata differ")
        if (model["transformer_layers"], model["hidden_size"]) != (30, 576):
            raise ValueError("unexpected architecture for the pinned checkpoint")
        blocks = hidden_state_indices(
            None if args.all_layers else args.layers or SMOKE_BLOCKS,
            model["transformer_layers"],
        )
        vectors_a, vectors_b, questions = [], [], []
        max_rank_diff = max_sum_diff = 0.0
        verified_scores = 0
        indexing = None
        for name, (source, loader, unpack) in DATASETS.items():
            rows = loader(config)
            for example in held_out["datasets"][name]["questions"][:20]:
                row_index = example["row_index"]
                row = rows[row_index]
                if (row.get("id") or f"validation:{row_index}") != example[
                    "question_id"
                ]:
                    raise ValueError(
                        "activation sample ID differs from the pinned dataset"
                    )
                question, options, reference = unpack(row)
                prompt, answer, selected, scores = extract_published_representations(
                    loaded, question, options, blocks
                )
                if (
                    selected != example["published"]["semantic_index"]
                    or reference != example["reference_index"]
                ):
                    raise ValueError(
                        "selected or reference answer differs from the held-out record"
                    )
                if indexing is None:
                    indexing = verify_indexing(loaded, prompt.token_ids)
                rank_diff, sum_diff = verify_candidate_scores(
                    loaded, question, options, prompt, answer, selected, scores, example
                )
                max_rank_diff = max(max_rank_diff, rank_diff)
                max_sum_diff = max(max_sum_diff, sum_diff)
                verified_scores += len(options)
                for representation in (prompt, answer):
                    repeat = extract_final_token(
                        loaded, representation.token_ids, blocks
                    )
                    if (
                        representation.values.requires_grad
                        or representation.values.grad_fn is not None
                    ):
                        raise ValueError("representation unexpectedly tracks gradients")
                    torch.testing.assert_close(
                        representation.values, repeat.values, atol=0, rtol=0
                    )
                vectors_a.append(prompt.values.numpy())
                vectors_b.append(answer.values.numpy())
                questions.append(
                    {
                        "sample_id": f"{name}/{example['question_id']}",
                        "dataset": name,
                        "dataset_revision": source.get(
                            "source_revision", source["revision"]
                        ),
                        "question_id": example["question_id"],
                        "dataset_row": example["row_index"],
                        "reference_index": reference,
                        "selected_index": selected,
                        "correct": selected == reference,
                        "candidate_scores": scores,
                        "top_two_margin": example["published"]["top_two_margin"],
                        "question_only": {
                            **prompt.metadata(),
                            "includes_selected_answer": False,
                        },
                        "selected_answer": {
                            **answer.metadata(),
                            "includes_selected_answer": True,
                        },
                        "answer_continuation_start": len(prompt.token_ids),
                    }
                )
            print(f"{name}: 20 activation samples verified", flush=True)

        array_a, array_b = np.stack(vectors_a), np.stack(vectors_b)
        metadata = {
            "model": model,
            "environment": get_environment(config.device),
            "cpu_threads": torch.get_num_threads(),
            "block_depths": list(blocks),
            "array_shape": list(array_a.shape),
            "array_dtype": str(array_a.dtype),
            "indexing_verification": indexing,
            "repeatability": {
                "elementwise_equal": True,
                "representations_repeated": len(questions) * 2,
            },
            "candidate_score_verification": {
                "compared_candidates": verified_scores,
                "rank_score_atol": SCORE_ATOL,
                "sum_log_likelihood_atol": SUM_ATOL,
                "max_abs_rank_score_difference": max_rank_diff,
                "max_abs_sum_log_likelihood_difference": max_sum_diff,
            },
            "questions": questions,
        }
        save_activations(output_dir, metadata, array_a, array_b)
        print(f"Verified NPZ and JSON reload in {output_dir}")
    except (AssertionError, KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Activation smoke test failed: {exc}\n")


if __name__ == "__main__":
    main()
