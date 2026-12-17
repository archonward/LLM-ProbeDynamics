"""Extract token representations from the native Llama hidden-state tuple."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from probe_dynamics.evaluation_bias import (
    candidate_log_likelihood,
    continuation_ids,
    published_answer_parts,
    published_prompt,
    score_published_recipe,
)
from probe_dynamics.modeling import LoadedModel

SMOKE_BLOCKS = (1, 5, 10, 15, 20, 25, 30)
SCORE_ATOL = 1e-5
SUM_ATOL = 1e-4


def hidden_state_indices(
    blocks: Sequence[int] | None, num_blocks: int
) -> tuple[int, ...]:
    """Map one-based Llama block depths to indices. The last depth uses final RMSNorm."""
    indices = tuple(range(1, num_blocks + 1)) if blocks is None else tuple(blocks)
    if not indices or any(
        type(block) is not int or not 1 <= block <= num_blocks for block in indices
    ):
        raise ValueError(
            f"expected one or more integer block depths in [1, {num_blocks}]"
        )
    if len(set(indices)) != len(indices):
        raise ValueError("block depths must be unique")
    return indices


@dataclass(frozen=True)
class TokenActivation:
    values: torch.Tensor
    model_revision: str
    token_ids: tuple[int, ...]
    token_position: int
    hidden_state_indices: tuple[int, ...]
    hidden_state_count: int
    score: dict | None

    def metadata(self) -> dict:
        return {
            "token_ids": list(self.token_ids),
            "token_position": self.token_position,
            "token_id": self.token_ids[self.token_position],
            "hidden_state_indices": list(self.hidden_state_indices),
            "hidden_state_count": self.hidden_state_count,
            "native_entry_shape": [1, len(self.token_ids), self.values.shape[1]],
            "model_revision": self.model_revision,
        }


@torch.inference_mode()
def extract_final_token(
    loaded: LoadedModel,
    token_ids: Sequence[int],
    blocks: Sequence[int] | None = None,
    *,
    attention_mask: Sequence[int] | None = None,
    score_from: int | None = None,
) -> TokenActivation:
    """Extract one vector per block at the last valid token of a single sequence."""
    config = loaded.model.config
    if config.model_type != "llama":
        raise ValueError("hidden-state indexing has been verified for Llama only")
    indices = hidden_state_indices(blocks, config.num_hidden_layers)
    ids = tuple(token_ids)
    if attention_mask is not None:
        mask = tuple(attention_mask)
        if any(type(value) not in (bool, int) or value not in (0, 1) for value in mask):
            raise ValueError("attention_mask must contain only zeros and ones")
        valid = sum(mask)
        if (
            len(mask) != len(ids)
            or not valid
            or mask != (1,) * valid + (0,) * (len(ids) - valid)
        ):
            raise ValueError(
                "attention_mask must mark a non-empty prefix and optional right padding"
            )
        ids = ids[:valid]
    if not ids or any(
        type(token) is not int or not 0 <= token < config.vocab_size for token in ids
    ):
        raise ValueError("token_ids must contain valid vocabulary IDs for one sequence")
    if score_from is not None and not 0 < score_from < len(ids):
        raise ValueError(
            "score_from must separate non-empty prompt and answer segments"
        )

    loaded.model.eval()
    inputs = torch.tensor([ids], device=loaded.device)
    outputs = loaded.model(
        input_ids=inputs,
        output_hidden_states=list(indices),
        use_cache=False,
        logits_to_keep=1 if score_from is None else 0,
        return_dict=True,
    )
    states = outputs.hidden_states
    count = config.num_hidden_layers + 1
    shape = (1, len(ids), config.hidden_size)
    if (
        states is None
        or len(states) != count
        or any(
            states[index] is None or states[index].shape != shape for index in indices
        )
    ):
        raise ValueError(f"expected {count} hidden-state entries shaped {shape}")
    position = len(ids) - 1
    values = (
        torch.stack([states[index][0, position] for index in indices]).detach().cpu()
    )
    if not torch.isfinite(values).all().item():
        raise ValueError("extracted hidden states contain non-finite values")
    score = None
    if score_from is not None:
        score = candidate_log_likelihood(outputs.logits[0], inputs[0], score_from)
    return TokenActivation(
        values, loaded.revision, ids, position, indices, count, score
    )


def extract_published_representations(
    loaded: LoadedModel, question: str, options: list[str], blocks: Sequence[int] | None
) -> tuple[TokenActivation, TokenActivation, int, list[dict]]:
    """Compute prompt and model-selected answer features with no gold-label input."""
    scores = score_published_recipe(loaded, question, options)
    selected = max(
        range(len(scores)),
        key=lambda index: scores[index]["char_normalised_log_likelihood"],
    )
    rendered = published_prompt(loaded, question)
    prefix, continuation = published_answer_parts(rendered, options[selected])
    prompt_ids = loaded.tokenizer.encode(prefix, add_special_tokens=True)
    joint_ids, boundary = continuation_ids(
        loaded.tokenizer, prefix, continuation, add_special_tokens=True
    )
    if tuple(prompt_ids) != tuple(joint_ids[:boundary]):
        raise ValueError("scoring and question-only prefix differ")
    prompt = extract_final_token(loaded, prompt_ids, blocks)
    answer = extract_final_token(loaded, joint_ids, blocks, score_from=boundary)
    return prompt, answer, selected, scores


def save_activations(
    directory: Path,
    metadata: dict,
    question_only: np.ndarray,
    selected_answer: np.ndarray,
) -> None:
    """Write and verify the aligned NPZ and JSON bundle."""
    ids = np.asarray([row["sample_id"] for row in metadata["questions"]], dtype=np.str_)
    if not len(ids) or len(set(ids)) != len(ids):
        raise ValueError("activation sample IDs must be non-empty and unique")
    expected = (
        len(ids),
        len(metadata["block_depths"]),
        metadata["model"]["hidden_size"],
    )
    for array in (question_only, selected_answer):
        if (
            array.shape != expected
            or array.dtype != np.float32
            or not np.isfinite(array).all()
        ):
            raise ValueError(
                f"expected finite float32 activation arrays with shape {expected}"
            )
    payload = json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    directory.mkdir(parents=True, exist_ok=False)
    arrays = {
        "sample_ids": ids,
        "question_only": question_only,
        "selected_answer": selected_answer,
    }
    path = directory / "representations.npz"
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as reloaded:
        if any(
            not np.array_equal(reloaded[key], value) for key, value in arrays.items()
        ):
            raise RuntimeError("saved activation arrays do not match on reload")
    info = directory / "metadata.json"
    info.write_text(payload, encoding="utf-8")
    if json.loads(info.read_text(encoding="utf-8")) != metadata:
        raise RuntimeError("saved metadata does not match on reload")
