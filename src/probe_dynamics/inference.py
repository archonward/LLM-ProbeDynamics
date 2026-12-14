"""Greedy chat generation and validated causal LM logits."""

from dataclasses import dataclass
from time import perf_counter

import torch
from transformers import PreTrainedTokenizerBase

from probe_dynamics.modeling import LoadedModel


@dataclass(frozen=True)
class Generation:
    text: str
    input_token_count: int
    output_token_count: int
    output_token_ids: list[int]
    inference_seconds: float


def render_chat(tokenizer: PreTrainedTokenizerBase, prompt: str) -> str:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def encode_chat(loaded: LoadedModel, prompt: str) -> dict[str, torch.Tensor]:
    rendered = render_chat(loaded.tokenizer, prompt)
    return loaded.tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(
        loaded.device
    )


@torch.inference_mode()
def generate(loaded: LoadedModel, prompt: str, max_new_tokens: int = 32) -> Generation:
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    inputs = encode_chat(loaded, prompt)
    input_count = inputs["input_ids"].shape[1]
    start = perf_counter()
    sequences = loaded.model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        return_dict_in_generate=False,
    )
    new_ids = sequences[0, input_count:].tolist()
    elapsed = perf_counter() - start
    return Generation(
        loaded.tokenizer.decode(new_ids, skip_special_tokens=True),
        input_count,
        len(new_ids),
        new_ids,
        elapsed,
    )


@torch.inference_mode()
def forward_logits(
    loaded: LoadedModel, inputs: dict[str, torch.Tensor], *, last_only: bool = False
) -> torch.Tensor:
    """Return finite logits in [batch, positions, vocabulary] order."""
    shape = inputs["input_ids"].shape
    if len(shape) != 2 or not all(shape):
        raise ValueError("input_ids must be a non-empty [batch, tokens] tensor")
    logits = loaded.model(
        **inputs,
        use_cache=False,
        logits_to_keep=int(last_only),
    ).logits
    expected_shape = (
        shape[0],
        1 if last_only else shape[1],
        loaded.model.config.vocab_size,
    )
    if logits.shape != expected_shape:
        raise ValueError(
            f"Expected logits shape {expected_shape}, received {tuple(logits.shape)}"
        )
    if not torch.isfinite(logits).all().item():
        raise ValueError("Forward pass returned non-finite logits")
    return logits
