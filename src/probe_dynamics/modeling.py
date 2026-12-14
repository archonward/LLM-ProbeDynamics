"""Load a pinned causal language model and its matching tokenizer."""

from dataclasses import dataclass

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from probe_dynamics.config import Config
from probe_dynamics.environment import select_device


@dataclass(frozen=True)
class LoadedModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: torch.device
    model_id: str
    revision: str

    def metadata(self) -> dict[str, object]:
        config = self.model.config
        return {
            "model_id": self.model_id,
            "model_revision": self.revision,
            "tokenizer_revision": self.revision,
            "architecture": type(self.model).__name__,
            "parameter_count": sum(
                parameter.numel() for parameter in self.model.parameters()
            ),
            "transformer_layers": config.num_hidden_layers,
            "hidden_size": config.hidden_size,
            "vocab_size": config.vocab_size,
            "device": str(self.device),
            "dtype": str(next(self.model.parameters()).dtype),
        }


def load_model(config: Config) -> LoadedModel:
    device = select_device(config.device)
    options = {
        "revision": config.model_revision,
        "cache_dir": config.model_cache_dir,
        "local_files_only": config.local_files_only,
        "trust_remote_code": False,
        "token": False,
    }
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.model_id, **options)
        model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            **options,
            dtype=getattr(torch, config.model_dtype),
            use_safetensors=True,
        )
        model.to(device).eval()
    except (OSError, ValueError, RuntimeError) as exc:
        mode = (
            "offline cache only" if config.local_files_only else "Hub and local cache"
        )
        raise RuntimeError(
            f"Could not load {config.model_id}@{config.model_revision} on {device} "
            f"using {mode} ({config.model_cache_dir}): {exc}"
        ) from exc
    if not tokenizer.chat_template:
        raise ValueError(
            f"{config.model_id}@{config.model_revision} has no chat template"
        )
    return LoadedModel(model, tokenizer, device, config.model_id, config.model_revision)
