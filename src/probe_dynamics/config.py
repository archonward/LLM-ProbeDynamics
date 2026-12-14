"""Load and validate a research configuration from YAML."""

import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal

import yaml

Device = Literal["auto", "cpu", "cuda"]
ModelDtype = Literal["float32", "float16", "bfloat16"]


@dataclass(frozen=True)
class Config:
    seed: int = 42
    device: Device = "auto"
    data_dir: Path = Path("data")
    artifact_dir: Path = Path("artifacts")
    log_dir: Path = Path("logs")
    model_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    model_revision: str = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
    model_cache_dir: Path = Path(".cache/huggingface/hub")
    model_dtype: ModelDtype = "float32"
    max_new_tokens: int = 32
    local_files_only: bool = False


def validate_seed(seed: int) -> None:
    """Require a seed in the range accepted by NumPy's global RNG."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 4294967295")


def load_config(path: str | Path) -> Config:
    """Load settings, resolving relative directories from the YAML file's directory."""
    path = Path(path).expanduser()
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc

    if not isinstance(values, dict):
        raise ValueError(f"Configuration in {path} must be a YAML mapping")
    unknown = values.keys() - {field.name for field in fields(Config)}
    if unknown:
        raise ValueError(
            f"Unknown configuration keys in {path}: {sorted(map(str, unknown))}"
        )

    seed = values.get("seed", Config.seed)
    validate_seed(seed)
    device = values.get("device", Config.device)
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")

    model_id = values.get("model_id", Config.model_id)
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")

    default_revision = Config.model_revision if model_id == Config.model_id else None
    revision = values.get("model_revision", default_revision)
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("model_revision must be a full 40-character Git commit hash")
    dtype = values.get("model_dtype", Config.model_dtype)
    if dtype not in ("float32", "float16", "bfloat16"):
        raise ValueError("model_dtype must be float32, float16 or bfloat16")
    max_new_tokens = values.get("max_new_tokens", Config.max_new_tokens)
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    local_files_only = values.get("local_files_only", Config.local_files_only)
    if type(local_files_only) is not bool:
        raise ValueError("local_files_only must be a YAML boolean")

    directories = {}
    for field in ("data_dir", "artifact_dir", "log_dir", "model_cache_dir"):
        value = values.get(field, str(getattr(Config, field)))
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise ValueError(f"{field} must be a non-empty filesystem path")
        directories[field] = (path.parent / Path(value).expanduser()).resolve()

    return Config(
        seed=seed,
        device=device,
        model_id=model_id,
        model_revision=revision,
        model_dtype=dtype,
        max_new_tokens=max_new_tokens,
        local_files_only=local_files_only,
        **directories,
    )
