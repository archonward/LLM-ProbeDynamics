"""Load and validate a research configuration from YAML."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

Device = Literal["auto", "cpu", "cuda"]


@dataclass(frozen=True)
class Config:
    seed: int = 42
    device: Device = "auto"
    data_dir: Path = Path("data")
    artifact_dir: Path = Path("artifacts")
    log_dir: Path = Path("logs")
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"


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
    unknown = values.keys() - Config.__dataclass_fields__.keys()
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

    directories = {}
    for field in ("data_dir", "artifact_dir", "log_dir"):
        value = values.get(field, str(getattr(Config, field)))
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise ValueError(f"{field} must be a non-empty filesystem path")
        directories[field] = (path.parent / Path(value).expanduser()).resolve()

    return Config(seed=seed, device=device, model_id=model_id, **directories)
