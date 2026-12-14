"""Set the global random number generators used by the research code."""

import random

import numpy as np
import torch

from probe_dynamics.config import validate_seed


def set_seed(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch and set PyTorch's deterministic mode."""
    validate_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
