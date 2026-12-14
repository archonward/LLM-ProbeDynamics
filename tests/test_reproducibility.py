import random
from unittest.mock import Mock

import numpy as np
import torch

from probe_dynamics.reproducibility import set_seed


def test_repeatable_cpu_random_streams(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    seed_cuda = Mock()
    monkeypatch.setattr(torch.cuda, "manual_seed_all", seed_cuda)

    set_seed(42)
    python_values = [random.random() for _ in range(4)]
    numpy_values = np.random.random(4)
    torch_values = torch.rand(4, device="cpu")

    set_seed(42)
    assert [random.random() for _ in range(4)] == python_values
    np.testing.assert_array_equal(np.random.random(4), numpy_values)
    assert torch.equal(torch.rand(4, device="cpu"), torch_values)

    set_seed(7)
    assert [random.random() for _ in range(4)] != python_values
    assert not np.array_equal(np.random.random(4), numpy_values)
    assert not torch.equal(torch.rand(4, device="cpu"), torch_values)
    seed_cuda.assert_not_called()


def test_cuda_seeding_and_deterministic_mode(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    seed_cuda = Mock()
    monkeypatch.setattr(torch.cuda, "manual_seed_all", seed_cuda)
    previous_mode = torch.get_deterministic_debug_mode()

    try:
        set_seed(7, deterministic=True)
        seed_cuda.assert_called_once_with(7)
        assert torch.are_deterministic_algorithms_enabled()

        set_seed(7)
        assert not torch.are_deterministic_algorithms_enabled()
    finally:
        torch.set_deterministic_debug_mode(previous_mode)
