"""Inspect installed libraries and select a PyTorch device."""

import platform
from importlib.metadata import PackageNotFoundError, version

import torch

from probe_dynamics.config import Device

DEPENDENCIES = (
    "transformers",
    "datasets",
    "huggingface-hub",
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "pyyaml",
)


def select_device(device: Device = "auto") -> torch.device:
    """Choose a CPU or CUDA device, honoring any explicit request."""
    if device == "cpu":
        return torch.device("cpu")
    if device not in ("auto", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if device == "cuda":
        raise RuntimeError(
            "CUDA was requested but PyTorch cannot access it. "
            "Check the PyTorch build, NVIDIA driver and GPU visibility, "
            "or select 'cpu' or 'auto'."
        )
    return torch.device("cpu")


def get_environment(device: Device = "auto") -> dict[str, object]:
    """Return diagnostics without loading a model or dataset."""
    selected_device = select_device(device)
    cuda_available = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if cuda_available else 0

    dependencies = {}
    for name in DEPENDENCIES:
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None

    return {
        "python_version": platform.python_version(),
        "operating_system": platform.platform(),
        "pytorch_version": str(torch.__version__),
        "transformers_version": dependencies["transformers"],
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "gpu_count": gpu_count,
        "gpu_names": [torch.cuda.get_device_name(index) for index in range(gpu_count)],
        "selected_device": str(selected_device),
        "dependencies": dependencies,
    }
