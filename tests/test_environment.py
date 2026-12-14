import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from probe_dynamics.environment import get_environment, select_device

ROOT = Path(__file__).resolve().parents[1]


def test_cpu_selection_and_diagnostics(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", None)
    count = Mock(side_effect=AssertionError("GPU enumeration on a CPU-only host"))
    monkeypatch.setattr(torch.cuda, "device_count", count)

    assert select_device() == torch.device("cpu")
    assert select_device("cpu") == torch.device("cpu")
    with pytest.raises(RuntimeError, match="CUDA was requested.*PyTorch cannot access"):
        select_device("cuda")

    report = get_environment()
    assert report["python_version"] == platform.python_version()
    assert report["operating_system"] == platform.platform()
    assert report["pytorch_version"] == torch.__version__
    assert report["transformers_version"] == version("transformers")
    assert report["cuda_available"] is False
    assert report["cuda_version"] is None
    assert report["gpu_count"] == 0
    assert report["gpu_names"] == []
    assert report["selected_device"] == "cpu"
    assert report["dependencies"]["scikit-learn"] == version("scikit-learn")
    count.assert_not_called()


def test_cuda_device_selection_and_reporting(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda index: f"Test GPU {index}"
    )
    monkeypatch.setattr(torch.version, "cuda", "test-runtime")

    assert select_device("auto") == torch.device("cuda")
    assert select_device("cuda") == torch.device("cuda")
    assert select_device("cpu") == torch.device("cpu")
    report = get_environment("cpu")
    assert report["selected_device"] == "cpu"
    assert report["cuda_available"] is True
    assert report["cuda_version"] == "test-runtime"
    assert report["gpu_count"] == 2
    assert report["gpu_names"] == ["Test GPU 0", "Test GPU 1"]


def test_diagnostics_command(tmp_path):
    config = tmp_path / "cpu.yaml"
    config.write_text("device: cpu\n", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "check_environment.py"),
            "--config",
            str(config),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["selected_device"] == "cpu"
