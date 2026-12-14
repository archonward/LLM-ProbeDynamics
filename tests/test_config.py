from pathlib import Path

import pytest

from probe_dynamics.config import load_config


def test_repository_config():
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "default.yaml")
    assert config.seed == 42
    assert config.device == "auto"
    assert config.model_id == "HuggingFaceTB/SmolLM2-135M-Instruct"
    assert config.model_revision == "12fd25f77366fa6b3b4b768ec3050bf629380bac"
    assert config.model_cache_dir == root / ".cache/huggingface/hub"
    assert config.model_dtype == "float32"
    assert config.max_new_tokens == 32
    assert config.local_files_only is False
    assert config.data_dir == root / "data"
    assert config.artifact_dir == root / "artifacts"
    assert config.log_dir == root / "logs"


def test_settings_with_relative_and_absolute_paths(tmp_path, monkeypatch):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_file = config_dir / "custom.yaml"
    scratch = tmp_path / "scratch" / "results"
    config_file.write_text(
        "seed: 7\ndevice: cpu\nmodel_id: example/model\n"
        "model_revision: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
        "model_cache_dir: ../weights\nmodel_dtype: bfloat16\n"
        "max_new_tokens: 8\nlocal_files_only: true\n"
        f"data_dir: ../input\nartifact_dir: '{scratch.as_posix()}'\n"
        "log_dir: run-logs\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    config = load_config(config_file)
    assert config.seed == 7
    assert config.device == "cpu"
    assert config.model_id == "example/model"
    assert config.data_dir == tmp_path / "input"
    assert config.artifact_dir == scratch
    assert config.log_dir == config_dir / "run-logs"
    assert config.model_cache_dir == tmp_path / "weights"
    assert config.model_dtype == "bfloat16"
    assert config.max_new_tokens == 8
    assert config.local_files_only is True
    assert not scratch.exists()


def test_omitted_settings_use_defaults(tmp_path):
    config_file = tmp_path / "partial.yaml"
    config_file.write_text("device: cuda\n", encoding="utf-8")
    config = load_config(config_file)
    assert config.device == "cuda"
    assert config.seed == 42
    assert config.data_dir == tmp_path / "data"


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("", "YAML mapping"),
        ("- item", "YAML mapping"),
        ("seed: [", "Invalid YAML"),
        ("seed: -1", "seed"),
        ("seed: 4294967296", "seed"),
        ("seed: true", "seed"),
        ("seed: '42'", "seed"),
        ("device: gpu", "device"),
        ("device: null", "device"),
        ("data_dir: []", "data_dir"),
        ("log_dir: ' '", "log_dir"),
        ("model_id: ''", "model_id"),
        ("model_id: example/model", "model_revision"),
        ("model_revision: main", "model_revision"),
        ("model_cache_dir: 12", "model_cache_dir"),
        ("model_dtype: int8", "model_dtype"),
        ("max_new_tokens: true", "max_new_tokens"),
        ("max_new_tokens: 0", "max_new_tokens"),
        ("local_files_only: 'true'", "local_files_only"),
        ("artifact_dirs: ./results", "Unknown configuration keys"),
    ],
)
def test_invalid_settings(tmp_path, contents, message):
    config_file = tmp_path / "invalid.yaml"
    config_file.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(config_file)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        load_config(tmp_path / "missing.yaml")
