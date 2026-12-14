from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from probe_dynamics.config import Config
from probe_dynamics.modeling import load_model


def test_loads_both_at_pinned_revision_and_enables_eval(monkeypatch, tmp_path):
    config = Config(device="cpu", model_cache_dir=tmp_path, local_files_only=True)
    tokenizer = Mock(chat_template="template")
    model = Mock()
    model.to.return_value = model
    load_tokenizer = Mock(return_value=tokenizer)
    load_network = Mock(return_value=model)
    monkeypatch.setattr(
        "probe_dynamics.modeling.AutoTokenizer.from_pretrained", load_tokenizer
    )
    monkeypatch.setattr(
        "probe_dynamics.modeling.AutoModelForCausalLM.from_pretrained", load_network
    )

    loaded = load_model(config)

    options = {
        "revision": config.model_revision,
        "cache_dir": tmp_path,
        "local_files_only": True,
        "trust_remote_code": False,
        "token": False,
    }
    load_tokenizer.assert_called_once_with(config.model_id, **options)
    load_network.assert_called_once_with(
        config.model_id, **options, dtype=torch.float32, use_safetensors=True
    )
    assert loaded.tokenizer is tokenizer
    assert loaded.revision == config.model_revision
    model.to.assert_called_once_with(torch.device("cpu"))
    model.eval.assert_called_once_with()


def test_offline_cache_miss_has_context(monkeypatch):
    fail = Mock(side_effect=OSError("missing tokenizer files"))
    monkeypatch.setattr("probe_dynamics.modeling.AutoTokenizer.from_pretrained", fail)
    config = replace(Config(), device="cpu", local_files_only=True)
    with pytest.raises(
        RuntimeError, match="SmolLM2.*offline cache only.*missing tokenizer"
    ):
        load_model(config)
