from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import onnxruntime as ort
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from fastembed import TextEmbedding
from fastembed.common.model_management import ModelManagement


@pytest.fixture
def coreml_embedding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[TextEmbedding, Mock]:
    tokenizer = Tokenizer(WordLevel({"[PAD]": 0, "text": 1}))
    tokenizer.enable_padding(pad_token="[PAD]", pad_id=0)
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text('{"model_max_length": 32}', encoding="utf-8")
    monkeypatch.setattr(ModelManagement, "download_model", Mock(return_value=tmp_path))

    coreml_provider = "CoreMLExecutionProvider"
    cpu_provider = "CPUExecutionProvider"
    monkeypatch.setattr(ort, "get_available_providers", lambda: [coreml_provider, cpu_provider])
    cpu_session = Mock()
    cpu_session.get_inputs.return_value = [
        SimpleNamespace(name=name, shape=["batch", "sequence"], type="tensor(int64)")
        for name in ("input_ids", "attention_mask")
    ]
    cpu_session.run.side_effect = AssertionError("The batch should run on CoreML")
    coreml_session = Mock()
    coreml_session.run.return_value = [np.ones((16, 2), dtype=np.float32)]
    monkeypatch.setattr(ort, "InferenceSession", Mock(side_effect=[cpu_session, coreml_session]))

    # Disable the on-disk CoreML cache so the mocked session also works outside macOS.
    cache_path = tmp_path / "tokenizer.json" / "coreml"
    embedding = TextEmbedding(
        "BAAI/bge-large-en-v1.5",
        cache_dir=str(tmp_path),
        providers=[(coreml_provider, {"ModelCacheDirectory": str(cache_path)})],
        coreml_lengths=[8],
        lazy_load=True,
    )
    return embedding, coreml_session.run


@pytest.mark.parametrize("first_call", ["warmup", "embed"])
def test_coreml_warmup_retries_failed_first_run(
    coreml_embedding: tuple[TextEmbedding, Mock], first_call: str
) -> None:
    embedding, run = coreml_embedding
    run.side_effect = RuntimeError("CoreML first run failed")
    with pytest.raises(RuntimeError, match="CoreML first run failed"):
        if first_call == "warmup":
            embedding.warmup()
        else:
            list(embedding.embed(["text"] * 4))

    run.side_effect = None
    embedding.warmup()
    assert run.call_count == 2
    embedding.warmup()
    assert run.call_count == 2


def test_coreml_warmup_skips_a_shape_that_already_ran(
    coreml_embedding: tuple[TextEmbedding, Mock],
) -> None:
    embedding, run = coreml_embedding
    assert len(list(embedding.embed(["text"] * 4))) == 4
    run.assert_called_once()
    embedding.warmup()
    run.assert_called_once()
