import json
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from fastembed.late_interaction.late_interaction_text_embedding import LateInteractionTextEmbedding


@pytest.fixture
def colbert(tmp_path):
    vocab = ["[PAD]", "[Q]", "[D]", "[UNK]", "[MASK]", "[CLS]", "[SEP]", "fast", "slow"]
    tokenizer = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(vocab)}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"model_max_length": 40, "pad_token": "[PAD]"}), encoding="utf-8"
    )
    (tmp_path / "special_tokens_map.json").write_text(
        json.dumps({"mask_token": "[MASK]", "pad_token": "[PAD]"}), encoding="utf-8"
    )
    # Tiny dynamic-shape ONNX graph: cast IDs and masks to float, then stack
    # them as two output channels. It tests values as well as dimensions.
    copyfile(
        Path(__file__).parent / "fixtures" / "colbert_query_fixture.onnx",
        tmp_path / "vespa_colbert.onnx",
    )
    return LateInteractionTextEmbedding(
        model_name="answerdotai/answerai-colbert-small-v1",
        cache_dir=str(tmp_path / "cache"),
        specific_model_path=str(tmp_path),
        local_files_only=True,
        cuda=False,
        threads=1,
    )


def test_batching_preserves_order_masks_and_lengths(colbert):
    queries = ["fast", "slow " * 60, "", "fast " * 60, "slow"]
    baseline = list(colbert.query_embed(iter(queries)))
    assert [len(row) for row in baseline] == [32, 40, 32, 40, 32]
    with patch.object(colbert.model, "_run_model", wraps=colbert.model._run_model) as run:
        actual = list(colbert.query_embed(iter(queries), batch_size=5))
    assert run.call_count == 2
    for single, batched in zip(baseline, actual, strict=True):
        np.testing.assert_array_equal(single, batched)


def test_batches_bound_consumption_and_respect_token_budget(colbert):
    consumed = []

    def source():
        for i in range(9):
            consumed.append(i)
            yield "fast"

    colbert.model._max_batch_tokens = 64
    with patch.object(colbert.model, "_run_model", wraps=colbert.model._run_model) as run:
        result = iter(colbert.query_embed(source(), batch_size=4))
        first = next(result)
        assert first.shape == (32, 2)
        assert len(consumed) == 4
        assert len(list(result)) == 8
    shapes = [c.kwargs["onnx_input"]["input_ids"].shape for c in run.call_args_list]
    assert shapes == [(2, 32)] * 4 + [(1, 32)]


def test_default_serial_and_empty_iterator(colbert):
    with patch.object(colbert.model, "_run_model", wraps=colbert.model._run_model) as run:
        assert len(list(colbert.query_embed(["fast", "slow"]))) == 2
        assert not list(colbert.query_embed(iter(()), batch_size=3))
        assert run.call_count == 2
    with pytest.raises(ValueError, match="batch_size"):
        list(colbert.query_embed(["fast"], batch_size=0))
