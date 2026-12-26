import json
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from fastembed.late_interaction.late_interaction_text_embedding import LateInteractionTextEmbedding


def load_fixture(tmp_path, model_name, model_file):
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
        tmp_path / model_file,
    )
    return LateInteractionTextEmbedding(
        model_name=model_name,
        cache_dir=str(tmp_path / "cache"),
        specific_model_path=str(tmp_path),
        local_files_only=True,
        cuda=False,
        threads=1,
    )


@pytest.fixture
def colbert(tmp_path):
    return load_fixture(tmp_path, "answerdotai/answerai-colbert-small-v1", "vespa_colbert.onnx")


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


def test_first_results_do_not_drain_a_later_chunk(colbert):
    queries = ["fast", "slow " * 60, "slow", ""]
    baseline = list(colbert.query_embed(queries))
    colbert.model._max_batch_tokens = 63
    with patch.object(colbert.model, "_run_model", wraps=colbert.model._run_model) as run:
        results = iter(colbert.query_embed(queries, batch_size=4))
        np.testing.assert_array_equal(next(results), baseline[0])
        np.testing.assert_array_equal(next(results), baseline[1])
        assert run.call_count == 2
        for actual, expected in zip(results, baseline[2:], strict=True):
            np.testing.assert_array_equal(actual, expected)
    assert run.call_count == 4


def test_lateon_budget_includes_the_inserted_query_marker(tmp_path):
    lateon = load_fixture(tmp_path, "lightonai/LateOn", "model.onnx")
    queries = ["fast", "slow"]
    baseline = list(lateon.query_embed(queries))
    lateon.model._max_batch_tokens = 2
    with patch.object(lateon.model, "_run_model", wraps=lateon.model._run_model) as run:
        actual = list(lateon.query_embed(queries, batch_size=2))
    shapes = [call.kwargs["onnx_input"]["input_ids"].shape for call in run.call_args_list]
    assert shapes == [(1, 2), (1, 2)]
    for single, batched in zip(baseline, actual, strict=True):
        np.testing.assert_array_equal(single, batched)


@pytest.mark.parametrize("method", ["tokenize", "onnx_embed"])
def test_instance_hook_preserves_serial_behavior(colbert, monkeypatch, method):
    queries = ["fast", "slow", "fast slow"]
    model = colbert.model
    original = getattr(model, method)
    seen = []

    def with_prefix(texts, **kwargs):
        seen.append(list(texts))
        return original(["slow " + text for text in texts], **kwargs)

    ordinary = list(colbert.query_embed(queries))
    monkeypatch.setattr(model, method, with_prefix)
    baseline = list(colbert.query_embed(queries))
    assert any(not np.array_equal(a, b) for a, b in zip(ordinary, baseline, strict=True))
    seen.clear()
    actual = list(colbert.query_embed(queries, batch_size=3))
    assert seen == [[text] for text in queries]
    for single, batched in zip(baseline, actual, strict=True):
        np.testing.assert_array_equal(single, batched)


def test_query_tokenizer_without_padding_stays_serial(colbert):
    colbert.model.query_tokenizer.no_padding()
    queries = ["fast", "slow", "fast slow"]
    baseline = list(colbert.query_embed(queries))
    assert len({len(row) for row in baseline}) > 1
    with patch.object(colbert.model, "_run_model", wraps=colbert.model._run_model) as run:
        actual = list(colbert.query_embed(queries, batch_size=3))
    assert run.call_count == len(queries)
    for single, batched in zip(baseline, actual, strict=True):
        np.testing.assert_array_equal(single, batched)
