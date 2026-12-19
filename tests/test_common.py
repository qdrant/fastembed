import importlib
import json
import pkgutil
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from tokenizers import Tokenizer

import fastembed
from fastembed import (
    ImageEmbedding,
    LateInteractionMultimodalEmbedding,
    LateInteractionTextEmbedding,
    SparseTextEmbedding,
    TextEmbedding,
    list_supported_models,
)
from fastembed.common._tokenizers_compat import wrap_tokenizer
from fastembed.common.coreml import CoreMLRunner
from fastembed.common.model_management import ModelManagement
from fastembed.common.onnx_model import OnnxModel
from fastembed.common.utils import (
    TokenBatch,
    iter_batch,
    iter_length_sorted_windows,
    last_token_pooling,
    mean_pooling,
    normalize,
)


def test_text_list_supported_models():
    for model_type in [
        TextEmbedding,
        SparseTextEmbedding,
        ImageEmbedding,
        LateInteractionMultimodalEmbedding,
        LateInteractionTextEmbedding,
    ]:
        supported_models = model_type.list_supported_models()
        assert isinstance(supported_models, list)
        description = supported_models[0]
        assert isinstance(description, dict)

        assert description.get("model")
        if model_type != SparseTextEmbedding:
            assert description.get("dim")
        assert description.get("license")
        assert description.get("size_in_GB")
        assert description.get("model_file")
        assert description.get("sources")
        assert "hf" in description["sources"] or "url" in description["sources"]


def test_list_supported_models_covers_every_model_class():
    for module in pkgutil.walk_packages(fastembed.__path__, "fastembed."):
        importlib.import_module(module.name)

    def subclasses(cls):
        for subclass in cls.__subclasses__():
            yield subclass
            yield from subclasses(subclass)

    model_classes = {
        cls.__name__
        for cls in subclasses(ModelManagement)
        if any(name.endswith("_REGISTRY") for name in vars(cls))
    }
    all_models = list_supported_models()
    assert set(all_models) == model_classes
    assert all(all_models.values())


def test_last_token_pooling():
    token_embeddings = np.array(
        [
            [[1.0, 1.0], [2.0, 2.0], [9.0, 9.0], [9.0, 9.0]],  # 2 real tokens, then padding
            [[3.0, 3.0], [4.0, 4.0], [5.0, 5.0], [6.0, 6.0]],  # no padding
        ]
    )
    attention_mask = np.array([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=np.int64)

    pooled = last_token_pooling(token_embeddings, attention_mask)

    assert np.allclose(pooled, [[2.0, 2.0], [6.0, 6.0]])


def test_last_token_pooling_with_left_padding():
    token_embeddings = np.array(
        [
            [[9.0, 9.0], [9.0, 9.0], [1.0, 1.0], [2.0, 2.0]],  # padding, then 2 real tokens
            [[3.0, 3.0], [4.0, 4.0], [5.0, 5.0], [6.0, 6.0]],  # no padding
        ]
    )
    attention_mask = np.array([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=np.int64)

    pooled = last_token_pooling(token_embeddings, attention_mask)

    assert np.allclose(pooled, [[2.0, 2.0], [6.0, 6.0]])


def test_mean_pooling():
    # 2 real tokens, then padding
    token_embeddings = np.array([[[1.0, 2.0], [3.0, 4.0], [9.0, 9.0]]], dtype=np.float32)
    attention_mask = np.array([[1, 1, 0]], dtype=np.int64)
    # the sum over 8192 tokens of 10.0 exceeds the float16 max of 65504
    long_sequence = np.full((1, 8192, 2), 10.0, dtype=np.float16)

    pooled = mean_pooling(token_embeddings, attention_mask)
    pooled_long_sequence = mean_pooling(long_sequence, np.ones((1, 8192), dtype=np.int64))

    assert pooled.dtype == pooled_long_sequence.dtype == np.float64
    assert np.array_equal(pooled, [[2.0, 3.0]])
    assert np.array_equal(pooled_long_sequence, [[10.0, 10.0]])


def test_normalize_does_not_overflow_float16():
    # the sum of squares, 1024 * 10.0**2, exceeds the float16 max of 65504
    embeddings = np.full((1, 1024), 10.0, dtype=np.float16)

    normalized = normalize(embeddings)

    assert normalized.dtype == np.float16
    assert np.array_equal(normalized, np.full((1, 1024), 1 / 32))


def test_iter_batch_accepts_positive_size():
    assert list(iter_batch([1, 2, 3, 4, 5], 3)) == [[1, 2, 3], [4, 5]]


def test_iter_batch_rejects_non_positive_size():
    with pytest.raises(ValueError, match="batch_size must be >= 1, got 0"):
        iter_batch([1, 2, 3], 0)

    with pytest.raises(ValueError, match="batch_size must be >= 1, got -1"):
        iter_batch([1, 2, 3], -1)


def test_length_sorted_windows_count_each_window_in_one_call():
    texts = ["a", "bbb", "cc", "dddd", "eeeee", "f", "gg"]
    calls = []

    def token_counts(window: list[str]) -> list[int]:
        calls.append(window)
        return [len(text) for text in window]

    windows = list(iter_length_sorted_windows(texts, 2, token_counts, window_batches=2))

    assert calls == [texts[:4], texts[4:]]
    assert windows == [
        [([3, 1], ["dddd", "bbb"]), ([2, 0], ["cc", "a"])],
        [([4, 6], ["eeeee", "gg"]), ([5], ["f"])],
    ]


def test_length_sorted_windows_keep_chunks_whole():
    lengths = [600] * 3 + [512] * 5 + [100] * 40 + [20] * 70
    windows = iter_length_sorted_windows(
        lengths, 64, lambda window: window, max_batch_tokens=2048, chunks=(16, 512)
    )
    assert [len(indices) for window in windows for indices, _ in window] == [3, 16, 16, 16, 64, 3]


@pytest.mark.parametrize("length", [None, 13])
@pytest.mark.parametrize("direction", ["right", "left"])
def test_token_batch_pads_like_the_tokenizer(direction: str, length: int | None) -> None:
    words = ["the", "a", "quick", "brown", "fox", "jumps", "over", "lazy", "dog"]
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    vocab.update({word: i + 4 for i, word in enumerate(words)})

    def piece(kind: str, name: str, type_id: int = 0) -> dict[str, Any]:
        return {kind: {"id": name, "type_id": type_id}}

    # built from tokenizer.json, which both tokenizers 0.x and 1.x load: their APIs for
    # templates differ
    special, seq = "SpecialToken", "Sequence"
    cls, sep = piece(special, "[CLS]"), piece(special, "[SEP]")
    tokenizer_json = {
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"},
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [cls, piece(seq, "A"), sep],
            "pair": [cls, piece(seq, "A"), sep, piece(seq, "B", 1), piece(special, "[SEP]", 1)],
            "special_tokens": {
                name: {"id": name, "ids": [vocab[name]], "tokens": [name]}
                for name in ("[CLS]", "[SEP]")
            },
        },
    }
    tokenizer = wrap_tokenizer(Tokenizer.from_str(json.dumps(tokenizer_json)))
    tokenizer.enable_padding(
        direction=direction,
        pad_id=0,
        pad_token="[PAD]",
        pad_type_id=1,
        pad_to_multiple_of=4,
        length=length,
    )
    texts = ["the quick brown fox jumps over the lazy dog", "", "a dog", "a fox over the dog"]
    pairs = [("the fox", text) for text in texts]

    for items, type_ids in ((texts, False), (pairs, True)):
        encoded = OnnxModel._encode_window(tokenizer, items, type_ids=type_ids, batch_size=3)
        batch = [3, 1, 2]
        input_ids, attention_mask, token_type_ids = TokenBatch.from_encoded(
            [encoded[i] for i in batch], tokenizer.padding
        ).pad()
        expected = tokenizer.encode_batch([items[i] for i in batch])

        assert np.array_equal(input_ids, [e.ids for e in expected])
        assert np.array_equal(attention_mask, [e.attention_mask for e in expected])
        if type_ids:
            assert np.array_equal(token_type_ids, [e.type_ids for e in expected])
        else:
            assert token_type_ids is None


@pytest.mark.parametrize("rows", [1, 4])
def test_coreml_runner_handles_empty_token_sequences(tmp_path, rows: int) -> None:
    cpu_calls: list[dict[str, np.ndarray]] = []

    def cpu_run(output_names, feed):
        cpu_calls.append(feed)
        return [np.zeros((feed["input_ids"].shape[0], 0, 4), dtype=np.float32)]

    fake_session = SimpleNamespace(
        get_inputs=lambda: [
            SimpleNamespace(name="input_ids", shape=["batch", "seq"], type="tensor(int64)"),
            SimpleNamespace(name="attention_mask", shape=["batch", "seq"], type="tensor(int64)"),
        ],
        run=cpu_run,
    )
    runner = CoreMLRunner(
        model_path=tmp_path / "model.onnx",
        cache_dir=tmp_path / "cache",
        cpu_session=fake_session,
        options={},
        lengths=(64,),
        cpu_max_tokens=2048,
        cpu_run=cpu_run,
    )
    chunk = {
        "input_ids": np.empty((rows, 0), dtype=np.int64),
        "attention_mask": np.empty((rows, 0), dtype=np.int64),
    }

    outputs = runner.run(chunk)

    assert len(cpu_calls) == 1
    assert outputs[0].shape == (rows, 0, 4)
