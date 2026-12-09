import importlib
import pkgutil

import numpy as np
import pytest

import fastembed
from fastembed import (
    ImageEmbedding,
    LateInteractionMultimodalEmbedding,
    LateInteractionTextEmbedding,
    SparseTextEmbedding,
    TextEmbedding,
    list_supported_models,
)
from fastembed.common.model_management import ModelManagement
from fastembed.common.utils import (
    first_token_pooling,
    iter_batch,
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


def test_first_token_pooling_with_fully_masked_sequences():
    # pad embedding, real token at index 0, and a left-padded real token
    token_embeddings = np.array(
        [
            [[9.0, 8.0], [7.0, 6.0]],
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ],
        dtype=np.float32,
    )
    attention_mask = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.int64)

    pooled = first_token_pooling(token_embeddings, attention_mask)

    assert pooled.dtype == token_embeddings.dtype
    assert np.array_equal(pooled, [[0.0, 0.0], [1.0, 2.0], [7.0, 8.0]])


def test_first_token_pooling_with_zero_length_sequences():
    token_embeddings = np.empty((2, 0, 3), dtype=np.float32)
    attention_mask = np.empty((2, 0), dtype=np.int64)

    pooled = first_token_pooling(token_embeddings, attention_mask)
    pooled_without_mask = first_token_pooling(token_embeddings, None)

    assert pooled.dtype == pooled_without_mask.dtype == token_embeddings.dtype
    assert np.array_equal(pooled, np.zeros((2, 3), dtype=np.float32))
    assert np.array_equal(pooled_without_mask, np.zeros((2, 3), dtype=np.float32))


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
