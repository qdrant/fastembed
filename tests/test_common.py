import importlib
import pkgutil

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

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


@pytest.mark.parametrize("length", [None, 13])
@pytest.mark.parametrize("direction", ["right", "left"])
def test_token_batch_pads_like_the_tokenizer(direction: str, length: int | None) -> None:
    words = ["the", "a", "quick", "brown", "fox", "jumps", "over", "lazy", "dog"]
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    vocab.update({word: i + 4 for i, word in enumerate(words)})
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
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


def test_accelerate_runner_matches_session(tmp_path) -> None:
    onnx = pytest.importorskip("onnx")
    import onnxruntime as ort
    from onnx import TensorProto, external_data_helper, helper, numpy_helper

    from fastembed.common.accelerate import (
        AccelerateRunner,
        model_skeleton,
        shared_weights_options,
    )

    rng = np.random.default_rng(0)
    weights = {
        name: rng.standard_normal(shape, dtype=np.float32)
        for name, shape in (
            ("emb", (512, 128)),
            ("wa", (128, 256)),
            ("wb", (128, 256)),
            ("w2", (256, 128)),
        )
    }
    nodes = [
        helper.make_node("Gather", ["emb", "input_ids"], ["x"]),
        helper.make_node("MatMul", ["x", "wa"], ["a"]),
        helper.make_node("MatMul", ["x", "wb"], ["b"]),
        helper.make_node("Add", ["a", "b"], ["ab"]),
        helper.make_node("Relu", ["ab"], ["h"]),
        helper.make_node("MatMul", ["h", "w2"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [None, None])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, None, 128])],
        [numpy_helper.from_array(value, name) for name, value in weights.items()],
    )
    # laid out like the Hugging Face cache, where the model and data files link to blobs elsewhere
    model = helper.make_model(graph)
    external_data_helper.set_external_data(model.graph.initializer[-1], "model.onnx_data")
    (tmp_path / "blobs").mkdir()
    (tmp_path / "snapshot").mkdir()
    onnx.save(model, tmp_path / "blobs" / "abc")
    (tmp_path / "blobs" / "model.onnx_data").rename(tmp_path / "blobs" / "def")
    for name, blob in (("model.onnx", "abc"), ("model.onnx_data", "def")):
        (tmp_path / "snapshot" / name).symlink_to(tmp_path / "blobs" / blob)
    model_path = tmp_path / "snapshot" / "model.onnx"

    feed = {"input_ids": rng.integers(0, 512, (4, 16))}
    expected = ort.InferenceSession(str(model_path)).run(None, feed)[0]
    skeleton = model_skeleton(model_path)
    assert len(skeleton) < 4096
    options = ort.SessionOptions()
    shared_weights_options(options, model_path)
    assert np.array_equal(ort.InferenceSession(skeleton, options).run(None, feed)[0], expected)

    runner = AccelerateRunner(skeleton, model_path, ort.SessionOptions)
    assert [kind for kind, _ in runner._steps] == ["ort", "gemm", "gemm", "ort", "gemm"]
    assert np.allclose(runner.run(None, feed, shrink=True)[0], expected, atol=1e-3)
