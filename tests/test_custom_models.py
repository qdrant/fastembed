import itertools
import os
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from fastembed.common.model_description import (
    BaseModelDescription,
    DenseModelDescription,
    ModelSource,
    PoolingType,
)
from fastembed.common.onnx_model import OnnxOutputContext
from fastembed.common.utils import last_token_pooling, mean_pooling, normalize
from fastembed.rerank.cross_encoder import TextCrossEncoder
from fastembed.rerank.cross_encoder.custom_text_cross_encoder import CustomTextCrossEncoder
from fastembed.text.custom_text_embedding import CustomTextEmbedding, PostprocessingConfig
from fastembed.text.text_embedding import TextEmbedding
from tests.utils import delete_model_cache


@pytest.fixture(autouse=True)
def restore_custom_models_fixture():
    CustomTextEmbedding.SUPPORTED_MODELS = []
    CustomTextEmbedding.POSTPROCESSING_MAPPING = {}
    CustomTextCrossEncoder.SUPPORTED_MODELS = []
    yield
    CustomTextEmbedding.SUPPORTED_MODELS = []
    CustomTextEmbedding.POSTPROCESSING_MAPPING = {}
    CustomTextCrossEncoder.SUPPORTED_MODELS = []


@pytest.fixture
def mixed_integer_onnx_model(tmp_path: Path) -> Path:
    # The graph sums the token IDs, attention mask, and segment IDs as floats.
    # It expects int32 token/segment IDs and an int64 attention mask.
    copyfile(Path(__file__).with_name("misc") / "text_input_types.onnx", tmp_path / "model.onnx")
    tokenizer = Tokenizer(
        WordLevel({"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        '{"model_max_length": 16, "pad_token": "[PAD]"}', encoding="utf-8"
    )
    return tmp_path


@pytest.fixture
def mixed_integer_text_embedding(mixed_integer_onnx_model: Path) -> TextEmbedding:
    name = "local/text-input-types"
    TextEmbedding.add_custom_model(
        name,
        pooling=PoolingType.DISABLED,
        normalization=False,
        sources=ModelSource(hf=name),
        dim=2,
        model_file="model.onnx",
    )
    return TextEmbedding(
        name,
        cache_dir=str(mixed_integer_onnx_model),
        specific_model_path=str(mixed_integer_onnx_model),
        cuda=False,
    )


def test_custom_text_embedding_onnx_input_types(
    mixed_integer_text_embedding: TextEmbedding,
) -> None:
    np.testing.assert_array_equal(
        list(mixed_integer_text_embedding.embed("hello world")), [[3.0, 4.0]]
    )


def test_custom_text_embedding_accepts_int32_limits(
    mixed_integer_text_embedding: TextEmbedding, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoded = SimpleNamespace(ids=[-(2**31), 2**31 - 1], attention_mask=[0, 0])
    tokenizer = SimpleNamespace(encode_batch=lambda _documents: [encoded])
    monkeypatch.setattr(mixed_integer_text_embedding.model, "tokenizer", tokenizer)

    embeddings = list(mixed_integer_text_embedding.embed("boundary token IDs"))
    expected = np.array([[-(2**31), 2**31 - 1]], dtype=np.float32)
    np.testing.assert_array_equal(embeddings, expected)


@pytest.mark.parametrize("token_id", [-(2**31) - 1, 2**31])
def test_custom_text_embedding_rejects_int32_overflow(
    mixed_integer_text_embedding: TextEmbedding, monkeypatch: pytest.MonkeyPatch, token_id: int
) -> None:
    encoded = SimpleNamespace(ids=[token_id], attention_mask=[0])
    tokenizer = SimpleNamespace(encode_batch=lambda _documents: [encoded])
    monkeypatch.setattr(mixed_integer_text_embedding.model, "tokenizer", tokenizer)

    with pytest.raises(
        ValueError, match="ONNX input 'input_ids' contains values outside the int32 range"
    ):
        list(mixed_integer_text_embedding.embed("out-of-range token ID"))


def test_custom_cross_encoder_onnx_input_types(mixed_integer_onnx_model: Path) -> None:
    name = "local/cross-encoder-input-types"
    TextCrossEncoder.add_custom_model(name, sources=ModelSource(hf=name), model_file="model.onnx")
    model = TextCrossEncoder(
        name,
        cache_dir=str(mixed_integer_onnx_model),
        specific_model_path=str(mixed_integer_onnx_model),
        cuda=False,
    )

    assert list(model.rerank("hello", ["world"])) == [3.0]
    assert list(model.rerank_pairs([("hello", "world")])) == [3.0]


def test_text_custom_model():
    is_ci = os.getenv("CI")
    custom_model_name = "intfloat/multilingual-e5-small"
    canonical_vector = np.array(
        [3.1317e-02, 3.0939e-02, -3.5117e-02, -6.7274e-02, 8.5084e-02], dtype=np.float32
    )
    pooling = PoolingType.MEAN
    normalization = True
    dim = 384
    size_in_gb = 0.47
    source = ModelSource(hf=custom_model_name)

    TextEmbedding.add_custom_model(
        custom_model_name,
        pooling=pooling,
        normalization=normalization,
        sources=source,
        dim=dim,
        size_in_gb=size_in_gb,
    )

    assert CustomTextEmbedding.SUPPORTED_MODELS[0] == DenseModelDescription(
        model=custom_model_name,
        sources=source,
        model_file="onnx/model.onnx",
        description="",
        license="",
        size_in_GB=size_in_gb,
        additional_files=[],
        dim=dim,
        tasks={},
    )
    assert CustomTextEmbedding.POSTPROCESSING_MAPPING[custom_model_name] == PostprocessingConfig(
        pooling=pooling, normalization=normalization
    )

    model = TextEmbedding(custom_model_name)
    docs = ["hello world", "flag embedding"]
    embeddings = list(model.embed(docs))
    embeddings = np.stack(embeddings, axis=0)
    assert embeddings.shape == (2, dim)

    assert np.allclose(embeddings[0, : canonical_vector.shape[0]], canonical_vector, atol=1e-3)

    if is_ci:
        delete_model_cache(model.model._model_dir)


def test_text_custom_model_parallel_processing():
    is_ci = os.getenv("CI")
    custom_model_name = "intfloat/multilingual-e5-small"
    dim = 384

    TextEmbedding.add_custom_model(
        custom_model_name,
        pooling=PoolingType.MEAN,
        normalization=True,
        sources=ModelSource(hf=custom_model_name),
        dim=dim,
        size_in_gb=0.47,
    )

    model = TextEmbedding(custom_model_name)
    docs = ["hello world", "flag embedding"] * 50
    embeddings = np.stack(list(model.embed(docs, batch_size=10, parallel=2)), axis=0)

    assert embeddings.shape == (len(docs), dim)

    if is_ci:
        delete_model_cache(model.model._model_dir)


def test_text_custom_model_output_name():
    is_ci = os.getenv("CI")
    custom_model_name = "custom/granite-embedding-small-english-r2"

    # onnx outputs are `last_hidden_state` and `sentence_embedding`, the builtin model uses the latter
    TextEmbedding.add_custom_model(
        custom_model_name,
        pooling=PoolingType.DISABLED,
        normalization=False,
        sources=ModelSource(hf="onnx-community/granite-embedding-small-english-r2-ONNX"),
        dim=384,
        additional_files=["onnx/model.onnx_data"],
        output_name="sentence_embedding",
    )

    model = TextEmbedding(custom_model_name)
    builtin_model = TextEmbedding("ibm-granite/granite-embedding-small-english-r2")
    docs = ["hello world", "flag embedding"]
    expected = np.stack(list(builtin_model.embed(docs)), axis=0)

    embeddings = np.stack(list(model.embed(docs)), axis=0)
    assert np.allclose(embeddings, expected, atol=1e-5)

    # workers re-register the model, so they have to receive the output name too
    embeddings = np.stack(list(model.embed(docs, batch_size=1, parallel=2)), axis=0)
    assert np.allclose(embeddings, expected, atol=1e-5)

    CustomTextEmbedding.POSTPROCESSING_MAPPING[custom_model_name] = PostprocessingConfig(
        pooling=PoolingType.DISABLED, normalization=False, output_name="sentence_embeddings"
    )
    with pytest.raises(ValueError, match="available outputs"):
        TextEmbedding(custom_model_name)

    if is_ci:
        delete_model_cache(model.model._model_dir)


def test_cross_encoder_custom_model():
    is_ci = os.getenv("CI")
    custom_model_name = "Xenova/ms-marco-MiniLM-L-4-v2"
    size_in_gb = 0.08
    source = ModelSource(hf=custom_model_name)
    canonical_vector = np.array([-5.7170815, -11.112114], dtype=np.float32)

    TextCrossEncoder.add_custom_model(
        custom_model_name,
        model_file="onnx/model.onnx",
        sources=source,
        size_in_gb=size_in_gb,
    )

    assert CustomTextCrossEncoder.SUPPORTED_MODELS[0] == BaseModelDescription(
        model=custom_model_name,
        sources=source,
        model_file="onnx/model.onnx",
        description="",
        license="",
        size_in_GB=size_in_gb,
    )

    model = TextCrossEncoder(custom_model_name)
    pairs = [
        ("What is AI?", "Artificial intelligence is ..."),
        ("What is ML?", "Machine learning is ..."),
    ]
    scores = list(model.rerank_pairs(pairs))

    embeddings = np.stack(scores, axis=0)
    assert embeddings.shape == (2,)
    assert np.allclose(embeddings, canonical_vector, atol=1e-3)
    if is_ci:
        delete_model_cache(model.model._model_dir)


def test_cross_encoder_custom_model_parallel_processing():
    is_ci = os.getenv("CI")
    custom_model_name = "Xenova/ms-marco-MiniLM-L-4-v2"

    TextCrossEncoder.add_custom_model(
        custom_model_name,
        model_file="onnx/model.onnx",
        sources=ModelSource(hf=custom_model_name),
        size_in_gb=0.08,
    )

    model = TextCrossEncoder(custom_model_name)
    pairs = [("What is AI?", "Artificial intelligence is ...")] * 50
    scores = np.stack(list(model.rerank_pairs(pairs, batch_size=10, parallel=2)), axis=0)

    assert scores.shape == (len(pairs),)

    if is_ci:
        delete_model_cache(model.model._model_dir)


def test_mock_add_custom_models():
    dim = 5
    size_in_gb = 0.1
    source = ModelSource(hf="artificial")

    num_tokens = 10
    dummy_pooled_embedding = np.random.random((1, dim)).astype(np.float32)
    dummy_token_embedding = np.random.random((1, num_tokens, dim)).astype(np.float32)
    dummy_attention_mask = np.ones((1, num_tokens)).astype(np.int64)

    dummy_token_output = OnnxOutputContext(
        model_output=dummy_token_embedding, attention_mask=dummy_attention_mask
    )
    dummy_pooled_output = OnnxOutputContext(model_output=dummy_pooled_embedding)
    input_data = {
        f"{PoolingType.MEAN.lower()}-normalized": dummy_token_output,
        f"{PoolingType.MEAN.lower()}": dummy_token_output,
        f"{PoolingType.CLS.lower()}-normalized": dummy_token_output,
        f"{PoolingType.CLS.lower()}": dummy_token_output,
        f"{PoolingType.LAST_TOKEN.lower()}-normalized": dummy_token_output,
        f"{PoolingType.LAST_TOKEN.lower()}": dummy_token_output,
        f"{PoolingType.DISABLED.lower()}-normalized": dummy_pooled_output,
        f"{PoolingType.DISABLED.lower()}": dummy_pooled_output,
    }

    expected_output = {
        f"{PoolingType.MEAN.lower()}-normalized": normalize(
            mean_pooling(dummy_token_embedding, dummy_attention_mask)
        ),
        f"{PoolingType.MEAN.lower()}": mean_pooling(dummy_token_embedding, dummy_attention_mask),
        f"{PoolingType.CLS.lower()}-normalized": normalize(dummy_token_embedding[:, 0]),
        f"{PoolingType.CLS.lower()}": dummy_token_embedding[:, 0],
        f"{PoolingType.LAST_TOKEN.lower()}-normalized": normalize(
            last_token_pooling(dummy_token_embedding, dummy_attention_mask)
        ),
        f"{PoolingType.LAST_TOKEN.lower()}": last_token_pooling(
            dummy_token_embedding, dummy_attention_mask
        ),
        f"{PoolingType.DISABLED.lower()}-normalized": normalize(dummy_pooled_embedding),
        f"{PoolingType.DISABLED.lower()}": dummy_pooled_embedding,
    }

    for pooling, normalization in itertools.product(
        (PoolingType.MEAN, PoolingType.CLS, PoolingType.LAST_TOKEN, PoolingType.DISABLED),
        (True, False),
    ):
        model_name = f"{pooling.name.lower()}{'-normalized' if normalization else ''}"
        TextEmbedding.add_custom_model(
            model_name,
            pooling=pooling,
            normalization=normalization,
            sources=source,
            dim=dim,
            size_in_gb=size_in_gb,
        )

        custom_text_embedding = CustomTextEmbedding(
            model_name,
            lazy_load=True,
            specific_model_path="./",  # disable model downloading and loading
        )

        post_processed_output = next(
            iter(custom_text_embedding._post_process_onnx_output(input_data[model_name]))
        )
        assert np.allclose(post_processed_output, expected_output[model_name], atol=1e-3)
        assert post_processed_output.dtype == np.float32, model_name


def test_custom_text_model_lookup_is_case_insensitive():
    model_name = "Org/Model"

    TextEmbedding.add_custom_model(
        model_name,
        pooling=PoolingType.MEAN,
        normalization=True,
        sources=ModelSource(hf="artificial"),
        dim=5,
        size_in_gb=0.1,
    )

    model = TextEmbedding("org/model", lazy_load=True, specific_model_path="./")

    assert isinstance(model.model, CustomTextEmbedding)
    assert model.model._pooling == PoolingType.MEAN
    assert model.model._normalization is True


def test_custom_cross_encoder_lookup_is_case_insensitive():
    model_name = "Org/Model"

    TextCrossEncoder.add_custom_model(
        model_name,
        sources=ModelSource(hf="artificial"),
        size_in_gb=0.1,
    )

    model = TextCrossEncoder("org/model", lazy_load=True, specific_model_path="./")

    assert isinstance(model.model, CustomTextCrossEncoder)
    assert model.model.model_description.sources.hf == "artificial"


def test_do_not_add_existing_model():
    existing_base_model = "sentence-transformers/all-MiniLM-L6-v2"
    custom_model_name = "intfloat/multilingual-e5-small"

    with pytest.raises(ValueError, match=f"Model {existing_base_model} is already registered"):
        TextEmbedding.add_custom_model(
            existing_base_model,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf=existing_base_model),
            dim=384,
            size_in_gb=0.47,
        )

    TextEmbedding.add_custom_model(
        custom_model_name,
        pooling=PoolingType.MEAN,
        normalization=False,
        sources=ModelSource(hf=existing_base_model),
        dim=384,
        size_in_gb=0.47,
    )

    with pytest.raises(ValueError, match=f"Model {custom_model_name} is already registered"):
        TextEmbedding.add_custom_model(
            custom_model_name,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf=custom_model_name),
            dim=384,
            size_in_gb=0.47,
        )


def test_do_not_add_existing_cross_encoder():
    existing_base_model = "Xenova/ms-marco-MiniLM-L-6-v2"
    custom_model_name = "Xenova/ms-marco-MiniLM-L-4-v2"

    for name in (existing_base_model, existing_base_model.lower()):
        with pytest.raises(ValueError, match=f"Model {name} is already registered"):
            TextCrossEncoder.add_custom_model(
                name,
                sources=ModelSource(hf=existing_base_model),
                size_in_gb=0.08,
            )

    TextCrossEncoder.add_custom_model(
        custom_model_name,
        sources=ModelSource(hf=existing_base_model),
        size_in_gb=0.08,
    )

    for name in (custom_model_name, custom_model_name.upper()):
        with pytest.raises(ValueError, match=f"Model {name} is already registered"):
            TextCrossEncoder.add_custom_model(
                name,
                sources=ModelSource(hf=custom_model_name),
                size_in_gb=0.08,
            )

    assert len(CustomTextCrossEncoder.SUPPORTED_MODELS) == 1
