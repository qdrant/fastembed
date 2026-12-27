import itertools
import os

import numpy as np
import pytest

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
from fastembed.text.custom_text_embedding import (
    CustomTextEmbedding,
    CustomTextEmbeddingWorker,
    PostprocessingConfig,
)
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


def test_add_custom_model_stores_max_length():
    for model_name, max_length in (("org/capped", 16), ("org/uncapped", None)):
        TextEmbedding.add_custom_model(
            model_name,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf="artificial"),
            dim=5,
            max_length=max_length,
        )

    assert [model.max_length for model in CustomTextEmbedding.SUPPORTED_MODELS] == [16, None]


@pytest.mark.parametrize("max_length", [0, -1])
def test_add_custom_model_rejects_non_positive_max_length(max_length):
    with pytest.raises(ValueError, match="max_length"):
        TextEmbedding.add_custom_model(
            "org/model",
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf="artificial"),
            dim=5,
            max_length=max_length,
        )

    assert CustomTextEmbedding.SUPPORTED_MODELS == []


def test_text_custom_model_max_length():
    is_ci = os.getenv("CI")
    model_name = "intfloat/multilingual-e5-small"
    capped_name = f"{model_name}-max-length-16"
    cap = 16
    # the same files registered twice, once without and once with a cap
    for name, max_length in ((model_name, None), (capped_name, cap)):
        TextEmbedding.add_custom_model(
            name,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf=model_name),
            dim=384,
            size_in_gb=0.47,
            max_length=max_length,
        )

    model = TextEmbedding(model_name)
    capped = TextEmbedding(capped_name)
    short_doc = "hello world"
    long_doc = " ".join(["fastembed is a lightweight library maintained by qdrant"] * 50)

    assert model.model.tokenizer.truncation["max_length"] == 512
    assert capped.model.tokenizer.truncation["max_length"] == cap
    assert capped.token_count(long_doc) == cap
    assert model.token_count(long_doc) > cap

    embeddings = np.stack(list(model.embed([short_doc, long_doc])), axis=0)
    capped_embeddings = np.stack(list(capped.embed([short_doc, long_doc])), axis=0)
    # a text within the cap is unaffected, a longer one is truncated
    assert np.allclose(embeddings[0], capped_embeddings[0], atol=1e-5)
    assert not np.allclose(embeddings[1], capped_embeddings[1], atol=1e-3)

    docs = [short_doc, long_doc] * 10
    sequential = np.stack(list(capped.embed(docs, batch_size=4)), axis=0)
    parallel = np.stack(list(capped.embed(docs, batch_size=4, parallel=2)), axis=0)
    assert np.allclose(sequential, parallel, atol=1e-5)
    assert np.allclose(parallel[1], capped_embeddings[1], atol=1e-5)

    # spawned workers start with an empty registry and rebuild the model from the description
    # `_get_worker_init_kwargs` sends, so the cap has to travel inside that description
    worker_init_kwargs = capped.model._get_worker_init_kwargs()
    CustomTextEmbedding.SUPPORTED_MODELS = []
    CustomTextEmbedding.POSTPROCESSING_MAPPING = {}
    worker = CustomTextEmbeddingWorker(capped_name, capped.model.cache_dir, **worker_init_kwargs)
    assert worker.model.tokenizer.truncation["max_length"] == cap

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
