import json
import os
import platform
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Condition, Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from fastembed.common._tokenizers_compat import CompatTokenizer, wrap_tokenizer
from fastembed.common.onnx_model import OnnxModel, OnnxOutputContext
from fastembed.text import onnx_text_model
from fastembed.text.custom_text_embedding import CustomTextEmbedding
from fastembed.text.last_token_normalized_embedding import LastTokenNormalizedEmbedding
from fastembed.text.onnx_embedding import OnnxTextEmbedding
from fastembed.text.static_embedding import StaticTextEmbedding
from fastembed.text.text_embedding import TextEmbedding
from tests.utils import delete_model_cache, is_manual_run, should_test_model

CANONICAL_VECTOR_VALUES = {
    "BAAI/bge-small-en": np.array([-0.0232, -0.0255, 0.0174, -0.0639, -0.0006]),
    "BAAI/bge-small-en-v1.5": np.array(
        [0.01522374, -0.02271799, 0.00860278, -0.07424029, 0.00386434]
    ),
    "BAAI/bge-small-en-v1.5-quantized": np.array(
        [0.01522374, -0.02271799, 0.00860278, -0.07424029, 0.00386434]
    ),
    "BAAI/bge-small-zh-v1.5": np.array(
        [-0.01023294, 0.07634465, 0.0691722, -0.04458365, -0.03160762]
    ),
    "BAAI/bge-base-en": np.array([0.0115, 0.0372, 0.0295, 0.0121, 0.0346]),
    "BAAI/bge-base-en-v1.5": np.array(
        [0.01129394, 0.05493144, 0.02615099, 0.00328772, 0.02996045]
    ),
    "BAAI/bge-large-en-v1.5": np.array(
        [0.03434538, 0.03316108, 0.02191251, -0.03713358, -0.01577825]
    ),
    "BAAI/bge-large-en-v1.5-quantized": np.array(
        [0.03434538, 0.03316108, 0.02191251, -0.03713358, -0.01577825]
    ),
    "ibm-granite/granite-embedding-small-english-r2": np.array(
        [0.47021756, -0.08181943, -0.97021246, 0.10116885, -0.16487208]
    ),
    "sentence-transformers/all-MiniLM-L6-v2": np.array(
        [-0.034478, 0.03102, 0.00673, 0.02611, -0.039362]
    ),
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": np.array(
        [0.0361, 0.1862, 0.2776, 0.2461, -0.1904]
    ),
    "intfloat/multilingual-e5-large": np.array([0.4544, -0.0968, 0.1054, -1.3753, 0.1500]),
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": np.array(
        [0.0047, 0.1334, -0.0102, 0.0714, 0.1930]
    ),
    "jinaai/jina-embeddings-v2-small-en": np.array([-0.0455, -0.0428, -0.0122, 0.0613, 0.0015]),
    "jinaai/jina-embeddings-v2-base-en": np.array([-0.0332, -0.0509, 0.0287, -0.0043, -0.0077]),
    "jinaai/jina-embeddings-v2-base-de": np.array([-0.0085, 0.0417, 0.0342, 0.0309, -0.0149]),
    "jinaai/jina-embeddings-v2-base-code": np.array([0.0145, -0.0164, 0.0136, -0.0170, 0.0734]),
    "jinaai/jina-embeddings-v2-base-zh": np.array([0.0381, 0.0286, -0.0231, 0.0052, -0.0151]),
    "jinaai/jina-embeddings-v2-base-es": np.array([-0.0108, -0.0092, -0.0373, 0.0171, -0.0301]),
    "nomic-ai/nomic-embed-text-v1": np.array([0.3708, 0.2031, -0.3406, -0.2114, -0.3230]),
    "nomic-ai/nomic-embed-text-v1.5": np.array(
        [-0.15407836, -0.03053198, -3.9138033, 0.1910364, 0.13224715]
    ),
    # onnxruntime's avx2 int8 kernel saturates on this model's full-range int8 weights, while vnni
    # and amx compute them exactly, ci runners come with either
    "nomic-ai/nomic-embed-text-v1.5-Q": (
        np.array([0.0802303, 0.3700881, -4.3053818, 0.4431803, -0.271572]),  # x86-64 avx2
        np.array([0.12422204, 0.14779393, -3.8240886, 0.47303754, -0.14925367]),  # x86-64 vnni
    ),
    "thenlper/gte-large": np.array(
        [-0.00986551, -0.00018734, 0.00605892, -0.03289612, -0.0387564],
    ),
    "mixedbread-ai/mxbai-embed-large-v1": np.array(
        [0.02295546, 0.03196154, 0.016512, -0.04031524, -0.0219634]
    ),
    "snowflake/snowflake-arctic-embed-xs": np.array([0.0092, 0.0619, 0.0196, 0.009, -0.0114]),
    "snowflake/snowflake-arctic-embed-s": np.array([-0.0416, -0.0867, 0.0209, 0.0554, -0.0272]),
    "snowflake/snowflake-arctic-embed-m": np.array([-0.0329, 0.0364, 0.0481, 0.0016, 0.0328]),
    "snowflake/snowflake-arctic-embed-m-long": np.array(
        [0.0080, -0.0266, -0.0335, 0.0282, 0.0143]
    ),
    "snowflake/snowflake-arctic-embed-l": np.array([0.0189, -0.0673, 0.0183, 0.0124, 0.0146]),
    "Qdrant/clip-ViT-B-32-text": np.array([0.0083, 0.0103, -0.0138, 0.0199, -0.0069]),
    "thenlper/gte-base": np.array([0.0038, 0.0355, 0.0181, 0.0092, 0.0654]),
    "jinaai/jina-clip-v1": np.array([-0.0862, -0.0101, -0.0056, 0.0375, -0.0472]),
    "google/embeddinggemma-300m": np.array(
        [-0.08181356, 0.0214127, 0.05120273, -0.03690156, -0.0254504]
    ),
    "Qwen/Qwen3-Embedding-0.6B": np.array(
        [-0.01476084, 0.01723184, -0.01195498, -0.07275258, 0.00281229]
    ),
    "papr-ai/papr-embed-code-1-0.6b": np.array(
        [-0.02248255, 0.00631354, -0.01248240, -0.09027791, 0.01010075]
    ),
    "papr-ai/papr-embed-code-1-0.6b-Q": np.array(
        [-0.02327485, 0.00676310, -0.01253125, -0.08863912, 0.01042701]
    ),
    "Qwen/Qwen3-Embedding-0.6B-Q": np.array(
        [-0.01599521, 0.01676456, -0.01195119, -0.07132675, 0.00346729]
    ),
    "google/siglip2-base-patch16-224": np.array(
        [-0.01181389, 0.00737596, 0.01118064, 0.0103095, 0.3451049]
    ),
    "Qdrant/constella-zero": np.array(
        [-0.00065711, -0.02646863, -0.03326607, 0.01312574, -0.01599784]
    ),
    "Qdrant/constella-nano": np.array(
        [0.00829927, -0.00579543, -0.05936033, 0.02826244, -0.01873815]
    ),
    "Qdrant/stella-en-400M-v5-doc-onnx": np.array(
        [0.00934642, -0.00412083, -0.0927834, -0.00382371, -0.0415402]
    ),
    # Dynamic quantization depends on the full test batch and the ONNX Runtime kernel.
    "Qdrant/polaris-embed-base-en-v1-Q": (
        np.array([0.0049, -0.0048, -0.0093, 0.0408, 0.0131]),  # x86 VNNI (Sapphire Rapids)
        np.array([0.0069, -0.0124, -0.0102, 0.0461, 0.0071]),  # x86 AVX2 (AMD Milan)
        np.array([0.0011, -0.0087, -0.0086, 0.0449, 0.0047]),  # arm64 (Apple M5, ORT 1.32)
        np.array([0.0056, -0.0062, -0.0092, 0.0392, 0.0095]),  # arm64 (Apple M5, ORT 1.17/1.23)
    ),
    "Qdrant/polaris-embed-base-en-v1": np.array(
        [-0.00021846, -0.00524512, -0.00593744, 0.0428094, 0.01033025]
    ),
    "minishlab/potion-base-8M": np.array(
        [-0.03432461, -0.08020256, -0.14396408, 0.08480079, 0.01958815]
    ),
    "minishlab/potion-retrieval-32M": np.array(
        [0.019733, -0.01530093, -0.08678473, 0.0229059, 0.04700558]
    ),
    "minishlab/potion-multilingual-128M": np.array(
        [0.02366836, 0.02973341, 0.05140258, -0.00745248, -0.06740689]
    ),
}

PAPR_CODE_INSTRUCT_PREFIX = (
    "Instruct: Given a question about coding, retrieval code or passage that can solve user's "
    "question\nQuery:"
)
QWEN3_INSTRUCT_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)

DOC_PREFIXES = {
    "google/embeddinggemma-300m": "title: none | text: ",
}
QUERY_PREFIXES = {
    "google/embeddinggemma-300m": "task: search result | query: ",
    "Qwen/Qwen3-Embedding-0.6B": QWEN3_INSTRUCT_PREFIX,
    "Qwen/Qwen3-Embedding-0.6B-Q": QWEN3_INSTRUCT_PREFIX,
    "papr-ai/papr-embed-code-1-0.6b": PAPR_CODE_INSTRUCT_PREFIX,
    "papr-ai/papr-embed-code-1-0.6b-Q": PAPR_CODE_INSTRUCT_PREFIX,
}
CANONICAL_QUERY_VECTOR_VALUES = {
    "google/embeddinggemma-300m": np.array(
        [-0.22990295, 0.03311195, 0.04290345, -0.03558498, -0.01399477]
    ),
    "Qwen/Qwen3-Embedding-0.6B": np.array(
        [-0.01908712, 0.01635596, -0.00356586, -0.03947155, -0.01387356]
    ),
    "Qwen/Qwen3-Embedding-0.6B-Q": np.array(
        [-0.02221339, 0.01932909, -0.00361797, -0.03888897, -0.01362813]
    ),
    "papr-ai/papr-embed-code-1-0.6b": np.array(
        [-0.03278806, -0.00443351, -0.01108761, -0.10624645, 0.00046925]
    ),
    "papr-ai/papr-embed-code-1-0.6b-Q": np.array(
        [-0.03447591, -0.00379669, -0.01115182, -0.10493477, 0.00018882]
    ),
}

MULTI_TASK_MODELS = ["jinaai/jina-embeddings-v3"]

_MODELS_TO_CACHE = ("BAAI/bge-small-en-v1.5",)
MODELS_TO_CACHE = tuple([x.lower() for x in _MODELS_TO_CACHE])


@pytest.fixture(scope="module")
def model_cache():
    is_ci = os.getenv("CI")
    cache = {}

    @contextmanager
    def get_model(model_name: str):
        lowercase_model_name = model_name.lower()
        if lowercase_model_name not in cache:
            cache[lowercase_model_name] = TextEmbedding(lowercase_model_name)
        yield cache[lowercase_model_name]
        if lowercase_model_name not in MODELS_TO_CACHE:
            model_inst = cache.pop(lowercase_model_name)
            if is_ci:
                delete_model_cache(model_inst.model._model_dir)
            del model_inst

    yield get_model

    if is_ci:
        for model in cache.values():
            delete_model_cache(model.model._model_dir)
    cache.clear()


@pytest.mark.parametrize("model_name", ["BAAI/bge-small-en-v1.5"])
def test_embedding(model_cache, model_name: str) -> None:
    is_ci = os.getenv("CI")
    is_mac = platform.system() == "Darwin"
    is_manual = is_manual_run()

    for model_desc in TextEmbedding._list_supported_models():
        if model_desc.model in MULTI_TASK_MODELS or (
            is_mac and model_desc.model == "nomic-ai/nomic-embed-text-v1.5-Q"
        ):
            continue
        if not should_test_model(model_desc, model_name, is_ci, is_manual):
            continue

        dim = model_desc.dim

        with model_cache(model_desc.model) as model:
            docs = ["hello world", "flag embedding"]
            if model_desc.model in DOC_PREFIXES:
                docs = [DOC_PREFIXES[model_desc.model] + doc for doc in docs]

            embeddings = list(model.embed(docs))
            embeddings = np.stack(embeddings, axis=0)
            assert embeddings.shape == (2, dim)

            canonical_vector = CANONICAL_VECTOR_VALUES[model_desc.model]
            canonical_variants = (
                canonical_vector if isinstance(canonical_vector, tuple) else (canonical_vector,)
            )
            prefix = embeddings[0, : canonical_variants[0].shape[0]]
            assert any(
                np.allclose(prefix, expected, atol=1e-3) for expected in canonical_variants
            ), f"{model_desc.model}: {prefix}"


def test_query_embedding(model_cache) -> None:
    is_ci = os.getenv("CI")
    is_mac = platform.system() == "Darwin"
    is_manual = is_manual_run()

    for model_desc in TextEmbedding._list_supported_models():
        if model_desc.model in MULTI_TASK_MODELS or (
            is_mac and model_desc.model == "nomic-ai/nomic-embed-text-v1.5-Q"
        ):
            continue

        if model_desc.model not in CANONICAL_QUERY_VECTOR_VALUES:
            continue

        if not should_test_model(model_desc, "", is_ci, is_manual):
            continue

        dim = model_desc.dim
        with model_cache(model_desc.model) as model:
            queries = ["hello world", "flag embedding"]
            if model_desc.model in QUERY_PREFIXES:
                queries = [QUERY_PREFIXES[model_desc.model] + query for query in queries]

            embeddings = list(model.query_embed(queries))
            embeddings = np.stack(embeddings, axis=0)
            assert embeddings.shape == (2, dim)

            canonical_vector = CANONICAL_QUERY_VECTOR_VALUES[model_desc.model]
            assert np.allclose(
                embeddings[0, : canonical_vector.shape[0]], canonical_vector, atol=1e-3
            ), model_desc.model


def test_external_data_model(model_cache) -> None:
    # Its weights are ONNX external data, which onnxruntime>=1.24 doesn't load straight from a
    # huggingface_hub>=1.32 cache, see fastembed.common.onnx_external_data
    model_name = "ibm-granite/granite-embedding-small-english-r2"
    with model_cache(model_name) as model:
        embedding = next(iter(model.embed(["hello world"])))

    canonical_vector = CANONICAL_VECTOR_VALUES[model_name]
    assert np.allclose(embedding[: canonical_vector.shape[0]], canonical_vector, atol=1e-3)


def _record_run_options(onnx_model: OnnxModel) -> list:
    session = onnx_model.model
    session_run = session.run
    calls = []

    def run(output_names, input_feed, run_options=None):  # type: ignore[no-untyped-def]
        calls.append(run_options)
        return session_run(output_names, input_feed, run_options)

    session.run = run
    return calls


@pytest.mark.parametrize("enable_cpu_mem_arena", [True, False])
def test_arena_shrinkage(enable_cpu_mem_arena: bool) -> None:
    model_name = "BAAI/bge-small-en-v1.5"
    model = TextEmbedding(
        model_name, providers=["CPUExecutionProvider"], enable_cpu_mem_arena=enable_cpu_mem_arena
    )
    assert model.model.model.get_session_options().enable_mem_pattern is False
    run_options = model.model.run_options
    if enable_cpu_mem_arena:
        assert run_options is not None
        assert run_options.get_run_config_entry("memory.enable_memory_arena_shrinkage") == "cpu:0"
    else:
        assert run_options is None
    model.model._kept_arena_tokens = 0  # every run grows the arenas
    calls = _record_run_options(model.model)

    embedding = next(iter(model.embed(["hello world"])))
    canonical_vector = CANONICAL_VECTOR_VALUES[model_name]
    assert np.allclose(embedding[: canonical_vector.shape[0]], canonical_vector, atol=1e-3)
    assert calls == [run_options]
    if os.getenv("CI"):
        delete_model_cache(model.model._model_dir)


def test_arena_shrinkage_without_arena() -> None:
    import onnxruntime as ort

    model_name = "BAAI/bge-small-en-v1.5"
    model = TextEmbedding(
        model_name, providers=["CPUExecutionProvider"], enable_cpu_mem_arena=False
    )
    # onnxruntime rejects a shrink list naming an arena it doesn't have, as in builds without one
    rejected = ort.RunOptions()
    rejected.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")
    model.model.run_options = rejected
    model.model._kept_arena_tokens = 0
    calls = _record_run_options(model.model)

    embedding = next(iter(model.embed(["hello world"])))
    canonical_vector = CANONICAL_VECTOR_VALUES[model_name]
    assert np.allclose(embedding[: canonical_vector.shape[0]], canonical_vector, atol=1e-3)
    assert calls == [rejected, None]
    assert model.model.run_options is None
    if os.getenv("CI"):
        delete_model_cache(model.model._model_dir)


def test_arena_shrinkage_once_per_window() -> None:
    model = TextEmbedding("BAAI/bge-small-en-v1.5", providers=["CPUExecutionProvider"])
    run_options = model.model.run_options
    assert run_options is not None
    model.model._kept_arena_tokens = 0
    calls = _record_run_options(model.model)
    pulled = 0

    def documents() -> Iterator[str]:
        nonlocal pulled
        for _ in range(20):
            pulled += 1
            yield "hello world"

    # at batch_size=1 a window holds 8 texts, and only the last batch of each window shrinks
    embeddings = iter(model.embed(documents(), batch_size=1))
    for _ in range(8):  # equal texts keep their order, so these need only the first window
        next(embeddings)
    # the window's last batch shrinks before the next window is read: nothing is read ahead
    assert pulled == 8
    assert calls == [None] * 7 + [run_options]
    assert len(list(embeddings)) == 12
    assert calls == ([None] * 7 + [run_options]) * 2 + [None] * 3 + [run_options]
    if os.getenv("CI"):
        delete_model_cache(model.model._model_dir)


def test_arena_shrinkage_after_large_runs() -> None:
    # no token budget, so 5 texts of 512 tokens make one batch past the 2048 kept tokens
    model = TextEmbedding(
        "BAAI/bge-small-en-v1.5", providers=["CPUExecutionProvider"], max_batch_tokens=0
    )
    run_options = model.model.run_options
    assert run_options is not None
    calls = _record_run_options(model.model)
    short, long = ["hello world"] * 5, ["hello world " * 300] * 5

    for documents in (short, long, short, long + short):
        assert len(list(model.embed(documents, batch_size=5))) == len(documents)
    # once after loading, then after the long batches, which run first in the last call's window
    assert calls == [run_options, run_options, None, None, run_options]
    assert model.model._grows_arenas({"input_ids": np.zeros((1, 513))})
    assert not model.model._grows_arenas({"input_ids": np.zeros((4, 512))})
    assert model.model._grows_arenas({"pixel_values": np.zeros((1, 3, 2, 2))})
    if os.getenv("CI"):
        delete_model_cache(model.model._model_dir)


def test_arena_shrinkage_skipped_in_workers() -> None:
    from fastembed.common.utils import define_cache_dir
    from fastembed.text.onnx_embedding import OnnxTextEmbeddingWorker

    # a parallel worker stops at the end of its call, which frees its memory anyway
    worker = OnnxTextEmbeddingWorker("BAAI/bge-small-en-v1.5", str(define_cache_dir()))
    assert worker.model.run_options is not None
    calls = _record_run_options(worker.model)
    assert len(list(worker.process([(0, ["hello world"]), (1, ["hello world"])]))) == 2
    assert calls == [None, None]
    if os.getenv("CI"):
        delete_model_cache(worker.model._model_dir)


def test_quantized_model_reports_onnxruntime_requirement(monkeypatch) -> None:
    """Old onnxruntime only implements 4-bit MatMulNBits, the error should say so."""
    monkeypatch.setattr(
        OnnxTextEmbedding,
        "load_onnx_model",
        lambda self: (_ for _ in ()).throw(RuntimeError("nbits_ == 4 was false")),
    )
    model = LastTokenNormalizedEmbedding(
        "Qwen/Qwen3-Embedding-0.6B-Q",
        lazy_load=True,
        specific_model_path="./",  # disable model downloading and loading
    )

    with pytest.raises(RuntimeError, match="onnxruntime>=1.23"):
        model.load_onnx_model()


@pytest.mark.parametrize(
    "embedding_class",
    # custom models are covered in test_custom_models.py, static models have no onnx output
    [
        cls
        for cls in TextEmbedding.EMBEDDINGS_REGISTRY
        if not issubclass(cls, (CustomTextEmbedding, StaticTextEmbedding))
    ],
    ids=lambda cls: cls.__name__,
)
def test_post_processing_keeps_model_dtype(embedding_class) -> None:
    model_desc = embedding_class._list_supported_models()[0]
    model = embedding_class(
        model_desc.model,
        lazy_load=True,
        specific_model_path="./",  # disable model downloading and loading
    )
    token_embeddings = np.random.default_rng(0).standard_normal((2, 4, model_desc.dim))
    output = OnnxOutputContext(
        model_output=token_embeddings.astype(np.float32),
        attention_mask=np.array([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=np.int64),
    )

    embeddings = np.stack(list(model._post_process_onnx_output(output)))

    assert embeddings.dtype == np.float32


@pytest.mark.parametrize("n_dims,model_name", [(384, "BAAI/bge-small-en-v1.5")])
def test_batch_embedding(model_cache, n_dims: int, model_name: str) -> None:
    with model_cache(model_name) as model:
        docs = ["hello world", "flag embedding"] * 100
        embeddings = list(model.embed(docs, batch_size=10))
        embeddings = np.stack(embeddings, axis=0)

        assert embeddings.shape == (len(docs), n_dims)
        # a single text skips length sorting and must match its embedding in a batch
        single = np.stack([next(iter(model.embed(doc))) for doc in docs[:2]])
        assert np.allclose(embeddings[:2], single, atol=1e-5)


@pytest.mark.parametrize("n_dims,model_name", [(384, "BAAI/bge-small-en-v1.5")])
def test_parallel_processing(model_cache, n_dims: int, model_name: str) -> None:
    with model_cache(model_name) as model:
        docs = ["hello world", "flag embedding"] * 100
        embeddings = list(model.embed(docs, batch_size=10, parallel=2))
        embeddings = np.stack(embeddings, axis=0)

        embeddings_2 = list(model.embed(docs, batch_size=10, parallel=None))
        embeddings_2 = np.stack(embeddings_2, axis=0)

        embeddings_3 = list(model.embed(docs, batch_size=10, parallel=0))
        embeddings_3 = np.stack(embeddings_3, axis=0)

        assert embeddings.shape == (len(docs), n_dims)
        assert np.allclose(embeddings, embeddings_2, atol=1e-3)
        assert np.allclose(embeddings, embeddings_3, atol=1e-3)


@pytest.mark.parametrize("model_name", ["BAAI/bge-small-en-v1.5"])
def test_lazy_load(model_name: str) -> None:
    is_ci = os.getenv("CI")
    model = TextEmbedding(model_name=model_name, lazy_load=True)
    assert not hasattr(model.model, "model")
    docs = ["hello world", "flag embedding"]
    assert model.token_count(docs) > 0
    assert not hasattr(model.model, "model")
    list(model.embed(docs))
    assert hasattr(model.model, "model")

    model = TextEmbedding(model_name=model_name, lazy_load=True)
    list(model.query_embed(docs))

    model = TextEmbedding(model_name=model_name, lazy_load=True)
    list(model.passage_embed(docs))

    if is_ci:
        delete_model_cache(model.model._model_dir)


@pytest.mark.parametrize("fail_first", [False, True])
def test_query_during_lazy_warmup(monkeypatch: pytest.MonkeyPatch, fail_first: bool) -> None:
    model = TextEmbedding(
        "BAAI/bge-small-en-v1.5",
        lazy_load=True,
        specific_model_path="./",
        providers=["CPUExecutionProvider"],
    )
    loading, waiting, release = Event(), Event(), Event()
    session = Mock()
    session.get_provider_options.return_value = {}
    session.get_inputs.return_value = [SimpleNamespace(name="input_ids")]
    session.run.return_value = [np.array([[1.0, 0.0]])]
    sessions = Mock(return_value=session)
    monkeypatch.setattr("onnxruntime.InferenceSession", sessions)

    def load_tokenizer(model_dir: Path) -> tuple[CompatTokenizer, dict[str, int]]:
        if not loading.is_set():
            loading.set()
            assert release.wait(5)
            if fail_first:
                raise ValueError("tokenizer unavailable")
        return wrap_tokenizer(
            Tokenizer(WordLevel({"hello": 0, "[UNK]": 1}, unk_token="[UNK]"))
        ), {}

    monkeypatch.setattr(onnx_text_model, "load_tokenizer", load_tokenizer)

    class LoadCondition(Condition):
        def wait(self, timeout: float | None = None) -> bool:
            waiting.set()
            if not super().wait(5):
                raise TimeoutError("warmup did not wake the query")
            return True

    monkeypatch.setattr(model.model, "_load_condition", LoadCondition(), raising=False)
    with ThreadPoolExecutor(max_workers=2) as pool:
        warmup = pool.submit(model.warmup)
        try:
            assert loading.wait(5)
            result = pool.submit(next, iter(model.query_embed("hello")))
            # Release the tokenizer when the query waits or fails early.
            result.add_done_callback(lambda _: waiting.set())
            assert waiting.wait(5)
        finally:
            release.set()
        if fail_first:
            with pytest.raises(ValueError, match="tokenizer unavailable"):
                warmup.result()
        else:
            warmup.result()
        assert result.result().tolist() == [1.0, 0.0]
        assert sessions.call_count == (2 if fail_first else 1)


def test_get_embedding_size() -> None:
    assert TextEmbedding.get_embedding_size("sentence-transformers/all-MiniLM-L6-v2") == 384
    assert TextEmbedding.get_embedding_size("sentence-transformers/all-minilm-l6-v2") == 384


def test_embedding_size() -> None:
    is_ci = os.getenv("CI")
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    model = TextEmbedding(model_name=model_name, lazy_load=True)
    assert model.embedding_size == 384

    model_name = "sentence-transformers/all-minilm-l6-v2"
    model = TextEmbedding(model_name=model_name, lazy_load=True)
    assert model.embedding_size == 384

    if is_ci:
        delete_model_cache(model.model._model_dir)


@pytest.mark.parametrize("model_name", ["sentence-transformers/all-MiniLM-L6-v2"])
def test_session_options(model_cache, model_name) -> None:
    with model_cache(model_name) as default_model:
        default_session_options = default_model.model.model.get_session_options()
        assert default_session_options.enable_cpu_mem_arena is True
        model = TextEmbedding(model_name=model_name, enable_cpu_mem_arena=False)
        session_options = model.model.model.get_session_options()
        assert session_options.enable_cpu_mem_arena is False


@pytest.mark.parametrize("model_name", ["sentence-transformers/all-MiniLM-L6-v2"])
def test_token_count(model_cache, model_name) -> None:
    with model_cache(model_name) as model:
        documents = [
            "Name me a couple of cities were the capitals of Germany?",
            "Berlin is the current capital of Germany, Bonn is a former capital of Germany.",
        ]
        first_doc_token_count = model.token_count(documents[0])
        second_doc_token_count = model.token_count(documents[1])
        doc_token_count = model.token_count(documents)
        assert first_doc_token_count + second_doc_token_count == doc_token_count
        assert doc_token_count == model.token_count(documents, batch_size=1)


@pytest.mark.parametrize(
    "model_name,dim",
    [("sentence-transformers/all-MiniLM-L6-v2", 384), ("thenlper/gte-base", 768)],
)
def test_mixed_length_batch_with_fixed_padding(model_cache, model_name: str, dim: int) -> None:
    # both models serialize a fixed padding length of 128 in tokenizer.json; gte-base truncates
    # at 512, so a document longer than 128 makes the batch ragged unless the padding is relaxed
    with model_cache(model_name) as model:
        assert model.model.tokenizer.padding["length"] is None

        embeddings = np.stack(list(model.embed(["hello world", "retrieval " * 200])), axis=0)
        assert embeddings.shape == (2, dim)


@pytest.mark.parametrize("parallel", [None, 2])
@pytest.mark.parametrize(
    "model_name,token_budget,expected_shapes",
    [
        ("google/siglip2-base-patch16-224", 128, [(2, 64), (1, 64)]),
        ("google/siglip2-base-patch16-224", 0, [(3, 64)]),
        ("BAAI/bge-small-en-v1.5", 4, [(2, 2), (1, 1)]),
    ],
)
def test_siglip_respects_padded_batch_token_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    token_budget: int,
    expected_shapes: list[tuple[int, int]],
    parallel: int | None,
) -> None:
    vocab = {"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3, "again": 4}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"model_max_length": 64, "pad_token": "[PAD]"}), encoding="utf-8"
    )
    model = TextEmbedding(
        model_name,
        cache_dir=str(tmp_path),
        specific_model_path=str(tmp_path),
        providers=["CPUExecutionProvider"],
        lazy_load=True,
        max_batch_tokens=token_budget,
    )
    batch_shapes = []

    def run(output_names, input_feed, run_options=None):  # type: ignore[no-untyped-def]
        input_ids = input_feed["input_ids"]
        batch_shapes.append(input_ids.shape)
        output = np.zeros((len(input_ids), model.embedding_size), dtype=np.float32)
        output[np.arange(len(input_ids)), input_ids[:, 0]] = 1
        return [output]

    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input_ids")], run=run)
    monkeypatch.setattr(model.model, "model", session, raising=False)
    # Exercise the real parallel batch planner without starting model workers.
    pool = Mock()
    pool.ordered_map.side_effect = lambda batches, **_: map(model.model.onnx_embed, batches)
    monkeypatch.setattr(onnx_text_model, "ParallelWorkerPool", Mock(return_value=pool))

    documents = ["hello", "world hello", "again"]
    assert model.token_count(documents) == 4
    embeddings = model.embed(iter(documents), parallel=parallel)
    assert [embedding.argmax() for embedding in embeddings] == [2, 3, 4]
    assert pool.ordered_map.called is (parallel is not None)
    assert batch_shapes == expected_shapes
