import json
import os
import pickle
import platform
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from inspect import signature
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import onnxruntime as ort
import pytest
from PIL import Image

from fastembed import LateInteractionMultimodalEmbedding
from fastembed.late_interaction_multimodal.onnx_multimodal_model import OnnxMultimodalModel
from fastembed.late_interaction_multimodal.perplexity import PerplexityLate
from fastembed.late_interaction_multimodal.perplexity_preprocessor import PerplexityImageProcessor
from fastembed.parallel_processor import ParallelWorkerPool
from tests.config import TEST_MISC_DIR
from tests.utils import delete_model_cache

# vectors are abridged and rounded for brevity
CANONICAL_IMAGE_VALUES = {
    "Qdrant/colpali-v1.3-fp16": np.array(
        [
            [-0.0345, -0.022, 0.0567, -0.0518, -0.0782, 0.1714, -0.1738],
            [-0.1181, -0.099, 0.0268, 0.0774, 0.0228, 0.0563, -0.1021],
            [-0.117, -0.0683, 0.0371, 0.0921, 0.0107, 0.0659, -0.0666],
            [-0.1393, -0.0948, 0.037, 0.0951, -0.0126, 0.0678, -0.087],
            [-0.0957, -0.081, 0.0404, 0.052, 0.0409, 0.0335, -0.064],
            [-0.0626, -0.0445, 0.056, 0.0592, -0.0229, 0.0409, -0.0301],
            [-0.1299, -0.0691, 0.1097, 0.0728, 0.0123, 0.0519, 0.0122],
        ]
    ),
    "Qdrant/colmodernvbert": np.array(
        [
            [0.11614, -0.15793, -0.11194, 0.0688, 0.08001, 0.10575, -0.07871],
            [0.10094, -0.13301, -0.12069, 0.10932, 0.04645, 0.09884, 0.04048],
            [0.13106, -0.18613, -0.13469, 0.10566, 0.03659, 0.07712, -0.03916],
            [0.09754, -0.09596, -0.04839, 0.14991, 0.05692, 0.10569, -0.08349],
            [0.02576, -0.15651, -0.09977, 0.09707, 0.13412, 0.09994, -0.09931],
            [-0.06741, -0.1787, -0.19677, -0.07618, 0.13102, -0.02131, -0.02437],
            [-0.02776, -0.10187, -0.13793, 0.03835, 0.04766, 0.04701, -0.15635],
        ]
    ),
}

CANONICAL_QUERY_VALUES = {
    "Qdrant/colpali-v1.3-fp16": np.array(
        [
            [-0.0023, 0.1477, 0.1594, 0.046, -0.0196, 0.0554, 0.1567],
            [-0.0139, -0.0057, 0.0932, 0.0052, -0.0678, 0.0131, 0.0537],
            [0.0054, 0.0364, 0.2078, -0.074, 0.0355, 0.061, 0.1593],
            [-0.0076, -0.0154, 0.2266, 0.0103, 0.0089, -0.024, 0.098],
            [-0.0274, 0.0098, 0.2106, -0.0634, 0.0616, -0.0021, 0.0708],
            [0.0074, 0.0025, 0.1631, -0.0802, 0.0418, -0.0219, 0.1022],
            [-0.0165, -0.0106, 0.1672, -0.0768, 0.0389, -0.0038, 0.1137],
        ]
    ),
    "Qdrant/colmodernvbert": np.array(
        [
            [0.05, 0.06557, 0.04026, 0.14981, 0.1842, 0.0263, -0.18706],
            [-0.05664, -0.14028, 0.00649, -0.02849, 0.09034, -0.01494, 0.10693],
            [-0.10147, -0.00716, 0.09084, -0.08236, -0.01849, -0.00972, -0.00461],
            [-0.1233, -0.10814, -0.02337, -0.00329, 0.05984, 0.09934, 0.09846],
            [-0.07053, -0.13119, -0.06487, 0.01508, 0.07459, 0.07655, 0.14821],
            [0.00526, -0.13842, -0.05837, -0.02721, 0.13009, 0.05076, 0.17962],
            [0.00924, -0.14383, -0.03057, -0.03691, 0.11718, 0.037, 0.13344],
        ]
    ),
}

queries = ["hello world", "flag embedding"]
images = [
    TEST_MISC_DIR / "image.jpeg",
    str(TEST_MISC_DIR / "image.jpeg"),
    Image.open(TEST_MISC_DIR / "image.jpeg"),
]

_MODELS_TO_CACHE = ("Qdrant/colmodernvbert",)
MODELS_TO_CACHE = tuple(model_name.lower() for model_name in _MODELS_TO_CACHE)


@pytest.fixture(scope="module")
def model_cache():
    is_ci = os.getenv("CI")
    cache = {}

    @contextmanager
    def get_model(model_name: str):
        lowercase_model_name = model_name.lower()
        if lowercase_model_name not in cache:
            cache[lowercase_model_name] = LateInteractionMultimodalEmbedding(lowercase_model_name)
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


def test_batch_embedding(model_cache):
    # image splitting makes colmodernvbert slow on CI runners, so only linux runs it
    if platform.system() != "Linux" and os.getenv("CI"):
        pytest.skip("too slow on macOS and Windows CI runners")

    for model_name, expected_result in CANONICAL_IMAGE_VALUES.items():
        if model_name.lower() == "Qdrant/colpali-v1.3-fp16".lower() and os.getenv("CI"):
            continue  # colpali is too large for ci

        print("evaluating", model_name)
        with model_cache(model_name) as model:
            result = list(model.embed_image(images, batch_size=2))

            for value in result:
                token_num, abridged_dim = expected_result.shape
                assert np.allclose(value[:token_num, :abridged_dim], expected_result, atol=2e-3)


def test_single_embedding(model_cache):
    # image splitting makes colmodernvbert slow on CI runners, so only linux runs it
    if platform.system() != "Linux" and os.getenv("CI"):
        pytest.skip("too slow on macOS and Windows CI runners")

    for model_name, expected_result in CANONICAL_IMAGE_VALUES.items():
        if model_name.lower() == "Qdrant/colpali-v1.3-fp16".lower() and os.getenv("CI"):
            continue  # colpali is too large for ci
        print("evaluating", model_name)
        with model_cache(model_name) as model:
            result = next(iter(model.embed_image(images, batch_size=6)))
            token_num, abridged_dim = expected_result.shape
            assert np.allclose(result[:token_num, :abridged_dim], expected_result, atol=2e-3)


def test_batch_embedding_mixed_tile_counts(model_cache):
    # image splitting makes colmodernvbert slow on CI runners, so only linux runs it
    if platform.system() != "Linux" and os.getenv("CI"):
        pytest.skip("too slow on macOS and Windows CI runners")

    model_name = "Qdrant/colmodernvbert"
    image = Image.open(TEST_MISC_DIR / "image.jpeg")
    # the 4:1 strip is split into 5 tiles and the full image into 13, so the strip gets padded
    # with empty tiles, which must not leak into the image after it
    strip = image.crop((0, 0, image.width, image.width // 4))
    mixed_images = [strip, image]
    with model_cache(model_name) as model:
        batch_result = list(model.embed_image(mixed_images, batch_size=len(mixed_images)))
        single_result = list(model.embed_image(mixed_images, batch_size=1))

    for batch_value, single_value in zip(batch_result, single_result):
        assert batch_value.shape == single_value.shape
        assert np.allclose(batch_value, single_value, atol=1e-3)


def test_single_embedding_query(model_cache):
    for model_name, expected_result in CANONICAL_QUERY_VALUES.items():
        if model_name.lower() == "Qdrant/colpali-v1.3-fp16".lower() and os.getenv("CI"):
            continue  # colpali is too large for ci
        print("evaluating", model_name)
        with model_cache(model_name) as model:
            result = next(iter(model.embed_text(queries)))
            token_num, abridged_dim = expected_result.shape
            assert np.allclose(result[:token_num, :abridged_dim], expected_result, atol=2e-3)


@pytest.mark.parametrize(
    ("model_name", "expected_query", "expected_image"),
    # FP32 Sentence Transformers MultiVectorEncoder on the original Perplexity weights.
    [
        pytest.param(
            "perplexity-ai/pplx-embed-v2-late-0.6b",
            [
                [-0.00038, 0.01505, -0.04223, -0.02007, 0.17135, 0.17601],
                [0.09342, 0.12005, 0.08629, -0.10353, 0.01443, 0.21334],
                [0.12394, 0.11997, 0.11953, -0.05008, -0.02346, 0.15966],
            ],
            [
                [0.22191, 0.06218, 0.09694, -0.01589, 0.14960, 0.12065],
                [0.21722, 0.06457, 0.09866, -0.02809, 0.12895, 0.11873],
                [0.19834, 0.05031, 0.10858, -0.00935, 0.09755, 0.09504],
            ],
            id="0.6b",
        ),
        pytest.param(
            "perplexity-ai/pplx-embed-v2-late-9b",
            [
                [0.01068, 0.02011, -0.04858, 0.02259, 0.13333, 0.15523],
                [0.11393, 0.12367, 0.08735, -0.08529, 0.00534, 0.20781],
                [0.11186, 0.10653, 0.10772, -0.03917, -0.03495, 0.15315],
            ],
            [
                [0.22091, 0.06456, 0.09596, -0.01695, 0.14810, 0.12036],
                [0.21564, 0.06329, 0.09764, -0.02878, 0.12724, 0.11979],
                [0.19904, 0.04125, 0.10763, -0.00498, 0.08072, 0.09749],
            ],
            marks=pytest.mark.skipif(bool(os.getenv("CI")), reason="9B is too large for CI"),
            id="9b",
        ),
    ],
)
def test_perplexity_canonical_vectors(model_cache, model_name, expected_query, expected_image):
    with model_cache(model_name) as model:
        query = next(model.embed_text(queries[0]))
        paths = [TEST_MISC_DIR / "image.jpeg", TEST_MISC_DIR / "small_image.jpeg"]
        large, small = model.embed_image(paths, batch_size=2)
        small_alone = next(model.embed_image(paths[1]))

    assert query.shape == (3, 128)
    assert large.shape == (303, 128)
    assert small.shape == (39, 128)
    np.testing.assert_allclose(query[:, :6], expected_query, atol=2e-3)
    np.testing.assert_allclose(large[:3, :6], expected_image, atol=2e-3)
    np.testing.assert_allclose(small, small_alone, atol=1e-3)


@pytest.mark.parametrize(
    ("image_size", "expected_grid"),
    # Transformers 5.19.0 Qwen2-VL smart_resize with the published Perplexity configs.
    [
        ((2560, 1210), (1, 56, 120)),
        ((3584, 1694), (1, 56, 122)),
        ((1210, 2560), (1, 120, 56)),
        ((1694, 3584), (1, 122, 56)),
    ],
)
def test_perplexity_image_grid_at_resize_boundary(image_size, expected_grid):
    processor = PerplexityImageProcessor(
        {
            "patch_size": 16,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "min_pixels": 3136,
            "max_pixels": 1800964,
            "resample": Image.Resampling.BICUBIC,
            "rescale_factor": 1 / 255,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
        }
    )
    pixels, grid = processor(Image.new("RGB", image_size))
    np.testing.assert_array_equal(grid, [expected_grid])
    assert pixels.shape == (np.prod(expected_grid), 1536)


@pytest.fixture
def lazy_perplexity_model(tmp_path):
    configs = {
        # Both tokenizer versions read this format despite different template constructors.
        "tokenizer.json": {
            "model": {
                "type": "WordLevel",
                "vocab": {"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3, "[Q]": 4, "[BOS]": 5},
                "unk_token": "[UNK]",
            },
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "[BOS]", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                ],
                "pair": [
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"Sequence": {"id": "B", "type_id": 1}},
                ],
                "special_tokens": {"[BOS]": {"id": "[BOS]", "ids": [5], "tokens": ["[BOS]"]}},
            },
        },
        "tokenizer_config.json": {"model_max_length": 8, "pad_token": "[PAD]"},
        "special_tokens_map.json": {"additional_special_tokens": ["[Q]"]},
        "sentence_bert_config.json": {"query_length": 3, "document_length": 8},
        "pplx_onnx_config.json": {
            "query_template": "[Q] {text}",
            "image_document_template": "{image}",
            "image_token": "[IMG]",
            "image_token_id": 6,
            "skiplist_token_ids": [],
        },
    }
    for name, config in configs.items():
        (tmp_path / name).write_text(json.dumps(config), encoding="utf-8")
    return LateInteractionMultimodalEmbedding(
        "perplexity-ai/pplx-embed-v2-late-0.6b",
        specific_model_path=str(tmp_path),
        lazy_load=True,
        local_files_only=True,
    )


def test_perplexity_concurrent_lazy_token_count(lazy_perplexity_model, monkeypatch):
    model = pickle.loads(pickle.dumps(lazy_perplexity_model))
    tokenizer_loaded, finish_loading, second_started = Event(), Event(), Event()
    load_tokenizer = OnnxMultimodalModel._load_tokenizer

    def pause_after_base_tokenizer(self, model_dir):
        load_tokenizer(self, model_dir)
        tokenizer_loaded.set()
        assert finish_loading.wait(timeout=10)

    def count_with_extension():
        second_started.set()
        return model.token_count("hello world", include_extension=True)

    monkeypatch.setattr(OnnxMultimodalModel, "_load_tokenizer", pause_after_base_tokenizer)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(model.token_count, "hello")
        try:
            assert tokenizer_loaded.wait(timeout=10)
            second = pool.submit(count_with_extension)
            assert second_started.wait(timeout=10)
            # Counting must wait until both tokenizers have been fully configured.
            with pytest.raises(TimeoutError):
                second.result(timeout=0.1)
        finally:
            finish_loading.set()
        assert first.result(timeout=10) == 2
        assert second.result(timeout=10) == 3

    assert getattr(model.model, "model", None) is None
    restored = pickle.loads(pickle.dumps(model))
    assert restored.token_count("hello world", include_extension=True) == 3


def test_perplexity_query_and_document_tokenization(lazy_perplexity_model):
    assert lazy_perplexity_model.token_count("hello " * 20) == 3
    model = lazy_perplexity_model.model
    tokens = model.tokenize(["hello", "world hello world"])
    assert [encoding.ids for encoding in tokens] == [[4, 2, 0], [4, 3, 2]]
    assert [encoding.attention_mask for encoding in tokens] == [[1, 1, 0], [1, 1, 1]]
    assert model.tokenizer is not None
    (document,) = model.tokenizer.encode_batch(["hello " * 20])
    assert sum(document.attention_mask) == 8


@pytest.mark.parametrize(
    ("method", "inputs"),
    [("embed_text", queries), ("embed_image", [TEST_MISC_DIR / "image.jpeg"] * 2)],
    ids=["text", "image"],
)
@pytest.mark.parametrize(
    ("options", "call_options", "worker_providers"),
    [
        (
            {"cuda": True, "device_id": 1},
            {},
            [[("CUDAExecutionProvider", {"device_id": 1})]] * 2,
        ),
        (
            {"providers": ["CUDAExecutionProvider"], "device_id": 1},
            {},
            [[("CUDAExecutionProvider", {"device_id": 1})]] * 2,
        ),
        (
            {
                "providers": [
                    ("CUDAExecutionProvider", {"device_id": 7, "use_tf32": "0"}),
                    "CPUExecutionProvider",
                ],
                "device_id": 3,
                "device_ids": [0, 1],
            },
            {},
            [
                [
                    ("CUDAExecutionProvider", {"device_id": 0, "use_tf32": "0"}),
                    "CPUExecutionProvider",
                ],
                [
                    ("CUDAExecutionProvider", {"device_id": 1, "use_tf32": "0"}),
                    "CPUExecutionProvider",
                ],
            ],
        ),
        (
            {"providers": [("CUDAExecutionProvider", {"device_id": 1})]},
            {},
            [[("CUDAExecutionProvider", {"device_id": 1})]] * 2,
        ),
        (
            {"cuda": True, "device_id": 1, "device_ids": []},
            {"device_id": 0},
            [[("CUDAExecutionProvider", {"device_id": 0})]] * 2,
        ),
        (
            {"providers": ["CPUExecutionProvider"], "device_ids": [0, 1]},
            {},
            [["CPUExecutionProvider"]] * 2,
        ),
    ],
    ids=["cuda", "explicit-cuda", "pool-priority", "provider-id", "call-override", "cpu"],
)
def test_perplexity_worker_device_selection(
    tmp_path, monkeypatch, method, inputs, options, call_options, worker_providers
):
    configs = {
        "pplx_onnx_config.json": {
            "query_template": "[Q] {text}",
            "image_document_template": "{image}",
            "image_token": "[IMG]",
            "image_token_id": 1,
            "skiplist_token_ids": [],
        },
        "processor_config.json": {"image_processor": {}},
    }
    for name, config in configs.items():
        (tmp_path / name).write_text(json.dumps(config), encoding="utf-8")

    def initialize_workers(pool, stream, **kwargs):
        # Run the pool's actual worker construction synchronously and stop before inference.
        def process(*, target, args):
            arguments = signature(target).bind(*args).arguments
            worker_class, worker_kwargs = arguments["worker_class"], arguments["kwargs"]
            return Mock(start=lambda: worker_class.start(**worker_kwargs))

        with patch.object(pool.ctx, "Process", process):
            try:
                pool.start(**kwargs)
            finally:
                pool.input_queue.close()
                pool.output_queue.close()
        return []

    monkeypatch.setattr(ParallelWorkerPool, "semi_ordered_map", initialize_workers)
    monkeypatch.setattr(PerplexityLate, "_ensure_tokenizer", lambda self: None)
    monkeypatch.setattr(
        "fastembed.late_interaction_multimodal.perplexity.PerplexityImageProcessor", Mock()
    )
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setattr(ort, "get_available_providers", lambda: providers)
    session = Mock()
    session.get_providers.return_value = providers
    session.get_provider_options.return_value = {}
    create_session = Mock(return_value=session)
    monkeypatch.setattr(ort, "InferenceSession", create_session)
    original_options = deepcopy(options)
    model = LateInteractionMultimodalEmbedding(
        "perplexity-ai/pplx-embed-v2-late-0.6b",
        cache_dir=str(tmp_path),
        specific_model_path=str(tmp_path),
        lazy_load=True,
        **options,
    )
    list(getattr(model, method)(inputs, batch_size=1, parallel=2, **call_options))

    assert [call.kwargs["providers"] for call in create_session.call_args_list] == [
        providers for providers in worker_providers for _ in range(3)
    ]
    assert options == original_options


def test_get_embedding_size():
    model_name = "Qdrant/colpali-v1.3-fp16"
    assert LateInteractionMultimodalEmbedding.get_embedding_size(model_name) == 128

    model_name = "Qdrant/ColPali-v1.3-fp16"
    assert LateInteractionMultimodalEmbedding.get_embedding_size(model_name) == 128

    model_name = "Qdrant/colmodernvbert"
    assert LateInteractionMultimodalEmbedding.get_embedding_size(model_name) == 128

    model_name = "perplexity-ai/pplx-embed-v2-late-9b"
    assert LateInteractionMultimodalEmbedding.get_embedding_size(model_name) == 128


def test_embedding_size():
    model_name = "Qdrant/colmodernvbert"
    model = LateInteractionMultimodalEmbedding(model_name=model_name, lazy_load=True)
    assert model.embedding_size == 128


def test_lazy_load() -> None:
    model_name = "Qdrant/colmodernvbert"
    model = LateInteractionMultimodalEmbedding(model_name=model_name, lazy_load=True)
    assert not hasattr(model.model, "model")

    # token counting only needs the tokenizer; embedding is not exercised here, since loading
    # a second copy of the model next to the one `model_cache` keeps takes several GB
    assert model.token_count(queries) > 0
    assert not hasattr(model.model, "model")


def test_token_count(model_cache) -> None:
    model_name = "Qdrant/colmodernvbert"
    with model_cache(model_name) as model:
        documents = ["short doc", "it is a long document to check attention mask for paddings"]
        short_doc_token_count = model.token_count(documents[0])
        long_doc_token_count = model.token_count(documents[1])
        documents_token_count = model.token_count(documents)
        assert short_doc_token_count + long_doc_token_count == documents_token_count
        assert short_doc_token_count + long_doc_token_count == model.token_count(
            documents, batch_size=1
        )
        assert short_doc_token_count + long_doc_token_count < model.token_count(
            documents, include_extension=True
        )
