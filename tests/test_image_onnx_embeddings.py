import os
import platform
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image

from fastembed import ImageEmbedding
from tests.config import TEST_MISC_DIR
from tests.utils import delete_model_cache, is_manual_run, should_test_model

CANONICAL_VECTOR_VALUES = {
    "Qdrant/clip-ViT-B-32-vision": np.array([-0.0098, 0.0128, -0.0274, 0.002, -0.0059]),
    "Qdrant/resnet50-onnx": np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01046245, 0.01171397, 0.00705971, 0.0]
    ),
    "Qdrant/Unicom-ViT-B-16": np.array(
        [0.0170, -0.0361, 0.0125, -0.0428, -0.0232, 0.0232, -0.0602, -0.0333, 0.0155, 0.0497]
    ),
    "Qdrant/Unicom-ViT-B-32": np.array(
        [0.0418, 0.0550, 0.0003, 0.0253, -0.0185, 0.0016, -0.0368, -0.0402, -0.0891, -0.0186]
    ),
    "jinaai/jina-clip-v1": np.array(
        [-0.029, 0.0216, 0.0396, 0.0283, -0.0023, 0.0151, 0.011, -0.0235, 0.0251, -0.0343]
    ),
    "nomic-ai/nomic-embed-vision-v1.5": np.array(
        [0.0048, -0.0254, 0.0067, -0.0296, -0.0435, -0.0123, 0.0024, -0.0361, -0.0703, -0.0186]
    ),
    # onnxruntime's avx2 int8 kernel saturates on this model's full-range int8 weights, while vnni
    # and amx compute them exactly, ci runners come with either
    "nomic-ai/nomic-embed-vision-v1.5-Q": (
        np.array(  # x86-64 avx2
            [-0.0006, -0.0446, 0.0069, -0.0553, -0.0459, -0.0261, 0.0058, -0.0463, -0.0606, -0.019]
        ),
        np.array(  # x86-64 vnni
            [0.0020, -0.0376, 0.0094, -0.0402, -0.0457, -0.0216, 0.0100, -0.0378, -0.0650, -0.0205]
        ),
    ),
    "google/siglip2-base-patch16-224": np.array(
        [-0.02095927, -0.0075177, -0.00144479, -0.0080948, 0.05031789]
    ),
}

_MODELS_TO_CACHE = ("Qdrant/clip-ViT-B-32-vision",)
MODELS_TO_CACHE = tuple([x.lower() for x in _MODELS_TO_CACHE])


@pytest.fixture(scope="module")
def model_cache():
    is_ci = os.getenv("CI")
    cache = {}

    @contextmanager
    def get_model(model_name: str):
        lowercase_model_name = model_name.lower()
        if lowercase_model_name not in cache:
            cache[lowercase_model_name] = ImageEmbedding(lowercase_model_name)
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


@pytest.mark.parametrize("model_name", ["Qdrant/clip-ViT-B-32-vision"])
def test_embedding(model_cache, model_name: str) -> None:
    is_ci = os.getenv("CI")
    is_mac = platform.system() == "Darwin"
    is_manual = is_manual_run()

    for model_desc in ImageEmbedding._list_supported_models():
        # quantized int8 ops diverge on macOS; canonical vector is generated on linux/amd64 (CI)
        if is_mac and model_desc.model == "nomic-ai/nomic-embed-vision-v1.5-Q":
            continue
        if not should_test_model(model_desc, model_name, is_ci, is_manual):
            continue

        dim = model_desc.dim

        with model_cache(model_desc.model) as model:
            # quantized models scale activations over the whole batch, so the first embedding
            # depends on every image here, keep them local files
            images = [
                TEST_MISC_DIR / "image.jpeg",
                str(TEST_MISC_DIR / "small_image.jpeg"),
                Image.open(TEST_MISC_DIR / "small_image.jpeg"),
                Image.open(BytesIO((TEST_MISC_DIR / "logo.png").read_bytes())),
            ]
            embeddings = list(model.embed(images))
            embeddings = np.stack(embeddings, axis=0)
            assert embeddings.shape == (len(images), dim)

            canonical_vector = CANONICAL_VECTOR_VALUES[model_desc.model]
            canonical_variants = (
                canonical_vector if isinstance(canonical_vector, tuple) else (canonical_vector,)
            )
            prefix = embeddings[0, : canonical_variants[0].shape[0]]
            assert any(
                np.allclose(prefix, expected, atol=1e-3) for expected in canonical_variants
            ), f"{model_desc.model}: {prefix}"

            assert np.allclose(embeddings[1], embeddings[2]), model_desc.model


@pytest.mark.parametrize("n_dims,model_name", [(512, "Qdrant/clip-ViT-B-32-vision")])
def test_batch_embedding(model_cache, n_dims: int, model_name: str) -> None:
    with model_cache(model_name) as model:
        n_images = 32
        test_images = [
            TEST_MISC_DIR / "image.jpeg",
            str(TEST_MISC_DIR / "small_image.jpeg"),
            Image.open(TEST_MISC_DIR / "small_image.jpeg"),
        ]
        images = test_images * n_images

        embeddings = list(model.embed(images, batch_size=10))
        embeddings = np.stack(embeddings, axis=0)
        assert np.allclose(embeddings[1], embeddings[2])

        canonical_vector = CANONICAL_VECTOR_VALUES[model_name]

        assert embeddings.shape == (len(test_images) * n_images, n_dims)
        assert np.allclose(embeddings[0, : canonical_vector.shape[0]], canonical_vector, atol=1e-3)


@pytest.mark.parametrize("n_dims,model_name", [(512, "Qdrant/clip-ViT-B-32-vision")])
def test_parallel_processing(model_cache, n_dims: int, model_name: str) -> None:
    with model_cache(model_name) as model:
        n_images = 32
        test_images = [
            TEST_MISC_DIR / "image.jpeg",
            str(TEST_MISC_DIR / "small_image.jpeg"),
            Image.open(TEST_MISC_DIR / "small_image.jpeg"),
        ]
        images = test_images * n_images
        embeddings = list(model.embed(images, batch_size=10, parallel=2))
        embeddings = np.stack(embeddings, axis=0)

        embeddings_2 = list(model.embed(images, batch_size=10, parallel=None))
        embeddings_2 = np.stack(embeddings_2, axis=0)

        embeddings_3 = list(model.embed(images, batch_size=10, parallel=0))
        embeddings_3 = np.stack(embeddings_3, axis=0)

        assert embeddings.shape == (n_images * len(test_images), n_dims)
        assert np.allclose(embeddings, embeddings_2, atol=1e-3)
        assert np.allclose(embeddings, embeddings_3, atol=1e-3)


@pytest.mark.parametrize("model_name", ["Qdrant/clip-ViT-B-32-vision"])
def test_lazy_load(model_name: str) -> None:
    is_ci = os.getenv("CI")
    model = ImageEmbedding(model_name=model_name, lazy_load=True)
    assert not hasattr(model.model, "model")
    images = [
        TEST_MISC_DIR / "image.jpeg",
        str(TEST_MISC_DIR / "small_image.jpeg"),
    ]
    list(model.embed(images))
    assert hasattr(model.model, "model")
    if is_ci:
        delete_model_cache(model.model._model_dir)


def test_get_embedding_size() -> None:
    assert ImageEmbedding.get_embedding_size(model_name="Qdrant/clip-ViT-B-32-vision") == 512
    assert ImageEmbedding.get_embedding_size(model_name="Qdrant/clip-vit-b-32-vision") == 512


def test_embedding_size() -> None:
    is_ci = os.getenv("CI")
    model_name = "Qdrant/clip-ViT-B-32-vision"
    model = ImageEmbedding(model_name=model_name, lazy_load=True)
    assert model.embedding_size == 512

    model_name = "Qdrant/clip-vit-b-32-vision"
    model = ImageEmbedding(model_name=model_name, lazy_load=True)
    assert model.embedding_size == 512
    if is_ci:
        delete_model_cache(model.model._model_dir)


@pytest.mark.parametrize("model_name", ["Qdrant/clip-ViT-B-32-vision"])
def test_session_options(model_cache, model_name) -> None:
    with model_cache(model_name) as default_model:
        default_session_options = default_model.model.model.get_session_options()
        assert default_session_options.enable_cpu_mem_arena is True
        model = ImageEmbedding(model_name=model_name, enable_cpu_mem_arena=False)
        session_options = model.model.model.get_session_options()
        assert session_options.enable_cpu_mem_arena is False


@pytest.mark.parametrize("model_name", ["Qdrant/clip-ViT-B-32-vision"])
def test_exif_orientation(model_cache, model_name: str, tmp_path: Path) -> None:
    upright = Image.open(TEST_MISC_DIR / "image.jpeg").convert("RGB")
    # phone cameras store the pixels rotated and tag how viewers should turn them upright
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6  # rotate 90 degrees clockwise to display
    rotated_path = tmp_path / "rotated.png"
    upright.transpose(Image.Transpose.ROTATE_90).save(rotated_path, exif=exif.tobytes())

    with model_cache(model_name) as model, Image.open(rotated_path) as opened:
        from_path, from_opened, from_image = list(model.embed([rotated_path, opened, upright]))

    assert np.allclose(from_path, from_opened, atol=1e-6)
    assert np.allclose(from_path, from_image, atol=1e-6)
