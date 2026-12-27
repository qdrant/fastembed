import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import ExifTags, Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from fastembed import ImageEmbedding
from fastembed.common.preprocessor_utils import load_preprocessor
from fastembed.image.transform.functional import normalize, resize
from fastembed.image.transform.operators import (
    CenterCrop,
    Compose,
    ConvertToRGB,
    Resize,
    ResizeLongestEdge,
    Transform,
)
from fastembed.late_interaction_multimodal.colmodernvbert import ColModernVBERT


@pytest.mark.parametrize(
    ("processor", "standalone", "expected_size"),
    [
        (
            {"image_processor": {"do_resize": True, "size": {"height": 3, "width": 5}}},
            False,
            (3, 5),
        ),
        ({"image_processor": {}}, True, (6, 8)),
        ({"image_seq_len": 64}, True, (4, 4)),
        ({"image_processor": None}, True, (4, 4)),
        (None, True, (4, 4)),
    ],
)
def test_load_image_processor(
    tmp_path: Path, processor: dict | None, standalone: bool, expected_size: tuple[int, int]
) -> None:
    if processor is not None:
        (tmp_path / "processor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    if standalone:
        config = {"do_center_crop": True, "crop_size": 4}
        (tmp_path / "preprocessor_config.json").write_text(json.dumps(config), encoding="utf-8")

    transform = load_preprocessor(tmp_path)
    assert np.asarray(transform([Image.new("RGB", (8, 6))])).shape == (1, 3, *expected_size)


@pytest.mark.parametrize("coreml", [False, True])
def test_lazy_image_warmup_retries_after_invalid_processor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, coreml: bool
) -> None:
    session = Mock()
    session.get_provider_options.return_value = {}
    session.get_inputs.return_value = [
        SimpleNamespace(name="pixel_values", shape=["batch", 3, 4, 4])
    ]
    session.run.return_value = [np.array([[3.0, 4.0]])]
    monkeypatch.setattr("onnxruntime.InferenceSession", Mock(return_value=session))
    processor = tmp_path / "processor_config.json"
    if coreml:
        # CoreML runs the processor to determine the input shape during loading.
        monkeypatch.setattr(
            "onnxruntime.get_available_providers",
            lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        )
        if sys.platform == "win32":
            monkeypatch.setitem(sys.modules, "fcntl", Mock())
        processor.write_text(
            '{"image_processor": {"do_normalize": true, "image_mean": [0], "image_std": [1]}}'
        )
    else:
        processor.write_text('{"image_processor": []}')
    (tmp_path / "preprocessor_config.json").write_text("{}")
    model = ImageEmbedding(
        "Qdrant/clip-ViT-B-32-vision",
        providers=["CoreMLExecutionProvider"] if coreml else ["CPUExecutionProvider"],
        cache_dir=str(tmp_path),
        specific_model_path=str(tmp_path),
        lazy_load=True,
    )
    with pytest.raises(ValueError, match="channels" if coreml else "image_processor"):
        model.warmup()

    processor.write_text(
        '{"image_processor": {"do_resize": true, "size": {"height": 4, "width": 4}}}'
    )
    model.warmup()
    if coreml:
        session.run.assert_called_once()
        assert session.run.call_args.args[1]["pixel_values"].shape[1:] == (3, 4, 4)
    embedding = next(iter(model.embed(Image.new("RGB", (8, 6)))))
    np.testing.assert_allclose(embedding, [0.6, 0.8])
    assert session.run.call_args.args[1]["pixel_values"].shape == (1, 3, 4, 4)


@pytest.fixture
def colmodernvbert_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    # The mocked session never loads the graph that requires ONNX Runtime 1.19.
    monkeypatch.setattr("onnxruntime.__version__", "1.19.0")
    session = Mock()
    session.get_provider_options.return_value = {}
    session.get_inputs.return_value = [SimpleNamespace(name="input_ids")]
    session.run.return_value = [np.ones((1, 1, 128))]
    monkeypatch.setattr("onnxruntime.InferenceSession", Mock(return_value=session))
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1}, unk_token="[UNK]"))
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        '{"model_max_length": 32, "pad_token": "[PAD]"}'
    )
    (tmp_path / "config.json").write_text('{"vision_config": {"image_size": 8}}')
    return session


@pytest.mark.parametrize(
    "processor, standalone, expected_seq_len, expected_size",
    [
        (None, {"max_image_size": {"longest_edge": 8}}, 64, 8),
        (None, {}, 64, 512),
        (None, {"max_image_size": None}, 64, 512),
        ({"image_seq_len": 12}, {"max_image_size": {"longest_edge": 8}}, 12, 8),
        (
            {
                "image_processor": {
                    "image_processor_type": "Idefics3ImageProcessor",
                    "max_image_size": None,
                },
            },
            {"max_image_size": {"longest_edge": 8}},
            64,
            512,
        ),
        (
            {
                "image_seq_len": 16,
                "image_processor": {
                    "image_processor_type": "Idefics3ImageProcessor",
                    "max_image_size": {"longest_edge": 4},
                },
            },
            {"max_image_size": {"longest_edge": 8}},
            16,
            4,
        ),
    ],
)
def test_colmodernvbert_local_image_config(
    tmp_path: Path,
    colmodernvbert_session: Mock,
    processor: dict | None,
    standalone: dict,
    expected_seq_len: int,
    expected_size: int,
) -> None:
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps({"image_processor_type": "Idefics3ImageProcessor", **standalone})
    )
    if processor is not None:
        (tmp_path / "processor_config.json").write_text(json.dumps(processor))

    model = ColModernVBERT("Qdrant/colmodernvbert", specific_model_path=str(tmp_path))
    assert model.image_seq_len == expected_seq_len
    assert model.max_image_size == expected_size
    list(model.embed_image(Image.new("RGB", (6, 6))))
    pixels = colmodernvbert_session.run.call_args.args[1]["pixel_values"]
    assert pixels.shape == (1, 1, 3, expected_size, expected_size)


@pytest.mark.parametrize("size", [False, 0, "", []])
def test_invalid_max_image_size(
    tmp_path: Path, colmodernvbert_session: Mock, size: object
) -> None:
    config = {"max_image_size": size}
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(config))
    with pytest.raises(AttributeError):
        ColModernVBERT("Qdrant/colmodernvbert", specific_model_path=str(tmp_path))
    with pytest.raises(AttributeError):
        Compose.from_config({"image_processor_type": "Idefics3ImageProcessor", **config})


def test_lazy_multimodal_text_retries_after_image_processor_failure(
    tmp_path: Path, colmodernvbert_session: Mock
) -> None:
    processor = tmp_path / "processor_config.json"
    processor.write_text('{"image_processor": []}')
    model = ColModernVBERT(
        "Qdrant/colmodernvbert", specific_model_path=str(tmp_path), lazy_load=True
    )
    with pytest.raises(ValueError, match="image_processor"):
        list(model.embed_image(Image.new("RGB", (8, 8))))

    processor.write_text('{"image_processor": {}}')
    embedding = next(iter(model.embed_text("query")))
    assert embedding.shape == (1, 128)
    assert colmodernvbert_session.run.call_args.args[1]["pixel_values"].shape == (1, 1, 3, 8, 8)


def test_invalid_nested_image_processor(tmp_path: Path) -> None:
    (tmp_path / "processor_config.json").write_text('{"image_processor": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="image_processor"):
        load_preprocessor(tmp_path)


def test_center_crop_odd_padding_keeps_batch_shape_and_pixels() -> None:
    pixels = np.arange(1, 28, dtype=np.uint8).reshape(3, 3, 3)
    processor = Compose.from_config(
        {
            "do_resize": False,
            "do_center_crop": True,
            "crop_size": 4,
            "do_rescale": False,
        }
    )
    images = [Image.fromarray(pixels), Image.new("RGB", (4, 4))]

    batch = np.array(processor(images))
    expected = np.zeros((3, 4, 4), dtype=np.float32)
    expected[:, 1:, 1:] = pixels.transpose(2, 0, 1)

    assert batch.shape == (2, 3, 4, 4)
    np.testing.assert_array_equal(batch[0], expected)


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((100, 200), (200, 100)),  # the bug: a non-square size came back transposed
        ((224, 224), (224, 224)),  # the square path every shipped model takes
    ],
)
def test_resize_tuple_is_height_width(size: tuple[int, int], expected: tuple[int, int]) -> None:
    """A ``(height, width)`` size must reach Pillow as ``(width, height)``."""
    resized = resize(Image.new("RGB", (300, 300)), size=size)

    assert resized.size == expected  # PIL reports (width, height)


def test_resize_int_keeps_shortest_edge_behaviour() -> None:
    """The int branch already emitted Pillow order; it must not be disturbed."""
    landscape = Image.new("RGB", (400, 200))
    portrait = Image.new("RGB", (200, 400))

    # size sets the shortest edge, and the aspect ratio is preserved.
    assert resize(landscape, size=100).size == (200, 100)
    assert resize(portrait, size=100).size == (100, 200)


@pytest.mark.parametrize(
    ("mean", "std"),
    [
        ([0.1, 0.2, 0.3], [0.5, 0.6, 0.7]),  # per-channel, as every model config gives it
        (0.5, 0.25),  # scalar, expanded to one value per channel
    ],
)
def test_normalize_chw_is_channel_wise(
    mean: list[float] | float, std: list[float] | float
) -> None:
    """Each channel must be normalized by its own mean/std, not by any other axis."""
    rng = np.random.default_rng(0)
    image = rng.random((3, 5, 7)).astype(np.float32)
    means = mean if isinstance(mean, list) else [mean] * 3
    stds = std if isinstance(std, list) else [std] * 3

    result = normalize(image, mean=mean, std=std)

    for c in range(3):
        assert np.allclose(result[c], (image[c] - means[c]) / stds[c], atol=1e-6)


@pytest.mark.parametrize("batch_size", [2, 3])
def test_normalize_batched_matches_per_image(batch_size: int) -> None:
    """A batch must give exactly what the (C, H, W) path gives image by image.

    batch_size 2 used to raise, since transposing reversed every axis; batch_size 3
    matched the channel count and silently normalized along the batch axis instead.
    """
    rng = np.random.default_rng(2)
    batch = rng.random((batch_size, 3, 4, 4)).astype(np.float32)
    mean, std = [0.1, 0.2, 0.3], [0.5, 0.6, 0.7]

    result = normalize(batch, mean=mean, std=std)

    per_image = np.stack([normalize(image, mean=mean, std=std) for image in batch])
    assert result.shape == batch.shape
    assert np.array_equal(result, per_image)


def test_normalize_rejects_input_without_a_channel_axis() -> None:
    """Every pipeline runs ConvertToRGB first, so normalize only ever sees (C, H, W)."""
    with pytest.raises(ValueError, match=r"must be \(C, H, W\)"):
        normalize(np.zeros((4, 6), dtype=np.float32), mean=0.5, std=0.25)


@pytest.mark.parametrize(
    ("mean", "std", "expected"),
    [
        ([0.1, 0.2], [1.0, 1.0, 1.0], "mean must"),
        ([0.1, 0.2, 0.3], [1.0, 1.0], "std must"),
    ],
)
def test_normalize_channel_count_mismatch_raises(
    mean: list[float], std: list[float], expected: str
) -> None:
    image = np.zeros((3, 4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match=expected):
        normalize(image, mean=mean, std=std)


@pytest.mark.parametrize(
    ("first", "expected"),
    [
        (Resize(size=224), (800, 600)),  # 1/2 scale keeps 2x the shortest edge
        (Resize(size=(224, 224)), (800, 600)),
        (ResizeLongestEdge(size=256), (800, 600)),
        (Resize(size=448), (1600, 1200)),  # 1/2 scale would go below 2x
        (CenterCrop(size=(224, 224)), (1600, 1200)),  # no resize to go by
    ],
)
@pytest.mark.parametrize("orientation", [None, 1, 6])
def test_open_image_decodes_large_jpegs_at_a_reduced_scale(
    tmp_path: Path, first: Transform, expected: tuple[int, int], orientation: int | None
) -> None:
    path = tmp_path / "photo.jpeg"
    image = Image.new("RGB", (1600, 1200))
    if orientation is None:
        image.save(path)
    else:
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = orientation
        image.save(path, exif=exif)
    with Compose([ConvertToRGB(), first]).open_image(path) as image:
        assert image.size == (expected[::-1] if orientation == 6 else expected)


@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize(
    ("size", "unrotated_size", "rotated_size"),
    [
        ((64, 400), (800, 200), (800, 3200)),
        ((400, 64), (3200, 800), (200, 800)),
    ],
)
def test_open_image_rectangular_resize_respects_exif_orientation(
    tmp_path: Path,
    orientation: int,
    size: tuple[int, int],
    unrotated_size: tuple[int, int],
    rotated_size: tuple[int, int],
) -> None:
    path = tmp_path / "photo.jpeg"
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = orientation
    Image.new("RGB", (3200, 800)).save(path, exif=exif)
    processor = Compose.from_config(
        {
            "do_resize": True,
            "size": {"height": size[0], "width": size[1]},
            "do_rescale": False,
        }
    )

    with processor.open_image(path) as image:
        expected = rotated_size if orientation in (5, 6, 7, 8) else unrotated_size
        assert image.size == expected
        assert np.asarray(processor([image])).shape == (1, 3, *size)
