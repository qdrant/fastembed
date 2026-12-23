import json
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image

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


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize(
    ("source_size", "target", "resized_size", "aligned_size"),
    [
        ((100, 60), 65, (65, 40), (128, 128)),
        ((60, 100), 65, (40, 65), (128, 128)),
        ((60, 60), 65, (65, 66), (128, 128)),
        ((10, 6), 65, (65, 40), (128, 128)),
        ((100, 60), 63, (63, 38), (64, 64)),
        ((60, 100), 63, (38, 63), (64, 64)),
        ((100, 60), 64, (64, 38), (64, 64)),
        ((60, 100), 64, (38, 64), (64, 64)),
        ((4096, 1), 65, (65, 1), (128, 64)),
        ((1, 4096), 65, (1, 65), (64, 128)),
        ((100, 60), 1, (1, 1), (64, 64)),
    ],
)
def test_idefics3_resize_target_matches_reference(
    tmp_path: Path,
    source_size: tuple[int, int],
    target: int,
    resized_size: tuple[int, int],
    aligned_size: tuple[int, int],
    split: bool,
) -> None:
    """Keep the configured edge, rounding only the computed edge as Idefics3 does."""
    width, height = source_size
    pixels = np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    resample = Image.Resampling.NEAREST
    assert ResizeLongestEdge(target, resample)([image])[0].size == resized_size

    config = {
        "image_processor_type": "Idefics3ImageProcessor",
        "do_resize": True,
        "size": {"longest_edge": target},
        "max_image_size": {"longest_edge": 64},
        "do_image_splitting": split,
        "resample": resample,
        "do_rescale": False,
    }
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(config), encoding="utf-8")

    processed = load_preprocessor(tmp_path)([image])

    # Sizes are worked examples of transformers' Idefics3 processor, not computed
    # through the helper under test. Pillow supplies the independent pixel reference.
    reference = image.resize(resized_size, resample)
    if split:
        reference = reference.resize(aligned_size, resample)
        columns, rows = aligned_size[0] // 64, aligned_size[1] // 64
        frames = [
            reference.crop((column * 64, row * 64, (column + 1) * 64, (row + 1) * 64))
            for row in range(rows)
            for column in range(columns)
        ]
        if columns * rows > 1:
            frames.append(reference.resize((64, 64), resample))
    else:
        frames = [reference.resize((64, 64), resample)]

    assert len(processed[0]) == len(frames)
    for actual, expected in zip(processed[0], frames, strict=True):
        np.testing.assert_array_equal(actual, np.asarray(expected).transpose(2, 0, 1))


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
