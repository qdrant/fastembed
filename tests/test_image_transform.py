import json
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image, ImageOps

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


@pytest.mark.parametrize("portrait", [False, True])
def test_jina_squash_resizes_both_axes(portrait: bool) -> None:
    pixels = np.zeros((2, 4, 3), dtype=np.uint8)
    pixels[:, :, 0] = [0, 40, 80, 120]
    pixels[:, :, 1] = [[20], [220]]
    pixels[:, :, 2] = 11
    processor = Compose.from_config(
        {
            "image_processor_type": "JinaCLIPImageProcessor",
            "resize_mode": "squash",
            "size": 4,
            "interpolation": "bilinear",
            "do_rescale": False,
        }
    )

    result = processor([Image.fromarray(pixels.transpose(1, 0, 2) if portrait else pixels)])[0]

    expected = np.empty((3, 4, 4), dtype=np.uint8)
    expected[0] = [0, 40, 80, 120]
    expected[1] = [[20], [70], [170], [220]]
    expected[2] = 11
    np.testing.assert_array_equal(result, expected.transpose(0, 2, 1) if portrait else expected)


@pytest.mark.parametrize(
    ("image_size", "content_box"),
    [
        ((8, 2), (0, 1, 4, 2)),  # odd padding puts the extra pixel on the trailing side
        ((2, 8), (1, 0, 2, 4)),
        ((2, 1), (0, 1, 4, 3)),  # small images must also be resized
        ((1, 2), (1, 0, 3, 4)),
        ((8, 3), (0, 1, 4, 3)),  # 1.5 rounds up to two
        ((8, 5), (0, 1, 4, 3)),  # 2.5 rounds down to two
        ((4, 4), (0, 0, 4, 4)),
        ((8, 8), (0, 0, 4, 4)),
    ],
)
def test_jina_longest_resizes_and_centers_with_fill(
    tmp_path: Path, image_size: tuple[int, int], content_box: tuple[int, int, int, int]
) -> None:
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_processor_type": "JinaCLIPImageProcessor",
                "resize_mode": "longest",
                "size": 4,
                "fill_color": 17,
                "interpolation": "bilinear",
                "do_rescale": False,
            }
        )
    )
    processor = load_preprocessor(tmp_path)

    result = processor([Image.new("RGB", image_size, (80, 130, 190))])[0]

    expected = np.full((3, 4, 4), 17, dtype=np.uint8)
    left, top, right, bottom = content_box
    expected[:, top:bottom, left:right] = np.array([80, 130, 190])[:, None, None]
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("interpolation", ["bilinear", "bicubic", "nearest"])
def test_jina_longest_keeps_interpolation_and_batch_normalization(interpolation: str) -> None:
    pixels = np.arange(96, dtype=np.uint8).reshape(4, 8, 3)
    image = Image.fromarray(pixels)
    processor = Compose.from_config(
        {
            "image_processor_type": "JinaCLIPImageProcessor",
            "resize_mode": "longest",
            "size": 4,
            "fill_color": [12, 24, 36],
            "interpolation": interpolation,
            "mean": [0.5, 0.25, 0.0],
            "std": [0.5, 0.25, 1.0],
        }
    )

    result = np.stack(processor([image, image.copy()]))

    # The reference fits 8x4 into 4x2, then pads one row above and below.
    method = Image.Resampling[interpolation.upper()]
    expected = np.empty((4, 4, 3), dtype=np.uint8)
    expected[:] = [12, 24, 36]
    expected[1:3] = np.asarray(image.resize((4, 2), method))
    expected = expected.transpose(2, 0, 1).astype(np.float32) / 255
    expected = (expected - np.array([0.5, 0.25, 0])[:, None, None]) / np.array([0.5, 0.25, 1])[
        :, None, None
    ]
    assert result.shape == (2, 3, 4, 4)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, np.stack([expected, expected]), atol=1e-6)


@pytest.mark.parametrize("explicit_mode", [False, True])
def test_jina_shortest_keeps_center_crop(explicit_mode: bool) -> None:
    pixels = np.arange(96, dtype=np.uint8).reshape(4, 8, 3)
    config = {
        "image_processor_type": "JinaCLIPImageProcessor",
        "size": 4,
        "do_rescale": False,
    }
    if explicit_mode:
        config["resize_mode"] = "shortest"
    processor = Compose.from_config(config)

    result = processor([Image.fromarray(pixels)])[0]

    np.testing.assert_array_equal(result, pixels[:, 2:6].transpose(2, 0, 1))


@pytest.mark.parametrize("resize_mode", ["squash", "longest"])
def test_jina_resizes_rgba_before_converting_to_rgb(resize_mode: str) -> None:
    image = Image.new("RGBA", (2, 1))
    image.putdata([(255, 0, 0, 0), (0, 0, 255, 255)])
    processor = Compose.from_config(
        {
            "image_processor_type": "JinaCLIPImageProcessor",
            "resize_mode": resize_mode,
            "size": 4,
            "interpolation": "bilinear",
            "do_rescale": False,
        }
    )

    result = processor([image])[0]

    # Pillow resizes RGBA using premultiplied alpha: the transparent red cannot bleed.
    expected = np.zeros((3, 4, 4), dtype=np.uint8)
    if resize_mode == "squash":
        expected[2] = [0, 255, 255, 255]
    else:
        expected[2, 1:3] = [0, 255, 255, 255]
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "LA", "CMYK", "P", "1", "F"])
@pytest.mark.parametrize("resize_mode", ["squash", "longest"])
def test_jina_resize_converts_other_image_modes_after_resizing(
    mode: str, resize_mode: str
) -> None:
    pixels = np.arange(48, dtype=np.uint8).reshape(2, 8, 3)
    image = Image.fromarray(pixels).convert(mode)
    processor = Compose.from_config(
        {
            "image_processor_type": "JinaCLIPImageProcessor",
            "resize_mode": resize_mode,
            "size": 4,
            "fill_color": 17,
            "interpolation": "bilinear",
            "do_rescale": False,
        }
    )

    result = processor([image])[0]

    if resize_mode == "squash":
        expected = image.resize((4, 4), Image.Resampling.BILINEAR)
    else:
        expected = image.resize((4, 1), Image.Resampling.BILINEAR)
        channels = len(image.getbands())
        fill = (17,) * channels if channels > 1 else 17
        expected = ImageOps.expand(expected, (0, 1, 0, 2), fill=fill)
    np.testing.assert_array_equal(result, np.asarray(expected.convert("RGB")).transpose(2, 0, 1))


@pytest.mark.parametrize("explicit_mode", [False, True])
def test_jina_shortest_keeps_existing_rgba_conversion_order(explicit_mode: bool) -> None:
    image = Image.new("RGBA", (2, 1))
    image.putdata([(255, 0, 0, 0), (0, 0, 255, 255)])
    config = {
        "image_processor_type": "JinaCLIPImageProcessor",
        "size": 4,
        "interpolation": "bilinear",
        "do_rescale": False,
    }
    if explicit_mode:
        config["resize_mode"] = "shortest"

    result = Compose.from_config(config)([image])[0]

    expected = image.convert("RGB").resize((8, 4), Image.Resampling.BILINEAR).crop((2, 0, 6, 4))
    np.testing.assert_array_equal(result, np.asarray(expected).transpose(2, 0, 1))


@pytest.mark.parametrize("edge", [2, 4, 8])
def test_jina_longest_does_not_read_unused_fill_color(edge: int) -> None:
    processor = Compose.from_config(
        {
            "image_processor_type": "JinaCLIPImageProcessor",
            "resize_mode": "longest",
            "size": 4,
            "fill_color": [12, 24, 36],
            "interpolation": "bilinear",
            "do_rescale": False,
        }
    )

    result = np.stack(
        processor(
            [
                Image.new("RGBA", (edge, edge), (50, 100, 150, 255)),
                Image.new("RGB", (8, 2), (80, 130, 190)),
            ]
        )
    )

    expected = np.empty((2, 3, 4, 4), dtype=np.uint8)
    expected[0] = np.array([50, 100, 150])[:, None, None]
    expected[1] = np.array([12, 24, 36])[:, None, None]
    expected[1, :, 1] = np.array([80, 130, 190])[:, None]
    np.testing.assert_array_equal(result, expected)
