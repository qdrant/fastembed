import math
from typing import Any

from PIL import ExifTags, Image, ImageOps

from fastembed.common.types import NumpyArray
from fastembed.image.transform.functional import (
    center_crop,
    convert_to_rgb,
    crop_ndarray,
    normalize,
    pad2square,
    pil2ndarray,
    rescale,
    resize,
    resize_longest_edge,
    resize_ndarray,
)


class Transform:
    def __call__(self, images: list[Any]) -> list[Image.Image] | list[NumpyArray]:
        raise NotImplementedError("Subclasses must implement this method")


class ConvertToRGB(Transform):
    def __call__(self, images: list[Image.Image]) -> list[Image.Image]:
        return [convert_to_rgb(image=image) for image in images]


class CenterCrop(Transform):
    def __init__(self, size: tuple[int, int]):
        self.size = size

    def __call__(self, images: list[Image.Image]) -> list[NumpyArray]:
        return [center_crop(image=image, size=self.size) for image in images]


class Normalize(Transform):
    def __init__(self, mean: float | list[float], std: float | list[float]):
        self.mean = mean
        self.std = std

    def __call__(  # type: ignore[override]
        self, images: list[NumpyArray] | list[list[NumpyArray]]
    ) -> list[NumpyArray] | list[list[NumpyArray]]:
        if images and isinstance(images[0], list):
            # Nested structure from ImageSplitter
            return [
                [normalize(image, mean=self.mean, std=self.std) for image in img_patches]  # type: ignore[arg-type]
                for img_patches in images
            ]
        else:
            # Flat structure (backward compatibility)
            return [normalize(image, mean=self.mean, std=self.std) for image in images]  # type: ignore[arg-type]


class Resize(Transform):
    def __init__(
        self,
        size: int | tuple[int, int],
        resample: Image.Resampling = Image.Resampling.BICUBIC,
    ):
        self.size = size
        self.resample = resample

    def __call__(self, images: list[Image.Image]) -> list[Image.Image]:
        return [resize(image, size=self.size, resample=self.resample) for image in images]


class Rescale(Transform):
    def __init__(self, scale: float = 1 / 255):
        self.scale = scale

    def __call__(  # type: ignore[override]
        self, images: list[NumpyArray] | list[list[NumpyArray]]
    ) -> list[NumpyArray] | list[list[NumpyArray]]:
        if images and isinstance(images[0], list):
            # Nested structure from ImageSplitter
            return [
                [rescale(image, scale=self.scale) for image in img_patches]  # type: ignore[arg-type]
                for img_patches in images
            ]
        else:
            # Flat structure (backward compatibility)
            return [rescale(image, scale=self.scale) for image in images]  # type: ignore[arg-type]


class PILtoNDarray(Transform):
    def __call__(self, images: list[Image.Image | NumpyArray]) -> list[NumpyArray]:
        return [pil2ndarray(image) for image in images]


class PadtoSquare(Transform):
    def __init__(
        self,
        size: int,
        fill_color: str | int | tuple[int, ...],
    ):
        self.size = size
        self.fill_color = fill_color

    def __call__(self, images: list[Image.Image]) -> list[Image.Image]:
        return [
            pad2square(image=image, size=self.size, fill_color=self.fill_color) for image in images
        ]


class ResizeAndPad(Transform):
    """Resize the longest edge to size and center the image on a square canvas."""

    def __init__(
        self,
        size: int,
        fill_color: str | int | list[int] | tuple[int, ...] = 0,
        resample: Image.Resampling = Image.Resampling.BICUBIC,
    ):
        self.size = size
        self.fill_color = fill_color
        self.resample = resample

    def __call__(self, images: list[Image.Image]) -> list[Image.Image]:
        result = []
        for image in images:
            width, height = image.size
            ratio = max(width / self.size, height / self.size)
            # Jina rounds to the nearest pixel, without Idefics3's even-size adjustment.
            resized = image.resize(
                (max(1, round(width / ratio)), max(1, round(height / ratio))), self.resample
            )
            if resized.size == (self.size, self.size):
                result.append(resized)
                continue
            left = (self.size - resized.width) // 2
            top = (self.size - resized.height) // 2
            channels = len(resized.getbands())
            fill_color = self.fill_color
            if isinstance(fill_color, int) and channels > 1:
                fill_color = (fill_color,) * channels
            elif isinstance(fill_color, (list, tuple)):
                fill_color = tuple(fill_color)
                if len(fill_color) == 1:
                    fill_color *= channels
                elif len(fill_color) != channels:
                    raise ValueError(f"fill_color must have 1 or {channels} values")
            padded = ImageOps.expand(
                resized,
                (left, top, self.size - resized.width - left, self.size - resized.height - top),
                fill=fill_color,
            )
            result.append(padded)
        return result


class ResizeLongestEdge(Transform):
    """Resize images so the longest edge equals target size, preserving aspect ratio."""

    def __init__(
        self,
        size: int,
        resample: Image.Resampling = Image.Resampling.LANCZOS,
    ):
        self.size = size
        self.resample = resample

    def __call__(self, images: list[Image.Image]) -> list[Image.Image]:
        return [resize_longest_edge(image, self.size, self.resample) for image in images]


class ResizeForVisionEncoder(Transform):
    """
    Resize both dimensions to be multiples of vision_encoder_max_size.
    Preserves aspect ratio approximately.
    Works on numpy arrays in (C, H, W) format.
    """

    def __init__(
        self,
        max_size: int,
        resample: Image.Resampling = Image.Resampling.LANCZOS,
    ):
        self.max_size = max_size
        self.resample = resample

    def __call__(self, images: list[NumpyArray]) -> list[NumpyArray]:
        result = []
        for image in images:
            # Assume (C, H, W) format
            _, height, width = image.shape

            aspect_ratio = width / height

            if width >= height:
                # Calculate new width as multiple of max_size
                new_width = math.ceil(width / self.max_size) * self.max_size
                new_height = int(new_width / aspect_ratio)
                new_height = math.ceil(new_height / self.max_size) * self.max_size
            else:
                # Calculate new height as multiple of max_size
                new_height = math.ceil(height / self.max_size) * self.max_size
                new_width = int(new_height * aspect_ratio)
                new_width = math.ceil(new_width / self.max_size) * self.max_size

            # Resize using the ndarray resize function
            resized = resize_ndarray(
                image,
                size=(new_width, new_height),  # PIL expects (width, height)
                resample=self.resample,
                channel_first=True,
            )
            result.append(resized)

        return result


class ImageSplitter(Transform):
    """
    Split images into grid of patches plus a global view.

    If image dimensions exceed max_size:
    - Divide into ceil(H/max_size) x ceil(W/max_size) patches
    - Each patch is cropped from the image
    - Add a global view (original resized to max_size x max_size)

    If image is smaller than max_size:
    - Return single image unchanged

    Works on numpy arrays in (C, H, W) format.
    """

    def __init__(
        self,
        max_size: int,
        resample: Image.Resampling = Image.Resampling.LANCZOS,
    ):
        self.max_size = max_size
        self.resample = resample

    def __call__(self, images: list[NumpyArray]) -> list[list[NumpyArray]]:  # type: ignore[override]
        patches, _ = self.split_with_grid(images)
        return patches

    def split_with_grid(
        self, images: list[NumpyArray]
    ) -> tuple[list[list[NumpyArray]], list[tuple[int, int]]]:
        """Return patches and their (rows, cols), or (0, 0) for unsplit images."""
        result = []
        image_grid = []

        for image in images:
            # Assume (C, H, W) format
            _, height, width = image.shape
            max_height = max_width = self.max_size

            frames = []

            if height > max_height or width > max_width:
                # Calculate the number of splits needed
                num_splits_h = math.ceil(height / max_height)
                num_splits_w = math.ceil(width / max_width)
                image_grid.append((num_splits_h, num_splits_w))

                # Calculate optimal patch dimensions
                optimal_height = math.ceil(height / num_splits_h)
                optimal_width = math.ceil(width / num_splits_w)

                # Generate patches in grid order (row by row)
                for r in range(num_splits_h):
                    for c in range(num_splits_w):
                        # Calculate crop coordinates
                        start_x = c * optimal_width
                        start_y = r * optimal_height
                        end_x = min(start_x + optimal_width, width)
                        end_y = min(start_y + optimal_height, height)

                        # Crop the patch
                        cropped = crop_ndarray(
                            image, x1=start_x, y1=start_y, x2=end_x, y2=end_y, channel_first=True
                        )
                        frames.append(cropped)

                # Add global view (resized to max_size x max_size)
                global_view = resize_ndarray(
                    image,
                    size=(max_width, max_height),  # PIL expects (width, height)
                    resample=self.resample,
                    channel_first=True,
                )
                frames.append(global_view)
            else:
                # Image is small enough, no splitting needed
                image_grid.append((0, 0))
                frames.append(image)

            # Append (not extend) to preserve per-image grouping
            result.append(frames)

        return result, image_grid


class SquareResize(Transform):
    """
    Resize images to square dimensions (max_size x max_size).
    Works on numpy arrays in (C, H, W) format.
    """

    def __init__(
        self,
        size: int,
        resample: Image.Resampling = Image.Resampling.LANCZOS,
    ):
        self.size = size
        self.resample = resample

    def __call__(self, images: list[NumpyArray]) -> list[list[NumpyArray]]:  # type: ignore[override]
        return [
            [
                resize_ndarray(
                    image, size=(self.size, self.size), resample=self.resample, channel_first=True
                )
            ]
            for image in images
        ]


class Compose:
    # decode at least this many times the first resize's target, so that resize still
    # downsamples and antialiases as it does from the full image
    DRAFT_MARGIN = 2

    def __init__(self, transforms: list[Transform]):
        self.transforms = transforms

    def open_image(self, path: Any) -> Image.Image:
        """Open an image file; a JPEG is decoded at a lower resolution when the first resize
        would shrink it more than `DRAFT_MARGIN` times anyway, which skips most of the work of
        decoding a large photo."""
        image = Image.open(path)
        # The resize sees the EXIF-oriented axes, while draft needs the stored axes.
        swaps_axes = image.getexif().get(ExifTags.Base.Orientation) in (5, 6, 7, 8)
        size = self._draft_size(image.size[::-1] if swaps_axes else image.size)
        if size is not None:
            if swaps_axes:
                size = size[::-1]
            image.draft(image.mode, size)  # a no-op for formats other than JPEG
        # phone cameras store photos rotated, with an EXIF tag saying how to display them;
        # this loads the pixels, so it must come after draft
        ImageOps.exif_transpose(image, in_place=True)
        return image

    def _draft_size(self, size: tuple[int, int]) -> tuple[int, int] | None:
        """The smallest (width, height) the first resize can start from, None if it can't
        start from a smaller image."""
        transforms = [t for t in self.transforms if not isinstance(t, ConvertToRGB)]
        first = transforms[0] if transforms else None
        width, height = size
        if isinstance(first, Resize) and isinstance(first.size, tuple):
            target_height, target_width = first.size
            needed = (target_width * self.DRAFT_MARGIN, target_height * self.DRAFT_MARGIN)
        elif isinstance(first, Resize) and isinstance(first.size, int):
            scale = first.size * self.DRAFT_MARGIN / min(width, height)
            needed = (math.ceil(width * scale), math.ceil(height * scale))
        elif isinstance(first, ResizeLongestEdge):
            scale = first.size * self.DRAFT_MARGIN / max(width, height)
            needed = (math.ceil(width * scale), math.ceil(height * scale))
        else:
            return None
        if needed[0] >= width or needed[1] >= height:
            return None
        return needed

    def __call__(
        self,
        images: list[Image.Image] | list[NumpyArray],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> list[NumpyArray] | list[Image.Image]:
        """Apply transforms without changing their usual return type.

        If supplied, metadata["image_grid"] records (rows, cols) for each image,
        or (0, 0) for images that are not split.
        """
        if metadata is not None:
            metadata["image_grid"] = [(0, 0) for _ in images]
        for transform in self.transforms:
            if metadata is not None and isinstance(transform, ImageSplitter):
                images, metadata["image_grid"] = transform.split_with_grid(images)  # type: ignore[assignment,arg-type]
            else:
                images = transform(images)
        return images

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Compose":
        """Creates processor from a config dict.
        Args:
            config (dict[str, Any]): Configuration dictionary.

                Valid keys:
                    - do_resize
                    - resize_mode
                    - size
                    - fill_color
                    - do_center_crop
                    - crop_size
                    - do_rescale
                    - rescale_factor
                    - do_normalize
                    - image_mean
                    - mean
                    - image_std
                    - std
                    - resample
                    - interpolation
                Valid size keys (nested):
                    - {"height", "width"}
                    - {"shortest_edge"}
                    - {"longest_edge"}

        Returns:
            Compose: Image processor.
        """
        transforms: list[Transform] = []
        resize_before_rgb = config.get(
            "image_processor_type"
        ) == "JinaCLIPImageProcessor" and config.get("resize_mode") in ("longest", "squash")
        if not resize_before_rgb:
            cls._get_convert_to_rgb(transforms, config)
        cls._get_resize(transforms, config)
        cls._get_pad2square(transforms, config)
        cls._get_center_crop(transforms, config)
        if resize_before_rgb:
            # Keep alpha through resampling, as in Jina's reference transform.
            cls._get_convert_to_rgb(transforms, config)
        cls._get_pil2ndarray(transforms, config)
        cls._get_image_splitting(transforms, config)
        cls._get_rescale(transforms, config)
        cls._get_normalize(transforms, config)
        return cls(transforms=transforms)

    @staticmethod
    def _get_convert_to_rgb(transforms: list[Transform], config: dict[str, Any]) -> None:
        transforms.append(ConvertToRGB())

    @classmethod
    def _get_resize(cls, transforms: list[Transform], config: dict[str, Any]) -> None:
        mode = config.get("image_processor_type", "CLIPImageProcessor")
        if mode in ("CLIPImageProcessor", "SiglipImageProcessor"):
            if config.get("do_resize", False):
                size = config["size"]
                if isinstance(size, int):  # older CLIP configs store the shortest edge as an int
                    size = {"shortest_edge": size}
                if "shortest_edge" in size:
                    size = size["shortest_edge"]
                elif "height" in size and "width" in size:
                    size = (size["height"], size["width"])
                else:
                    raise ValueError(
                        "Size must contain either 'shortest_edge' or 'height' and 'width'."
                    )
                transforms.append(
                    Resize(
                        size=size,
                        resample=config.get("resample", Image.Resampling.BICUBIC),
                    )
                )
        elif mode == "ConvNextFeatureExtractor":
            # HF defaults do_resize to True for ConvNeXT; it also gates the coupled crop
            if not config.get("do_resize", True):
                return
            if "size" in config and "shortest_edge" not in config["size"]:
                raise ValueError(
                    f"Size dictionary must contain 'shortest_edge' key. Got {config['size'].keys()}"
                )
            shortest_edge = config["size"]["shortest_edge"]
            crop_pct = config.get("crop_pct", 0.875)
            if shortest_edge < 384:
                # maintain same ratio, resizing shortest edge to shortest_edge/crop_pct
                resize_shortest_edge = int(shortest_edge / crop_pct)
                transforms.append(
                    Resize(
                        size=resize_shortest_edge,
                        resample=config.get("resample", Image.Resampling.BICUBIC),
                    )
                )
                transforms.append(CenterCrop(size=(shortest_edge, shortest_edge)))
            else:
                transforms.append(
                    Resize(
                        size=(shortest_edge, shortest_edge),
                        resample=config.get("resample", Image.Resampling.BICUBIC),
                    )
                )
        elif mode == "JinaCLIPImageProcessor":
            interpolation = config.get("interpolation")
            if isinstance(interpolation, str):
                resample = cls._interpolation_resolver(interpolation)
            else:
                resample = interpolation if interpolation is not None else Image.Resampling.BICUBIC

            if "size" in config:
                resize_mode = config.get("resize_mode", "shortest")
                if resize_mode == "shortest":
                    transforms.append(
                        Resize(
                            size=config["size"],
                            resample=resample,
                        )
                    )
                elif resize_mode == "squash":
                    transforms.append(
                        Resize(size=(config["size"], config["size"]), resample=resample)
                    )
                elif resize_mode == "longest":
                    transforms.append(
                        ResizeAndPad(
                            size=config["size"],
                            fill_color=config.get("fill_color", 0),
                            resample=resample,
                        )
                    )
        elif mode == "Idefics3ImageProcessor":
            if config.get("do_resize", False):
                size = config.get("size", {})
                if "longest_edge" not in size:
                    raise ValueError(
                        "Size dictionary must contain 'longest_edge' key for Idefics3ImageProcessor"
                    )

                # Handle resample parameter - can be int enum or PIL.Image.Resampling
                resample = config.get("resample", Image.Resampling.LANCZOS)
                if isinstance(resample, int):
                    resample = Image.Resampling(resample)

                transforms.append(
                    ResizeLongestEdge(
                        size=size["longest_edge"],
                        resample=resample,
                    )
                )
        else:
            raise ValueError(f"Preprocessor {mode} is not supported")

    @staticmethod
    def _get_center_crop(transforms: list[Transform], config: dict[str, Any]) -> None:
        mode = config.get("image_processor_type", "CLIPImageProcessor")
        if mode in ("CLIPImageProcessor", "SiglipImageProcessor"):
            if config.get("do_center_crop", False):
                crop_size_raw = config["crop_size"]
                crop_size: tuple[int, int]
                if isinstance(crop_size_raw, int):
                    crop_size = (crop_size_raw, crop_size_raw)
                elif isinstance(crop_size_raw, dict):
                    crop_size = (crop_size_raw["height"], crop_size_raw["width"])
                else:
                    raise ValueError(f"Invalid crop size: {crop_size_raw}")
                transforms.append(CenterCrop(size=crop_size))
        elif (
            mode == "ConvNextFeatureExtractor"
            or mode == "JinaCLIPImageProcessor"
            or mode == "Idefics3ImageProcessor"
        ):
            pass
        else:
            raise ValueError(f"Preprocessor {mode} is not supported")

    @staticmethod
    def _get_pil2ndarray(transforms: list[Transform], config: dict[str, Any]) -> None:
        transforms.append(PILtoNDarray())

    @classmethod
    def _get_image_splitting(cls, transforms: list[Transform], config: dict[str, Any]) -> None:
        """
        Add image splitting transforms for Idefics3.
        Handles conditional logic: splitting vs square resize.
        Must be called AFTER PILtoNDarray.
        """
        mode = config.get("image_processor_type", "CLIPImageProcessor")

        if mode == "Idefics3ImageProcessor":
            do_splitting = config.get("do_image_splitting", False)
            max_size = config.get("max_image_size", {}).get("longest_edge", 512)
            resample = config.get("resample", Image.Resampling.LANCZOS)
            if isinstance(resample, int):
                resample = Image.Resampling(resample)

            if do_splitting:
                transforms.append(ResizeForVisionEncoder(max_size, resample))
                transforms.append(ImageSplitter(max_size, resample))
            else:
                transforms.append(SquareResize(max_size, resample))

    @staticmethod
    def _get_rescale(transforms: list[Transform], config: dict[str, Any]) -> None:
        if config.get("do_rescale", True):
            rescale_factor = config.get("rescale_factor", 1 / 255)
            transforms.append(Rescale(scale=rescale_factor))

    @staticmethod
    def _get_normalize(transforms: list[Transform], config: dict[str, Any]) -> None:
        if config.get("do_normalize", False):
            transforms.append(Normalize(mean=config["image_mean"], std=config["image_std"]))
        elif "mean" in config and "std" in config:
            transforms.append(Normalize(mean=config["mean"], std=config["std"]))

    @staticmethod
    def _get_pad2square(transforms: list[Transform], config: dict[str, Any]) -> None:
        mode = config.get("image_processor_type", "CLIPImageProcessor")
        if mode == "CLIPImageProcessor" or mode == "ConvNextFeatureExtractor":
            pass
        elif mode == "JinaCLIPImageProcessor" and config.get("resize_mode") not in (
            "longest",
            "squash",
        ):
            transforms.append(
                PadtoSquare(
                    size=config["size"],
                    fill_color=config.get("fill_color", 0),
                )
            )

    @staticmethod
    def _interpolation_resolver(resample: str | None = None) -> Image.Resampling:
        interpolation_map = {
            "nearest": Image.Resampling.NEAREST,
            "lanczos": Image.Resampling.LANCZOS,
            "bilinear": Image.Resampling.BILINEAR,
            "bicubic": Image.Resampling.BICUBIC,
            "box": Image.Resampling.BOX,
            "hamming": Image.Resampling.HAMMING,
        }

        if resample and (method := interpolation_map.get(resample.lower())) is not None:
            return method

        raise ValueError(f"Unknown interpolation method: {resample}")
