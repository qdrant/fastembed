import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from fastembed.common import ImageInput


class PerplexityImageProcessor:
    def __init__(self, config: dict[str, Any]) -> None:
        self.patch_size: int = config["patch_size"]
        self.merge_size: int = config["merge_size"]
        self.temporal_patch_size: int = config["temporal_patch_size"]
        self.min_pixels: int = config["min_pixels"]
        self.max_pixels: int = config["max_pixels"]
        self.resample = Image.Resampling(config["resample"])
        self.rescale_factor: float = config["rescale_factor"]
        self.mean = np.asarray(config["image_mean"], dtype=np.float32)[:, None, None]
        self.std = np.asarray(config["image_std"], dtype=np.float32)[:, None, None]

    def _resize(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        if max(width, height) > 200 * min(width, height):
            raise ValueError("The image aspect ratio must be at most 200:1")
        factor = self.patch_size * self.merge_size
        resized_width = round(width / factor) * factor
        resized_height = round(height / factor) * factor
        area = resized_width * resized_height
        if area > self.max_pixels:
            scale = math.sqrt(self.max_pixels / (width * height))
            resized_width = max(factor, math.floor(width * scale / factor) * factor)
            resized_height = max(factor, math.floor(height * scale / factor) * factor)
        elif area < self.min_pixels:
            scale = math.sqrt(self.min_pixels / (width * height))
            resized_width = math.ceil(width * scale / factor) * factor
            resized_height = math.ceil(height * scale / factor) * factor
        return image.resize((resized_width, resized_height), self.resample)

    def __call__(self, image: ImageInput) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        if isinstance(image, (str, Path)):
            with Image.open(image) as source:
                image = ImageOps.exif_transpose(source)
        rgb = self._resize(image.convert("RGB"))
        pixels = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)
        pixels *= self.rescale_factor
        pixels -= self.mean
        pixels /= self.std

        patch = self.patch_size
        merge = self.merge_size
        grid_h, grid_w = rgb.height // patch, rgb.width // patch
        patches = pixels.reshape(3, grid_h // merge, merge, patch, grid_w // merge, merge, patch)
        # Group spatial neighbors before flattening each patch with its repeated temporal frame.
        patches = patches.transpose(1, 4, 2, 5, 0, 3, 6)
        patches = np.repeat(patches[..., None, :, :], self.temporal_patch_size, axis=-3)
        return patches.reshape(grid_h * grid_w, -1), np.array(
            [[1, grid_h, grid_w]], dtype=np.int64
        )
