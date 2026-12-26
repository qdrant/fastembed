from enum import Enum
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
from numpy.typing import NDArray


class Device(str, Enum):
    CPU = "cpu"
    CUDA = "cuda"
    AUTO = "auto"


class ModelVariantWarning(UserWarning):
    """Another variant of the model suits the device it runs on better."""


PathInput: TypeAlias = str | Path

# Keep the public alias usable at runtime in both installations.
if TYPE_CHECKING or find_spec("PIL") is not None:
    from PIL import Image

    ImageInput: TypeAlias = PathInput | Image.Image
else:
    ImageInput = PathInput

OnnxProvider: TypeAlias = str | tuple[str, dict[Any, Any]]
NumpyArray: TypeAlias = (
    NDArray[np.float64]
    | NDArray[np.float32]
    | NDArray[np.float16]
    | NDArray[np.int8]
    | NDArray[np.int64]
    | NDArray[np.int32]
)
