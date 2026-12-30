import importlib.metadata
import os
from typing import Any

# onnxruntime queues telemetry for Microsoft from its first import on; opt out before it.
# A user's own ORT_DISABLE_TELEMETRY (e.g. 0) is kept.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

from fastembed.common.types import ModelVariantWarning
from fastembed.image import ImageEmbedding
from fastembed.late_interaction import LateInteractionTextEmbedding
from fastembed.late_interaction_multimodal import LateInteractionMultimodalEmbedding
from fastembed.sparse import SparseEmbedding, SparseTextEmbedding
from fastembed.text import TextEmbedding

try:
    version = importlib.metadata.version("fastembed")
except importlib.metadata.PackageNotFoundError as _:
    version = importlib.metadata.version("fastembed-gpu")


def list_supported_models() -> dict[str, list[dict[str, Any]]]:
    """Lists the supported models of every model class.

    Returns:
        dict[str, list[dict[str, Any]]]: Each class's supported models, keyed by class name.
    """
    # imported here so that TextCrossEncoder is importable only from fastembed.rerank
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    model_classes = (
        TextEmbedding,
        SparseTextEmbedding,
        LateInteractionTextEmbedding,
        ImageEmbedding,
        LateInteractionMultimodalEmbedding,
        TextCrossEncoder,
    )
    return {
        model_class.__name__: model_class.list_supported_models() for model_class in model_classes
    }


__version__ = version
__all__ = [
    "ImageEmbedding",
    "LateInteractionMultimodalEmbedding",
    "LateInteractionTextEmbedding",
    "ModelVariantWarning",
    "SparseEmbedding",
    "SparseTextEmbedding",
    "TextEmbedding",
    "list_supported_models",
]
