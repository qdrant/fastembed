from collections.abc import Iterable
from typing import Any

import numpy as np

from fastembed.common.model_description import DenseModelDescription, ModelSource
from fastembed.common.onnx_model import OnnxOutputContext
from fastembed.common.types import NumpyArray
from fastembed.common.utils import mean_pooling, normalize
from fastembed.text.onnx_embedding import OnnxTextEmbedding, OnnxTextEmbeddingWorker

supported_pooled_tanh_normalized_models: list[DenseModelDescription] = [
    DenseModelDescription(
        model="perplexity-ai/pplx-embed-v1-0.6b",
        dim=1024,
        description=(
            "Text embeddings, Unimodal (text), multilingual, 32768 input tokens truncation, "
            "Prefixes for queries/documents: not necessary, 2026 year."
        ),
        license="mit",
        size_in_GB=2.4,
        sources=ModelSource(hf="perplexity-ai/pplx-embed-v1-0.6b"),
        model_file="onnx/model.onnx",
        additional_files=["onnx/model.onnx_data", "onnx/model.onnx_data_1"],
    ),
]


class PooledTanhNormalizedEmbedding(OnnxTextEmbedding):
    """Mean pooling followed by tanh and normalization.

    pplx-embed models are trained to produce tanh(mean pooling), which their reference
    implementation rounds to int8 and compares by cosine similarity.
    """

    @classmethod
    def _get_worker_class(cls) -> type[OnnxTextEmbeddingWorker]:
        return PooledTanhNormalizedEmbeddingWorker

    @classmethod
    def _list_supported_models(cls) -> list[DenseModelDescription]:
        """Lists the supported models.

        Returns:
            list[DenseModelDescription]: A list of DenseModelDescription objects containing the model information.
        """
        return supported_pooled_tanh_normalized_models

    def _post_process_onnx_output(
        self, output: OnnxOutputContext, **kwargs: Any
    ) -> Iterable[NumpyArray]:
        if output.attention_mask is None:
            raise ValueError("attention_mask must be provided for document post-processing")

        embeddings = output.model_output
        # mean pooling returns float64, embeddings keep the dtype of the model,
        # the cast goes after normalization to normalize in full precision
        pooled = np.tanh(mean_pooling(embeddings, output.attention_mask))
        return normalize(pooled).astype(embeddings.dtype, copy=False)


class PooledTanhNormalizedEmbeddingWorker(OnnxTextEmbeddingWorker):
    def init_embedding(
        self,
        model_name: str,
        cache_dir: str,
        **kwargs: Any,
    ) -> OnnxTextEmbedding:
        return PooledTanhNormalizedEmbedding(
            model_name=model_name,
            cache_dir=cache_dir,
            threads=1,
            **kwargs,
        )
