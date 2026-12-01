import warnings
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from typing import Any, ClassVar

from fastembed.common import ImageInput, OnnxProvider
from fastembed.common.model_description import DenseModelDescription
from fastembed.common.types import Device, NumpyArray
from fastembed.late_interaction_multimodal.colmodernvbert import ColModernVBERT
from fastembed.late_interaction_multimodal.colpali import ColPali
from fastembed.late_interaction_multimodal.frida_v2 import FridaV2
from fastembed.late_interaction_multimodal.late_interaction_multimodal_embedding_base import (
    LateInteractionMultimodalEmbeddingBase,
)


class LateInteractionMultimodalEmbedding(LateInteractionMultimodalEmbeddingBase):
    """Embed text and images as token vectors for late-interaction retrieval.

    For local FRIDA V2 inference, use model_name="frida-embeddings-v2-2b"
    and pass specific_model_path with both ONNX graphs and the original processor files.
    """

    EMBEDDINGS_REGISTRY: ClassVar[list[type[LateInteractionMultimodalEmbeddingBase]]] = [
        ColPali,
        ColModernVBERT,
    ]

    @classmethod
    def list_supported_models(cls) -> list[dict[str, Any]]:
        """
        Lists the supported models.

        Returns:
            list[dict[str, Any]]: A list of dictionaries containing the model information.

            Example:
                ```
                [
                    {
                         "model": "Qdrant/colpali-v1.3-fp16",
                         "dim": 128,
                         "description": "Text embeddings, Unimodal (text), Aligned to image latent space, ColBERT-compatible, 512 tokens max, 2024.",
                         "license": "gemma",
                         "size_in_GB": 6.06,
                         "sources": {
                            "hf": "Qdrant/colpali-v1.3-fp16",
                         },
                         "additional_files": [
                            "model.onnx_data",
                         ],
                        "model_file": "model.onnx",
                    },
                ]
                ```
        """
        return [asdict(model) for model in cls._list_supported_models()]

    @classmethod
    def _list_supported_models(cls) -> list[DenseModelDescription]:
        result: list[DenseModelDescription] = []
        for embedding in cls.EMBEDDINGS_REGISTRY:
            result.extend(embedding._list_supported_models())
        return result

    def __init__(
        self,
        model_name: str,
        cache_dir: str | None = None,
        threads: int | None = None,
        providers: Sequence[OnnxProvider] | None = None,
        cuda: bool | Device = Device.AUTO,
        device_ids: list[int] | None = None,
        lazy_load: bool = False,
        **kwargs: Any,
    ):
        super().__init__(model_name, cache_dir, threads, **kwargs)
        model_key = model_name.lower()
        # keep for a couple of releases after the 2026-10 re-export of the model
        if model_key == "qdrant/colmodernvbert":
            warnings.warn(
                "The model 'Qdrant/colmodernvbert' has been updated: re-embed images that were "
                "embedded in batches with images of other aspect ratios.",
                UserWarning,
                stacklevel=2,
            )
        model_type: type[LateInteractionMultimodalEmbeddingBase]
        if model_key == FridaV2.MODEL_NAME:
            model_type = FridaV2
        else:
            for embedding_type in self.EMBEDDINGS_REGISTRY:
                if any(
                    model_key == model.model.lower()
                    for model in embedding_type._list_supported_models()
                ):
                    model_type = embedding_type
                    break
            else:
                raise ValueError(
                    f"Model {model_name} is not supported in LateInteractionMultimodalEmbedding."
                    "Please check the supported models using `LateInteractionMultimodalEmbedding.list_supported_models()`"
                )

        self.model = model_type(
            model_name,
            cache_dir,
            threads=threads,
            providers=providers,
            cuda=cuda,
            device_ids=device_ids,
            lazy_load=lazy_load,
            **kwargs,
        )

    @property
    def embedding_size(self) -> int:
        """Get the embedding size of the current model"""
        if self._embedding_size is None:
            self._embedding_size = self.get_embedding_size(self.model_name)
        return self._embedding_size

    @classmethod
    def get_embedding_size(cls, model_name: str) -> int:
        """Get the embedding size of the passed model

        Args:
            model_name (str): The name of the model to get embedding size for.

        Returns:
            int: The size of the embedding.

        Raises:
            ValueError: If the model name is not found in the supported models.
        """
        if model_name.lower() == FridaV2.MODEL_NAME:
            return FridaV2.DIM
        descriptions = cls._list_supported_models()
        embedding_size: int | None = None
        for description in descriptions:
            if description.model.lower() == model_name.lower():
                embedding_size = description.dim
                break
        if embedding_size is None:
            model_names = [description.model for description in descriptions]
            raise ValueError(
                f"Embedding size for model {model_name} was None. "
                f"Available model names: {model_names}"
            )
        return embedding_size

    def embed_text(
        self,
        documents: str | Iterable[str],
        batch_size: int = 256,
        parallel: int | None = None,
        **kwargs: Any,
    ) -> Iterable[NumpyArray]:
        """
        Encode a list of documents into list of embeddings.

        Args:
            documents: Iterator of documents or single document to embed
            batch_size: Batch size for encoding -- higher values will use more memory, but be faster
            parallel:
                If > 1, data-parallel encoding will be used, recommended for offline encoding of large datasets.
                If 0, use all available cores.
                If None, don't use data-parallel processing, use default onnxruntime threading instead.

        Returns:
            List of embeddings, one per document
        """
        yield from self.model.embed_text(documents, batch_size, parallel, **kwargs)

    def embed_image(
        self,
        images: ImageInput | Iterable[ImageInput],
        batch_size: int = 2,
        parallel: int | None = None,
        **kwargs: Any,
    ) -> Iterable[NumpyArray]:
        """
        Encode a list of images into list of embeddings.

        Args:
            images: Iterator of image paths or single image path to embed
            batch_size: Batch size for encoding -- higher values will use more memory, but be faster
            parallel:
                If > 1, data-parallel encoding will be used, recommended for offline encoding of large datasets.
                If 0, use all available cores.
                If None, don't use data-parallel processing, use default onnxruntime threading instead.

        Returns:
            List of embeddings, one per image
        """
        yield from self.model.embed_image(images, batch_size, parallel, **kwargs)

    def token_count(
        self,
        texts: str | Iterable[str],
        batch_size: int = 1024,
        include_extension: bool = False,
        **kwargs: Any,
    ) -> int:
        """Returns the number of tokens in the texts.

        Args:
            texts (str | Iterable[str]): The list of texts to embed.
            batch_size (int): Batch size for encoding
            include_extension (bool): Whether to include tokens added by preprocessing

        Returns:
            int: Sum of number of tokens in the texts.
        """
        return self.model.token_count(
            texts, batch_size=batch_size, include_extension=include_extension, **kwargs
        )
