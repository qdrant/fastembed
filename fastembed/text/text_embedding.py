import warnings
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from typing import Any, ClassVar

from fastembed.common.model_description import DenseModelDescription, ModelSource, PoolingType
from fastembed.common.types import Device, NumpyArray, OnnxProvider
from fastembed.text.builtin_sentence_embedding import BuiltinSentenceEmbedding
from fastembed.text.clip_embedding import CLIPOnnxEmbedding
from fastembed.text.custom_text_embedding import CustomTextEmbedding
from fastembed.text.last_token_normalized_embedding import LastTokenNormalizedEmbedding
from fastembed.text.multitask_embedding import JinaEmbeddingV3
from fastembed.text.onnx_embedding import OnnxTextEmbedding
from fastembed.text.pooled_embedding import PooledEmbedding
from fastembed.text.pooled_normalized_embedding import PooledNormalizedEmbedding
from fastembed.text.siglip_embedding import SiglipOnnxTextEmbedding
from fastembed.text.static_embedding import SqrtTfStaticEmbedding, StaticTextEmbedding
from fastembed.text.text_embedding_base import TextEmbeddingBase


class TextEmbedding(TextEmbeddingBase):
    EMBEDDINGS_REGISTRY: ClassVar[list[type[TextEmbeddingBase]]] = [
        OnnxTextEmbedding,
        CLIPOnnxEmbedding,
        SiglipOnnxTextEmbedding,
        PooledNormalizedEmbedding,
        PooledEmbedding,
        JinaEmbeddingV3,
        BuiltinSentenceEmbedding,
        LastTokenNormalizedEmbedding,
        StaticTextEmbedding,
        SqrtTfStaticEmbedding,
        CustomTextEmbedding,
    ]

    @classmethod
    def list_supported_models(cls) -> list[dict[str, Any]]:
        """Lists the supported models.

        Returns:
            list[dict[str, Any]]: A list of dictionaries containing the model information.
        """
        return [asdict(model) for model in cls._list_supported_models()]

    @classmethod
    def _list_supported_models(cls) -> list[DenseModelDescription]:
        result: list[DenseModelDescription] = []
        for embedding in cls.EMBEDDINGS_REGISTRY:
            result.extend(embedding._list_supported_models())
        return result

    @classmethod
    def add_custom_model(
        cls,
        model: str,
        pooling: PoolingType,
        normalization: bool,
        sources: ModelSource,
        dim: int,
        model_file: str = "onnx/model.onnx",
        description: str = "",
        license: str = "",
        size_in_gb: float = 0.0,
        additional_files: list[str] | None = None,
        output_name: str | None = None,
        max_length: int | None = None,
    ) -> None:
        """Registers an ONNX text embedding model which is not in the list of supported models.

        Args:
            model (str): The name to register the model under, used as `model_name` later.
            pooling (PoolingType): How token embeddings are pooled into one embedding.
            normalization (bool): Whether embeddings are normalized to unit length.
            sources (ModelSource): Where the model files are downloaded from.
            dim (int): The size of the embeddings.
            model_file (str): The path of the ONNX file in the model repository.
            description (str): A description of the model.
            license (str): The license of the model.
            size_in_gb (float): The size of the model files.
            additional_files (list[str], optional): Other files the model needs, e.g. external
                ONNX data.
            output_name (str, optional): The ONNX output to read embeddings from, the first
                output by default.
            max_length (int, optional): Caps the number of tokens a text is truncated to. The
                limit from the model's tokenizer_config.json applies otherwise, and the cap can
                only lower it, e.g. to the sequence length the model was trained at.

        Raises:
            ValueError: If a model with this name is already registered, or `max_length` is not
                positive.
        """
        registered_models = cls._list_supported_models()
        for registered_model in registered_models:
            if model.lower() == registered_model.model.lower():
                raise ValueError(
                    f"Model {model} is already registered in TextEmbedding, if you still want to add this model, "
                    f"please use another model name"
                )

        CustomTextEmbedding.add_model(
            DenseModelDescription(
                model=model,
                sources=sources,
                dim=dim,
                model_file=model_file,
                description=description,
                license=license,
                size_in_GB=size_in_gb,
                additional_files=additional_files or [],
                max_length=max_length,
            ),
            pooling=pooling,
            normalization=normalization,
            output_name=output_name,
        )

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: str | None = None,
        threads: int | None = None,
        providers: Sequence[OnnxProvider] | None = None,
        cuda: bool | Device = Device.AUTO,
        device_ids: list[int] | None = None,
        lazy_load: bool = False,
        **kwargs: Any,
    ):
        """
        Args:
            model_name (str): The name of the model to use.
            cache_dir (str, optional): The path to the cache directory.
                Can be set using the `FASTEMBED_CACHE_PATH` env variable.
                Defaults to `fastembed_cache` in the system's temp directory.
            threads (int, optional): The number of threads single onnxruntime session can use.
            providers (Sequence[OnnxProvider], optional): The list of onnxruntime providers to use.
                Mutually exclusive with the `cuda` and `device_ids` arguments.
            cuda (Union[bool, Device], optional): Whether to use cuda for inference.
                Mutually exclusive with `providers`. Defaults to Device.AUTO.
            device_ids (list[int], optional): The list of device ids to use for data parallel
                processing in workers.
            lazy_load (bool, optional): Whether to load the model during class initialization or
                on demand. Defaults to False.
            **kwargs: Options passed on to the model class:
                local_files_only (bool): Only use the files in the cache, never download them.
                    Defaults to False.
                specific_model_path (str): A local directory with the model files to load
                    instead of downloading the model.
                enable_cpu_mem_arena (bool): For onnx models, whether onnxruntime uses its CPU
                    memory arena. Defaults to onnxruntime's own default.
                max_batch_tokens (int): For onnx models, the most padded tokens in a batch of
                    long texts; a batch still holds at most `batch_size` texts. Defaults to
                    2048, 0 turns the limit off.
                mmap (bool): For static models (minishlab potion), whether to memory-map the
                    embedding matrix instead of reading it into memory. Defaults to False.
                coreml_lengths (Sequence[int]): For CoreML, the token lengths to compile.
                    Longer texts run on the CPU, batched by `max_batch_tokens` as without
                    CoreML. Each length takes its own memory and load time, while more lengths
                    pad less. Lengths over the model's limit are replaced by the limit, e.g. 77
                    for CLIP. The constructor loads all of them, or with `lazy_load=True` each
                    on first use. Defaults to (64, 256, 512).
        """
        super().__init__(model_name, cache_dir, threads, **kwargs)
        if model_name.lower() == "jinaai/jina-embeddings-v2-base-de":
            warnings.warn(
                "The model 'jinaai/jina-embeddings-v2-base-de' used to run with fp16 model, but due to onnxruntime updates, now it runs with the original fp32 model.",
                UserWarning,
                stacklevel=2,
            )
        for EMBEDDING_MODEL_TYPE in self.EMBEDDINGS_REGISTRY:
            supported_models = EMBEDDING_MODEL_TYPE._list_supported_models()
            if any(model_name.lower() == model.model.lower() for model in supported_models):
                self.model = EMBEDDING_MODEL_TYPE(
                    model_name=model_name,
                    cache_dir=cache_dir,
                    threads=threads,
                    providers=providers,
                    cuda=cuda,
                    device_ids=device_ids,
                    lazy_load=lazy_load,
                    **kwargs,
                )
                return

        raise ValueError(
            f"Model {model_name} is not supported in TextEmbedding. "
            "Please check the supported models using `TextEmbedding.list_supported_models()`"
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

    def embed(
        self,
        documents: str | Iterable[str],
        batch_size: int = 256,
        parallel: int | None = None,
        **kwargs: Any,
    ) -> Iterable[NumpyArray]:
        """
        Encode a list of documents into list of embeddings.
        We use mean pooling with attention so that the model can handle variable-length inputs.

        Args:
            documents: Iterator of documents or single document to embed
            batch_size: Batch size for encoding -- higher values will use more memory, but be faster
            parallel:
                If > 1, data-parallel encoding will be used, recommended for offline encoding of large datasets.
                If 0, use all available cores.
                If None, don't use data-parallel processing, use default onnxruntime threading instead.
                Ignored with CoreML, which runs in this process.

        Returns:
            List of embeddings, one per document
        """
        yield from self.model.embed(documents, batch_size, parallel, **kwargs)

    def query_embed(self, query: str | Iterable[str], **kwargs: Any) -> Iterable[NumpyArray]:
        """
        Embeds queries

        Args:
            query (Union[str, Iterable[str]]): The query to embed, or an iterable e.g. list of queries.

        Returns:
            Iterable[NumpyArray]: The embeddings.
        """
        # This is model-specific, so that different models can have specialized implementations
        yield from self.model.query_embed(query, **kwargs)

    def passage_embed(self, texts: Iterable[str], **kwargs: Any) -> Iterable[NumpyArray]:
        """
        Embeds a list of text passages into a list of embeddings.

        Args:
            texts (Iterable[str]): The list of texts to embed.
            **kwargs: Additional keyword argument to pass to the embed method.

        Yields:
            Iterable[SparseEmbedding]: The sparse embeddings.
        """
        # This is model-specific, so that different models can have specialized implementations
        yield from self.model.passage_embed(texts, **kwargs)

    def warmup(self, lengths: Sequence[int] | None = None) -> None:
        """Loads the model and, for CoreML, loads `lengths` (all by default) up front, compiling
        them the first time. Without `lazy_load=True`, the constructor already loads them all.

        `lengths` must be among the model's CoreML lengths, after the model's limit applies.
        """
        self.model.warmup(lengths)

    def token_count(
        self, texts: str | Iterable[str], batch_size: int = 1024, **kwargs: Any
    ) -> int:
        """Returns the number of tokens in the texts.

        Args:
            texts (str | Iterable[str]): The list of texts to embed.
            batch_size (int): Batch size for encoding

        Returns:
            int: Sum of number of tokens in the texts.
        """
        return self.model.token_count(texts, batch_size=batch_size, **kwargs)
