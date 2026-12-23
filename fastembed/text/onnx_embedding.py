import warnings
from collections.abc import Iterable, Sequence
from typing import Any

from fastembed.common.coreml import CoreMLMixin, requests_coreml
from fastembed.common.model_description import CoreMLModel, DenseModelDescription, ModelSource
from fastembed.common.onnx_model import OnnxOutputContext
from fastembed.common.types import Device, ModelVariantWarning, NumpyArray, OnnxProvider
from fastembed.common.utils import define_cache_dir, first_token_pooling, normalize
from fastembed.text.onnx_text_model import OnnxTextModel, TextEmbeddingWorker
from fastembed.text.text_embedding_base import TextEmbeddingBase

supported_onnx_models: list[DenseModelDescription] = [
    DenseModelDescription(
        model="BAAI/bge-base-en",
        dim=768,
        description=(
            "Text embeddings, Unimodal (text), English, 512 input tokens truncation, "
            "Prefixes for queries/documents: necessary, 2023 year."
        ),
        license="mit",
        size_in_GB=0.42,
        sources=ModelSource(
            hf="Qdrant/fast-bge-base-en",
            _deprecated_tar_struct=True,
        ),
        model_file="model_optimized.onnx",
        coreml=CoreMLModel(
            sources=ModelSource(hf="BAAI/bge-base-en"), model_file="onnx/model.onnx"
        ),
    ),
    DenseModelDescription(
        model="BAAI/bge-base-en-v1.5",
        dim=768,
        description=(
            "Text embeddings, Unimodal (text), English, 512 input tokens truncation, "
            "Prefixes for queries/documents: not so necessary, 2023 year."
        ),
        license="mit",
        size_in_GB=0.21,
        sources=ModelSource(
            hf="Qdrant/bge-base-en-v1.5-onnx-Q",
            _deprecated_tar_struct=True,
        ),
        model_file="model_optimized.onnx",
        coreml=CoreMLModel(
            sources=ModelSource(hf="BAAI/bge-base-en-v1.5"), model_file="onnx/model.onnx"
        ),
    ),
    DenseModelDescription(
        model="BAAI/bge-large-en-v1.5",
        dim=1024,
        description=(
            "Text embeddings, Unimodal (text), English, 512 input tokens truncation, "
            "Prefixes for queries/documents: not so necessary, 2023 year."
        ),
        license="mit",
        size_in_GB=1.20,
        sources=ModelSource(hf="Qdrant/bge-large-en-v1.5-onnx"),
        model_file="model.onnx",
        coreml=CoreMLModel(),
    ),
    DenseModelDescription(
        model="BAAI/bge-small-en",
        dim=384,
        description=(
            "Text embeddings, Unimodal (text), English, 512 input tokens truncation, "
            "Prefixes for queries/documents: necessary, 2023 year."
        ),
        license="mit",
        size_in_GB=0.13,
        sources=ModelSource(
            hf="Qdrant/bge-small-en",
            _deprecated_tar_struct=True,
        ),
        model_file="model_optimized.onnx",
        coreml=CoreMLModel(
            sources=ModelSource(hf="Xenova/bge-small-en"), model_file="onnx/model.onnx"
        ),
    ),
    DenseModelDescription(
        model="BAAI/bge-small-en-v1.5",
        dim=384,
        description=(
            "Text embeddings, Unimodal (text), English, 512 input tokens truncation, "
            "Prefixes for queries/documents: not so necessary, 2023 year."
        ),
        license="mit",
        size_in_GB=0.067,
        sources=ModelSource(hf="Qdrant/bge-small-en-v1.5-onnx-Q"),
        model_file="model_optimized.onnx",
        coreml=CoreMLModel(
            sources=ModelSource(hf="BAAI/bge-small-en-v1.5"), model_file="onnx/model.onnx"
        ),
    ),
    DenseModelDescription(
        model="BAAI/bge-small-zh-v1.5",
        dim=512,
        description=(
            "Text embeddings, Unimodal (text), Chinese, 512 input tokens truncation, "
            "Prefixes for queries/documents: not so necessary, 2023 year."
        ),
        license="mit",
        size_in_GB=0.09,
        sources=ModelSource(
            hf="Qdrant/bge-small-zh-v1.5",
            _deprecated_tar_struct=True,
        ),
        model_file="model_optimized.onnx",
        coreml=CoreMLModel(
            sources=ModelSource(hf="Xenova/bge-small-zh-v1.5"), model_file="onnx/model.onnx"
        ),
    ),
    DenseModelDescription(
        model="mixedbread-ai/mxbai-embed-large-v1",
        dim=1024,
        description=(
            "Text embeddings, Unimodal (text), English, 512 input tokens truncation, "
            "Prefixes for queries/documents: necessary, 2024 year."
        ),
        license="apache-2.0",
        size_in_GB=0.64,
        sources=ModelSource(hf="mixedbread-ai/mxbai-embed-large-v1"),
        model_file="onnx/model.onnx",
        coreml=CoreMLModel(),
    ),
    DenseModelDescription(
        model="snowflake/snowflake-arctic-embed-xs",
        dim=384,
        description=(
            "Text embeddings, Unimodal (text), English, 512 input tokens truncation, "
            "Prefixes for queries/documents: necessary, 2024 year."
        ),
        license="apache-2.0",
        size_in_GB=0.09,
        sources=ModelSource(hf="Snowflake/snowflake-arctic-embed-xs"),
        model_file="onnx/model.onnx",
        coreml=CoreMLModel(),
    ),
    DenseModelDescription(
        model="snowflake/snowflake-arctic-embed-s",
        dim=384,
        description=(
            "Text embeddings, Unimodal (text), English, 512 input tokens truncation, "
            "Prefixes for queries/documents: necessary, 2024 year."
        ),
        license="apache-2.0",
        size_in_GB=0.13,
        sources=ModelSource(hf="Snowflake/snowflake-arctic-embed-s"),
        model_file="onnx/model.onnx",
        coreml=CoreMLModel(),
    ),
    DenseModelDescription(
        model="snowflake/snowflake-arctic-embed-m",
        dim=768,
        description=(
            "Text embeddings, Unimodal (text), English, 512 input tokens truncation, "
            "Prefixes for queries/documents: necessary, 2024 year."
        ),
        license="apache-2.0",
        size_in_GB=0.43,
        sources=ModelSource(hf="Snowflake/snowflake-arctic-embed-m"),
        model_file="onnx/model.onnx",
        coreml=CoreMLModel(),
    ),
    DenseModelDescription(
        model="snowflake/snowflake-arctic-embed-m-long",
        dim=768,
        description=(
            "Text embeddings, Unimodal (text), English, 2048 input tokens truncation, "
            "Prefixes for queries/documents: necessary, 2024 year."
        ),
        license="apache-2.0",
        size_in_GB=0.54,
        sources=ModelSource(hf="Snowflake/snowflake-arctic-embed-m-long"),
        model_file="onnx/model.onnx",
    ),
    DenseModelDescription(
        model="snowflake/snowflake-arctic-embed-l",
        dim=1024,
        description=(
            "Text embeddings, Unimodal (text), English, 512 input tokens truncation, "
            "Prefixes for queries/documents: necessary, 2024 year."
        ),
        license="apache-2.0",
        size_in_GB=1.02,
        sources=ModelSource(hf="Snowflake/snowflake-arctic-embed-l"),
        model_file="onnx/model.onnx",
        coreml=CoreMLModel(),
    ),
    DenseModelDescription(
        model="jinaai/jina-clip-v1",
        dim=768,
        description=(
            "Text embeddings, Multimodal (text&image), English, Prefixes for queries/documents: "
            "not necessary, 2024 year"
        ),
        license="apache-2.0",
        size_in_GB=0.55,
        sources=ModelSource(hf="jinaai/jina-clip-v1"),
        model_file="onnx/text_model.onnx",
    ),
    DenseModelDescription(
        model="Qdrant/stella-en-400M-v5-doc-onnx",
        dim=1024,
        description=(
            "Text embeddings, Unimodal (text), English, 512 input tokens truncation, "
            "Document side of stella_en_400M_v5 only -- queries need its s2p_query prompt, "
            "Prefixes for queries/documents: necessary, 2026 year."
        ),
        license="mit",
        size_in_GB=1.75,
        sources=ModelSource(hf="Qdrant/stella-en-400M-v5-doc-onnx"),
        model_file="model.onnx",
    ),
    DenseModelDescription(
        model="Qdrant/polaris-embed-base-en-v1",
        dim=768,
        description=(
            "Text embeddings, Unimodal (text), English, 8192 input tokens truncation, "
            "Matryoshka embeddings (768, 512, 256 dimensions), "
            "Prefixes for queries/documents: not necessary, 2026 year."
        ),
        license="apache-2.0",
        size_in_GB=0.6,
        sources=ModelSource(hf="Qdrant/polaris-embed-base-en-v1"),
        model_file="onnx/model.onnx",
        coreml=CoreMLModel(),
    ),
    DenseModelDescription(
        model="Qdrant/polaris-embed-base-en-v1-Q",
        dim=768,
        description=(
            "Text embeddings, Unimodal (text), English, 8192 input tokens truncation, "
            "Matryoshka embeddings (768, 512, 256 dimensions), "
            "Prefixes for queries/documents: not necessary, int8 weights, 2026 year."
        ),
        license="apache-2.0",
        size_in_GB=0.25,
        sources=ModelSource(hf="Qdrant/polaris-embed-base-en-v1"),
        model_file="onnx/model_qint8.onnx",
    ),
    DenseModelDescription(
        model="divakantpandey/code-embed-v2",
        dim=1536,
        description=(
            "Code embeddings, Multilingual (Python, JS, TS, Go, Java, Ruby, PHP, SQL) and technical English, "
            "8192 input tokens truncation, Matryoshka dimensions (1536, 768, 512, 256, 128, 64), 2026 year."
        ),
        license="cc-by-nc-4.0",
        size_in_GB=0.14,
        sources=ModelSource(hf="divakantpandey/code-embed-v2"),
        model_file="model_optimized.onnx",
    ),
]


class OnnxTextEmbedding(
    CoreMLMixin[NumpyArray, DenseModelDescription], TextEmbeddingBase, OnnxTextModel[NumpyArray]
):
    """Implementation of the Flag Embedding model."""

    @classmethod
    def _list_supported_models(cls) -> list[DenseModelDescription]:
        """
        Lists the supported models.

        Returns:
            list[DenseModelDescription]: A list of DenseModelDescription objects containing the model information.
        """
        return supported_onnx_models

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: str | None = None,
        threads: int | None = None,
        providers: Sequence[OnnxProvider] | None = None,
        cuda: bool | Device = Device.AUTO,
        device_ids: list[int] | None = None,
        lazy_load: bool = False,
        device_id: int | None = None,
        specific_model_path: str | None = None,
        **kwargs: Any,
    ):
        """
        Args:
            model_name (str): The name of the model to use.
            cache_dir (str, optional): The path to the cache directory.
                                       Can be set using the `FASTEMBED_CACHE_PATH` env variable.
                                       Defaults to `fastembed_cache` in the system's temp directory.
            threads (int, optional): The number of threads single onnxruntime session can use. Defaults to None.
            providers (Optional[Sequence[OnnxProvider]], optional): The list of onnxruntime providers to use.
                Mutually exclusive with the `cuda` and `device_ids` arguments. Defaults to None.
            cuda (Union[bool, Device], optional): Whether to use cuda for inference. Mutually exclusive with `providers`
                Defaults to Device.AUTO.
            device_ids (Optional[list[int]], optional): The list of device ids to use for data parallel processing in
                workers. Should be used with `cuda` equals to `True`, `Device.AUTO` or `Device.CUDA`, mutually exclusive
                with `providers`. Defaults to None.
            lazy_load (bool, optional): Whether to load the model during class initialization or on demand.
                Should be set to True when using multiple-gpu and parallel encoding. Defaults to False.
            device_id (Optional[int], optional): The device id to use for loading the model in the worker process.
            specific_model_path (Optional[str], optional): The specific path to the onnx model dir if it should be imported from somewhere else

        Raises:
            ValueError: If the model_name is not in the format <org>/<model> e.g. BAAI/bge-base-en.
        """
        super().__init__(model_name, cache_dir, threads, **kwargs)
        self.providers = providers
        self.lazy_load = lazy_load
        self._extra_session_options = self._select_exposed_session_options(kwargs)
        self._max_batch_tokens = self._select_max_batch_tokens(kwargs)
        # List of device ids, that can be used for data parallel processing in workers
        self.device_ids = device_ids
        self.cuda = cuda

        # This device_id will be used if we need to load model in current process
        self.device_id: int | None = None
        if device_id is not None:
            self.device_id = device_id
        elif self.device_ids:
            self.device_id = self.device_ids[0]

        self.model_description = self._get_model_description(model_name)
        self.cache_dir = str(define_cache_dir(cache_dir))
        self._specific_model_path = specific_model_path
        self._model_dir = self.download_model(
            self.model_description,
            self.cache_dir,
            local_files_only=self._local_files_only,
            specific_model_path=self._specific_model_path,
        )
        self._init_coreml(kwargs.get("coreml_lengths"))

        if not self.lazy_load:
            self.load_onnx_model()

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
        yield from self._embed_documents(
            model_name=self.model_name,
            cache_dir=str(self.cache_dir),
            documents=documents,
            batch_size=batch_size,
            parallel=parallel,
            providers=self.providers,
            cuda=self.cuda,
            device_ids=self.device_ids,
            local_files_only=self._local_files_only,
            specific_model_path=self._specific_model_path,
            extra_session_options=self._extra_session_options,
            **kwargs,
        )

    @classmethod
    def _get_worker_class(cls) -> type["TextEmbeddingWorker[NumpyArray]"]:
        return OnnxTextEmbeddingWorker

    def _preprocess_onnx_input(
        self, onnx_input: dict[str, NumpyArray], **kwargs: Any
    ) -> dict[str, NumpyArray]:
        """
        Preprocess the onnx input.
        """
        return onnx_input

    def _post_process_onnx_output(
        self, output: OnnxOutputContext, **kwargs: Any
    ) -> Iterable[NumpyArray]:
        embeddings = output.model_output

        if embeddings.ndim == 3:  # (batch_size, seq_len, embedding_dim)
            processed_embeddings = first_token_pooling(embeddings, output.attention_mask)
        elif embeddings.ndim == 2:  # (batch_size, embedding_dim)
            processed_embeddings = embeddings
        else:
            raise ValueError(f"Unsupported embedding shape: {embeddings.shape}")
        return normalize(processed_embeddings)

    def load_onnx_model(self) -> None:
        if self._coreml_dir is not None:
            self._load_coreml_model()
            return
        self._load_onnx_model(
            model_dir=self._model_dir,
            model_file=self.model_description.model_file,
            threads=self.threads,
            providers=self.providers,
            cuda=self.cuda,
            device_id=self.device_id,
            extra_session_options=self._extra_session_options,
            additional_files=self.model_description.additional_files,
        )
        self._suggest_polaris_variant()

    def _suggest_polaris_variant(self) -> None:
        """Suggest the int8 Polaris model on the CPU and the fp32 one on the GPU."""
        fp32, int8 = "Qdrant/polaris-embed-base-en-v1", "Qdrant/polaris-embed-base-en-v1-Q"
        name = self.model_description.model
        if name not in (fp32, int8):
            return
        assert self.model is not None
        provider = self.model.get_providers()[0]
        if name == fp32 and provider == "CPUExecutionProvider":
            message = (
                f"{fp32} is running on the CPU. {int8} is a smaller int8 version that is often "
                "faster there."
            )
        elif name == int8 and provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider"):
            message = (
                f"{int8} is running on the GPU, where its int8 operations fall back to the CPU. "
                f"Use {fp32} instead."
            )
        elif name == int8 and requests_coreml(self.providers):
            message = f"To run Polaris on CoreML, use {fp32} instead of {int8}."
        else:
            return
        warnings.warn(
            f"{message}\nTo hide this warning: "
            'warnings.filterwarnings("ignore", category=fastembed.ModelVariantWarning)',
            ModelVariantWarning,
            stacklevel=5,
        )

    def token_count(
        self, texts: str | Iterable[str], batch_size: int = 1024, **kwargs: Any
    ) -> int:
        return self._token_count(texts, batch_size=batch_size, **kwargs)


class OnnxTextEmbeddingWorker(TextEmbeddingWorker[NumpyArray]):
    def init_embedding(
        self,
        model_name: str,
        cache_dir: str,
        **kwargs: Any,
    ) -> OnnxTextEmbedding:
        # the main process warns, and its warning filters don't reach the workers
        warnings.simplefilter("ignore", ModelVariantWarning)
        return OnnxTextEmbedding(
            model_name=model_name,
            cache_dir=cache_dir,
            threads=1,
            **kwargs,
        )
