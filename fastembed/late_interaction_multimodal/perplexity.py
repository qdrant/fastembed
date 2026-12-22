import json
from collections.abc import Iterable, Sequence
from copy import copy
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from tokenizers import Encoding

from fastembed.common import ImageInput, OnnxProvider
from fastembed.common.model_description import DenseModelDescription, ModelSource
from fastembed.common.onnx_model import OnnxModel, OnnxOutputContext
from fastembed.common.types import Device, NumpyArray
from fastembed.common.utils import define_cache_dir, iter_batch
from fastembed.late_interaction_multimodal.late_interaction_multimodal_embedding_base import (
    LateInteractionMultimodalEmbeddingBase,
)
from fastembed.late_interaction_multimodal.onnx_multimodal_model import (
    ImageEmbeddingWorker,
    OnnxMultimodalModel,
    TextEmbeddingWorker,
)
from fastembed.late_interaction_multimodal.perplexity_preprocessor import PerplexityImageProcessor

_EMBED_TOKENS = "onnx/embed_tokens.onnx"
_VISION_ENCODER = "onnx/vision_encoder.onnx"
# Keep synchronization outside model state so lazy instances remain pickleable.
_TOKENIZER_INIT_LOCK = Lock()
_PERPLEXITY_FILES = [
    _EMBED_TOKENS,
    _VISION_ENCODER,
    "pplx_onnx_config.json",
    "processor_config.json",
    "sentence_bert_config.json",
]

supported_perplexity_models: list[DenseModelDescription] = [
    DenseModelDescription(
        model="perplexity-ai/pplx-embed-v2-late-0.6b",
        dim=128,
        description="Perplexity's multilingual late-interaction model for text and images, 2026.",
        license="mit",
        size_in_GB=2.38,
        sources=ModelSource(hf="nicolasembleton/pplx-embed-v2-late-0.6b-ONNX"),
        model_file="onnx/text_model.onnx",
        additional_files=_PERPLEXITY_FILES,
    ),
    DenseModelDescription(
        model="perplexity-ai/pplx-embed-v2-late-9b",
        dim=128,
        description="Perplexity's multilingual late-interaction model for text and images, 2026.",
        license="mit",
        size_in_GB=33.59,
        sources=ModelSource(hf="ai-babai/pplx-embed-v2-late-9b-onnx"),
        model_file="onnx/text_model.onnx",
        additional_files=[
            *_PERPLEXITY_FILES,
            "onnx/embed_tokens.onnx_data",
            "onnx/vision_encoder.onnx.data",
            "onnx/text_model.onnx.data",
        ],
    ),
]


def _with_cuda_device(provider: OnnxProvider, device_id: int) -> OnnxProvider:
    name, options = (provider, {}) if isinstance(provider, str) else provider
    if name == "CUDAExecutionProvider":
        return name, {**options, "device_id": device_id}
    return provider


class PerplexityLate(LateInteractionMultimodalEmbeddingBase, OnnxMultimodalModel[NumpyArray]):
    def __init__(
        self,
        model_name: str,
        cache_dir: str | None = None,
        threads: int | None = None,
        providers: Sequence[OnnxProvider] | None = None,
        cuda: bool | Device = Device.AUTO,
        device_ids: list[int] | None = None,
        lazy_load: bool = False,
        device_id: int | None = None,
        specific_model_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name, cache_dir, threads, **kwargs)
        self.providers = providers
        self.cuda = cuda
        self.device_ids = device_ids
        self.device_id = (
            device_id if device_id is not None else (device_ids[0] if device_ids else None)
        )
        self._extra_session_options = self._select_exposed_session_options(kwargs)
        self._specific_model_path = specific_model_path
        self.model_description = self._get_model_description(model_name)
        self.cache_dir = str(define_cache_dir(cache_dir))
        self._model_dir = self.download_model(
            self.model_description,
            self.cache_dir,
            local_files_only=self._local_files_only,
            specific_model_path=specific_model_path,
        )

        with (self._model_dir / "pplx_onnx_config.json").open(encoding="utf-8") as file:
            config = json.load(file)
        self._query_template: str = config["query_template"]
        self._image_template: str = config["image_document_template"]
        self._image_token: str = config["image_token"]
        self._image_token_id: int = config["image_token_id"]
        self._skiplist = np.asarray(config["skiplist_token_ids"], dtype=np.int64)
        self._token_embeddings = OnnxModel[NumpyArray]()
        self._vision = OnnxModel[NumpyArray]()

        if not lazy_load:
            self.load_onnx_model()

    @classmethod
    def _list_supported_models(cls) -> list[DenseModelDescription]:
        return supported_perplexity_models

    def _ensure_tokenizer(self) -> None:
        # The base tokenizer alone does not mean the query tokenizer is ready.
        with _TOKENIZER_INIT_LOCK:
            if getattr(self, "_query_tokenizer", None) is None:
                self._load_tokenizer(model_dir=self._model_dir)

    def _load_tokenizer(self, model_dir: Path) -> None:
        super()._load_tokenizer(model_dir)
        assert self.tokenizer is not None
        with (model_dir / "sentence_bert_config.json").open(encoding="utf-8") as file:
            lengths = json.load(file)
        query_tokenizer = copy(self.tokenizer)
        query_tokenizer.enable_truncation(max_length=lengths["query_length"])
        self.tokenizer.enable_truncation(max_length=lengths["document_length"])
        self._query_tokenizer = query_tokenizer

    def load_onnx_model(self) -> None:
        # The exported vision and language graphs use ONNX IR version 10.
        if tuple(int(part) for part in ort.__version__.split(".")[:2]) < (1, 18):
            raise RuntimeError(
                f"Could not load {self.model_name}: it requires onnxruntime>=1.18, but "
                f"onnxruntime {ort.__version__} is installed. Please upgrade onnxruntime."
            )
        self._ensure_tokenizer()
        with (self._model_dir / "processor_config.json").open(encoding="utf-8") as file:
            self._image_processor = PerplexityImageProcessor(json.load(file)["image_processor"])

        providers = self.providers
        if providers is not None and (device_id := self.device_id) is not None:
            providers = [_with_cuda_device(provider, device_id) for provider in providers]

        # The export splits lookup, vision and language into separate sessions. Use the same
        # provider, session options and model cache handling for each.
        for model, model_file in (
            (self._token_embeddings, _EMBED_TOKENS),
            (self._vision, _VISION_ENCODER),
            (self, self.model_description.model_file),
        ):
            OnnxModel._load_onnx_model(
                model,
                model_dir=self._model_dir,
                model_file=model_file,
                threads=self.threads,
                providers=providers,
                cuda=self.cuda,
                device_id=self.device_id,
                extra_session_options=self._extra_session_options,
                additional_files=self.model_description.additional_files,
            )

    def tokenize(self, documents: list[str], **kwargs: Any) -> list[Encoding]:
        # The templates supply special tokens, and inference only needs IDs and masks.
        return self._query_tokenizer.encode_batch_fast(
            [self._query_template.format(text=text) for text in documents],
            add_special_tokens=False,
        )

    def token_count(
        self,
        texts: str | Iterable[str],
        batch_size: int = 1024,
        include_extension: bool = False,
        **kwargs: Any,
    ) -> int:
        self._ensure_tokenizer()
        texts = [texts] if isinstance(texts, str) else texts
        tokenize = self.tokenize if include_extension else self._query_tokenizer.encode_batch
        return sum(
            sum(encoding.attention_mask)
            for batch in iter_batch(texts, batch_size)
            for encoding in tokenize(batch)
        )

    def onnx_embed_text(self, documents: list[str], **kwargs: Any) -> OnnxOutputContext:
        _, mask, positions, embeddings = self._prepare_text_inputs(self.tokenize(documents))
        return self._project(embeddings, mask, positions, mask)

    def _prepare_text_inputs(
        self, tokens: list[Encoding]
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NumpyArray]:
        ids = np.asarray([encoding.ids for encoding in tokens], dtype=np.int64)
        mask = np.asarray([encoding.attention_mask for encoding in tokens], dtype=np.int64)
        positions = np.broadcast_to(
            np.arange(ids.shape[1], dtype=np.int64), (3, *ids.shape)
        ).copy()
        embeddings = self._token_embeddings._run_model_with_shrinkage(None, {"input_ids": ids})[0]
        return ids, mask, positions, embeddings

    @staticmethod
    def _set_image_positions(
        positions: NDArray[np.int64], image_tokens: NDArray[np.bool_], height: int, width: int
    ) -> None:
        # Qwen M-RoPE gives the vision span a shared time index and separate row/column indices.
        start = int(np.flatnonzero(image_tokens)[0])
        end = start + height * width
        positions[0, start:end] = start
        positions[1, start:end] = start + np.repeat(np.arange(height), width)
        positions[2, start:end] = start + np.tile(np.arange(width), height)
        positions[:, end:] -= height * width - max(height, width)

    def onnx_embed_image(self, images: list[ImageInput], **kwargs: Any) -> OnnxOutputContext:
        assert self.tokenizer is not None
        prompts = []
        grids = []
        features = []
        merge = self._image_processor.merge_size
        for image in images:
            pixels, grid = self._image_processor(image)
            features.append(
                self._vision._run_model_with_shrinkage(
                    None, {"pixel_values": pixels, "grid_thw": grid}
                )[0]
            )
            height, width = int(grid[0, 1]) // merge, int(grid[0, 2]) // merge
            grids.append((height, width))
            prompts.append(self._image_template.format(image=self._image_token * (height * width)))

        tokens = self.tokenizer.encode_batch_fast(prompts, add_special_tokens=False)
        ids, mask, positions, embeddings = self._prepare_text_inputs(tokens)
        for row, ((height, width), vision) in enumerate(zip(grids, features)):
            image_tokens = ids[row] == self._image_token_id
            embeddings[row, image_tokens] = vision
            self._set_image_positions(positions[:, row], image_tokens, height, width)
        return self._project(embeddings, mask, positions, mask * ~np.isin(ids, self._skiplist))

    def _project(
        self,
        embeddings: NumpyArray,
        mask: NDArray[np.int64],
        positions: NDArray[np.int64],
        output_mask: NDArray[np.int64],
    ) -> OnnxOutputContext:
        output = self._run_model_with_shrinkage(
            None, {"inputs_embeds": embeddings, "attention_mask": mask, "position_ids": positions}
        )[0]
        return OnnxOutputContext(model_output=output, attention_mask=output_mask)

    def _post_process_onnx_text_output(self, output: OnnxOutputContext) -> Iterable[NumpyArray]:
        assert output.attention_mask is not None
        for embedding, mask in zip(output.model_output, output.attention_mask):
            yield embedding[mask == 1]

    _post_process_onnx_image_output = _post_process_onnx_text_output

    def embed_text(
        self,
        documents: str | Iterable[str],
        batch_size: int = 256,
        parallel: int | None = None,
        **kwargs: Any,
    ) -> Iterable[NumpyArray]:
        kwargs.setdefault("device_id", self.device_id)
        yield from self._embed_documents(
            documents=documents, **self._batch_args(batch_size, parallel), **kwargs
        )

    def embed_image(
        self,
        images: ImageInput | Iterable[ImageInput],
        batch_size: int = 2,
        parallel: int | None = None,
        **kwargs: Any,
    ) -> Iterable[NumpyArray]:
        kwargs.setdefault("device_id", self.device_id)
        yield from self._embed_images(
            images=images, **self._batch_args(batch_size, parallel), **kwargs
        )

    def _batch_args(self, batch_size: int, parallel: int | None) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "cache_dir": str(self.cache_dir),
            "batch_size": batch_size,
            "parallel": parallel,
            "providers": self.providers,
            "cuda": self.cuda,
            "device_ids": self.device_ids,
            "local_files_only": self._local_files_only,
            "specific_model_path": self._specific_model_path,
            "extra_session_options": self._extra_session_options,
        }

    @classmethod
    def _get_text_worker_class(cls) -> type[TextEmbeddingWorker[NumpyArray]]:
        return PerplexityTextWorker

    @classmethod
    def _get_image_worker_class(cls) -> type[ImageEmbeddingWorker[NumpyArray]]:
        return PerplexityImageWorker


class PerplexityTextWorker(TextEmbeddingWorker[NumpyArray]):
    def init_embedding(self, model_name: str, cache_dir: str, **kwargs: Any) -> PerplexityLate:
        return PerplexityLate(model_name, cache_dir, threads=1, **kwargs)


class PerplexityImageWorker(ImageEmbeddingWorker[NumpyArray]):
    def init_embedding(self, model_name: str, cache_dir: str, **kwargs: Any) -> PerplexityLate:
        return PerplexityLate(model_name, cache_dir, threads=1, **kwargs)
