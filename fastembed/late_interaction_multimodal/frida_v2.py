import json
import math
from collections.abc import Iterable, Sequence
from functools import cached_property
from multiprocessing import get_all_start_methods
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageOps

from fastembed.common import ImageInput, OnnxProvider
from fastembed.common.model_description import DenseModelDescription, ModelSource
from fastembed.common.onnx_model import OnnxModel
from fastembed.common.preprocessor_utils import load_tokenizer
from fastembed.common.types import Device, NumpyArray
from fastembed.common.utils import available_core_count, define_cache_dir, iter_batch
from fastembed.late_interaction_multimodal.late_interaction_multimodal_embedding_base import (
    LateInteractionMultimodalEmbeddingBase,
)
from fastembed.parallel_processor import ParallelWorkerPool, Worker

_Modality = Literal["text", "image"]
_DIM = 128
# The exported vision graph materializes full attention over the patch grid.
_MAX_IMAGE_PATCHES = 2048
_IMAGE_PAD = "<|image_pad|>"
_CHAT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

_HF_REVISION = "e3c662e783841e48f86544a33ae5d800e50ff5f8"
_FRIDA_V2_MODEL = DenseModelDescription(
    model="frida-embeddings-v2-2b",
    dim=_DIM,
    description="FRIDA Embeddings V2, multilingual text-to-image late interaction, FP32.",
    license="mit",
    size_in_GB=8.87,
    sources=ModelSource(hf="ai-babai/FRIDA-Embeddings-V2-2B-visual-onnx"),
    model_file="text.onnx",
    additional_files=[
        "image.onnx",
        "weights.data",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ],
)


class _FridaProcessor:
    def __init__(self, snapshot: Path):
        self.snapshot = snapshot
        self.tokenizer, _ = load_tokenizer(snapshot)
        truncation = self.tokenizer.truncation
        assert truncation is not None, "load_tokenizer configures truncation"
        self.max_length: int = truncation["max_length"]
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.suffix_length = len(self.tokenizer.encode(_CHAT_SUFFIX, add_special_tokens=False).ids)

    @cached_property
    def image_config(self) -> dict[str, Any]:
        with (self.snapshot / "processor_config.json").open(encoding="utf-8") as file:
            config = json.load(file)["image_processor"]
        return config

    def _chat_inputs(self, content: str, *, truncate: bool) -> dict[str, NumpyArray]:
        # Single-user form of the original FRIDA chat template, with generation prompt.
        encoded = self.tokenizer.encode(
            f"<|im_start|>user\n{content.strip()}{_CHAT_SUFFIX}", add_special_tokens=False
        )
        ids, mask = encoded.ids, encoded.attention_mask
        if truncate and len(ids) > self.max_length:
            head = self.max_length - self.suffix_length
            ids = ids[:head] + ids[-self.suffix_length :]
            mask = mask[:head] + mask[-self.suffix_length :]
        return {
            "input_ids": np.array([ids], dtype=np.int64),
            "attention_mask": np.array([mask], dtype=np.int64),
        }

    def text(self, document: str) -> dict[str, NumpyArray]:
        return self._chat_inputs(document, truncate=True)

    def image(self, image: ImageInput) -> dict[str, NumpyArray]:
        if isinstance(image, Image.Image):
            pixels, grid = self._image_patches(image)
        else:
            with Image.open(image) as source:
                pixels, grid = self._image_patches(source)

        tokens = pixels.shape[0] // self.image_config["merge_size"] ** 2
        prompt = "<|vision_start|>" + _IMAGE_PAD * tokens + "<|vision_end|>"
        inputs = self._chat_inputs(prompt, truncate=False)
        image_id = self.tokenizer.token_to_id(_IMAGE_PAD)
        if image_id is None or np.count_nonzero(inputs["input_ids"] == image_id) != tokens:
            raise ValueError("FRIDA image placeholder count must match the merged patch grid")
        return {**inputs, "pixel_values": pixels, "image_grid_thw": grid}

    def _image_patches(self, image: Image.Image) -> tuple[NumpyArray, NumpyArray]:
        config = self.image_config
        patch = config["patch_size"]
        merge = config["merge_size"]
        temporal = config["temporal_patch_size"]
        height, width = _smart_resize(image.height, image.width, patch * merge, config["size"])
        num_patches = (height // patch) * (width // patch)
        if num_patches > _MAX_IMAGE_PATCHES:
            raise ValueError(
                f"FRIDA image would use {num_patches} vision patches, above the limit "
                f"of {_MAX_IMAGE_PATCHES}. Resize the input image before embedding."
            )
        oriented = ImageOps.exif_transpose(image)
        if oriented.size != image.size:
            height, width = width, height
        resized = oriented.convert("RGB").resize((width, height), config["resample"])
        pixels = (np.asarray(resized, dtype=np.float64) * config["rescale_factor"]).astype(
            np.float32
        )
        pixels -= np.asarray(config["image_mean"], dtype=np.float32)
        pixels /= np.asarray(config["image_std"], dtype=np.float32)

        grid_h, grid_w = height // patch, width // patch
        # The Qwen2-VL processor repeats a still frame and orders patches in spatial merge blocks.
        frames = np.repeat(pixels.transpose(2, 0, 1)[None], temporal, axis=0)
        patches = frames.reshape(
            temporal, 3, grid_h // merge, merge, patch, grid_w // merge, merge, patch
        )
        patches = patches.transpose(2, 5, 3, 6, 1, 0, 4, 7)
        return patches.reshape(grid_h * grid_w, -1), np.array(
            [[1, grid_h, grid_w]], dtype=np.int64
        )


def _smart_resize(height: int, width: int, factor: int, size: dict[str, int]) -> tuple[int, int]:
    if not min(height, width) or max(height, width) > 200 * min(height, width):
        raise ValueError("FRIDA requires nonempty images with aspect ratios at most 200:1")
    resized_h = round(height / factor) * factor
    resized_w = round(width / factor) * factor
    min_pixels, max_pixels = size["shortest_edge"], size["longest_edge"]
    if resized_h * resized_w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        return max(factor, math.floor(height / scale / factor) * factor), max(
            factor, math.floor(width / scale / factor) * factor
        )
    if resized_h * resized_w < min_pixels:
        scale = math.sqrt(height * width / min_pixels)
        return math.ceil(height / scale / factor) * factor, math.ceil(
            width / scale / factor
        ) * factor
    return resized_h, resized_w


def _with_cuda_device(provider: OnnxProvider, device_id: int) -> OnnxProvider:
    name, options = (provider, {}) if isinstance(provider, str) else provider
    if name == "CUDAExecutionProvider":
        return name, {**options, "device_id": device_id}
    return provider


class _FridaOnnx(OnnxModel[NumpyArray]):
    def __init__(
        self,
        snapshot: Path,
        modality: _Modality,
        processor: _FridaProcessor,
        providers: Sequence[OnnxProvider] | None = None,
        device_id: int | None = None,
        **session_options: Any,
    ):
        super().__init__()
        self.modality = modality
        self.processor = processor
        if providers is not None and device_id is not None:
            providers = [_with_cuda_device(provider, device_id) for provider in providers]
        self._load_onnx_model(
            snapshot,
            f"{modality}.onnx",
            additional_files=["weights.data"],
            providers=providers,
            device_id=device_id,
            **session_options,
        )

    def embed_batch(self, batch: Sequence[ImageInput]) -> Iterable[NumpyArray]:
        # Each graph invocation takes one sample. A worker batch groups independent calls.
        for item in batch:
            if self.modality == "text":
                assert isinstance(item, str)
                inputs = self.processor.text(item)
            else:
                inputs = self.processor.image(item)
            yield self._embed_one(inputs)

    def _embed_one(self, inputs: dict[str, NumpyArray]) -> NumpyArray:
        mask = inputs["attention_mask"]
        if mask.ndim != 2 or mask.shape[0] != 1 or mask.shape != inputs["input_ids"].shape:
            raise ValueError("FRIDA attention_mask must match input_ids with shape [1, sequence]")
        if not np.isin(mask, (0, 1)).all():
            raise ValueError("FRIDA attention_mask must be binary")
        if not mask.any():
            raise ValueError("FRIDA attention_mask must keep at least one token")
        vectors = self._run_model_with_shrinkage(["multivector_embeddings"], inputs)[0]
        if vectors.shape != (*mask.shape, _DIM) or vectors.dtype != np.float32:
            raise ValueError("FRIDA multivector_embeddings must be float32 [1, sequence, 128]")
        return vectors[0, mask[0] == 1]


class _FridaWorker(Worker):
    def __init__(self, model: _FridaOnnx):
        self.model = model
        self.model._shrink_arenas = False

    @classmethod
    def start(cls, snapshot: Path, modality: _Modality, **kwargs: Any) -> "_FridaWorker":
        return cls(_FridaOnnx(snapshot, modality, _FridaProcessor(snapshot), **kwargs))

    def process(
        self, items: Iterable[tuple[int, Sequence[ImageInput]]]
    ) -> Iterable[tuple[int, tuple[list[NumpyArray], str | None]]]:
        for index, batch in items:
            vectors: list[NumpyArray] = []
            error_message = None
            try:
                vectors.extend(self.model.embed_batch(batch))
            except ValueError as exc:
                # Preserve valid results before the first invalid input in this batch.
                error_message = str(exc)
            yield index, (vectors, error_message)


class FridaV2(LateInteractionMultimodalEmbeddingBase):
    def __init__(
        self,
        model_name: str,
        cache_dir: str | None = None,
        threads: int | None = None,
        providers: Sequence[OnnxProvider] | None = None,
        cuda: bool | Device = Device.AUTO,
        device_ids: list[int] | None = None,
        lazy_load: bool = False,
        specific_model_path: str | Path | None = None,
        device_id: int | None = None,
        **kwargs: Any,
    ):
        super().__init__(model_name, cache_dir, threads, **kwargs)
        self.cache_dir = str(define_cache_dir(cache_dir))
        self.snapshot = self.download_model(
            _FRIDA_V2_MODEL,
            self.cache_dir,
            specific_model_path=specific_model_path,
            local_files_only=self._local_files_only,
            revision=_HF_REVISION,
        ).resolve()
        for filename in ("text.onnx", "image.onnx"):
            if not (self.snapshot / filename).is_file():
                raise FileNotFoundError(f"FRIDA snapshot is missing {self.snapshot / filename}")
        self.device_ids = device_ids
        self.device_id = device_ids[0] if device_id is None and device_ids else device_id
        self.cuda = cuda
        self.session_options: dict[str, Any] = {
            "threads": threads,
            "providers": providers,
            "extra_session_options": OnnxModel._select_exposed_session_options(kwargs),
        }
        if not lazy_load:
            _ = self._text_model, self._image_model

    @classmethod
    def _list_supported_models(cls) -> list[DenseModelDescription]:
        return [_FRIDA_V2_MODEL]

    @cached_property
    def _processor(self) -> _FridaProcessor:
        return _FridaProcessor(self.snapshot)

    @cached_property
    def _text_model(self) -> _FridaOnnx:
        return self._load("text")

    @cached_property
    def _image_model(self) -> _FridaOnnx:
        return self._load("image")

    def _load(self, modality: _Modality) -> _FridaOnnx:
        return _FridaOnnx(
            self.snapshot,
            modality,
            self._processor,
            cuda=self.cuda,
            device_id=self.device_id,
            **self.session_options,
        )

    def _embed(
        self,
        items: ImageInput | Iterable[ImageInput],
        modality: _Modality,
        batch_size: int,
        parallel: int | None,
    ) -> Iterable[NumpyArray]:
        if isinstance(items, (str, Path, Image.Image)):
            items = [items]
            parallel = None
        if isinstance(items, list) and len(items) < batch_size:
            parallel = None
        batches = iter_batch(items, batch_size)
        if parallel is None:
            for batch in batches:
                model = self._text_model if modality == "text" else self._image_model
                yield from model.embed_batch(batch)
            return

        pool = ParallelWorkerPool(
            num_workers=available_core_count() if parallel == 0 else parallel,
            worker=_FridaWorker,
            cuda=self.cuda,
            device_ids=self.device_ids,
            start_method="forkserver" if "forkserver" in get_all_start_methods() else "spawn",
        )
        for vectors, error_message in pool.ordered_map(
            batches,
            snapshot=self.snapshot,
            modality=modality,
            device_id=self.device_id,
            **self.session_options,
        ):
            yield from vectors
            if error_message is not None:
                raise ValueError(error_message)

    def embed_text(
        self,
        documents: str | Iterable[str],
        batch_size: int = 256,
        parallel: int | None = None,
        **kwargs: Any,
    ) -> Iterable[NumpyArray]:
        yield from self._embed(documents, "text", batch_size, parallel)

    def embed_image(
        self,
        images: ImageInput | Iterable[ImageInput],
        batch_size: int = 2,
        parallel: int | None = None,
        **kwargs: Any,
    ) -> Iterable[NumpyArray]:
        yield from self._embed(images, "image", batch_size, parallel)

    def token_count(
        self,
        texts: str | Iterable[str],
        batch_size: int = 1024,
        include_extension: bool = False,
        **kwargs: Any,
    ) -> int:
        texts = [texts] if isinstance(texts, str) else texts
        processor = self._processor
        if include_extension:
            return sum(
                processor.text(text)["input_ids"].size
                for batch in iter_batch(texts, batch_size)
                for text in batch
            )
        return sum(
            min(len(encoding.ids), processor.max_length)
            for batch in iter_batch(texts, batch_size)
            for encoding in processor.tokenizer.encode_batch_fast(batch, add_special_tokens=False)
        )
