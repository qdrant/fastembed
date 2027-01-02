from collections import deque
from collections.abc import Iterable, Sequence
from multiprocessing import get_all_start_methods
from pathlib import Path
from typing import Any, cast

import numpy as np
from tokenizers import Encoding

from fastembed.common._tokenizers_compat import CompatTokenizer
from fastembed.common.onnx_model import (
    EmbeddingWorker,
    OnnxModel,
    OnnxOutputContext,
    OnnxProvider,
)
from fastembed.common.preprocessor_utils import load_tokenizer
from fastembed.common.types import Device, NumpyArray
from fastembed.common.utils import TokenBatch, available_core_count, iter_batch, restore_order
from fastembed.parallel_processor import ParallelWorkerPool


class OnnxCrossEncoderModel(OnnxModel[float]):
    ONNX_OUTPUT_NAMES: list[str] | None = None

    @classmethod
    def _get_worker_class(cls) -> type["TextRerankerWorker"]:
        raise NotImplementedError("Subclasses must implement this method")

    def _load_onnx_model(
        self,
        model_dir: Path,
        model_file: str,
        threads: int | None,
        providers: Sequence[OnnxProvider] | None = None,
        cuda: bool | Device = Device.AUTO,
        device_id: int | None = None,
        extra_session_options: dict[str, Any] | None = None,
        additional_files: list[str] | None = None,
    ) -> None:
        super()._load_onnx_model(
            model_dir=model_dir,
            model_file=model_file,
            threads=threads,
            providers=providers,
            cuda=cuda,
            device_id=device_id,
            extra_session_options=extra_session_options,
            additional_files=additional_files,
        )
        self._ensure_tokenizer()
        assert self.tokenizer is not None

    def _load_tokenizer(self, model_dir: Path) -> None:
        self.tokenizer, _ = load_tokenizer(model_dir=model_dir)

    def _ensure_tokenizer(self) -> None:
        """Load the tokenizer if it has not been loaded yet, leaving the onnx model alone.

        Tokenizer files are lightweight, so counting tokens does not have to resolve
        `lazy_load` into a full onnx session.
        """
        if getattr(self, "tokenizer", None) is None:
            self._load_tokenizer(model_dir=self._model_dir)

    def tokenize(self, pairs: list[tuple[str, str]], **_: Any) -> list[Encoding]:
        return self.tokenizer.encode_batch(pairs)  # type: ignore[union-attr]

    def _batch_tokenizer(self) -> CompatTokenizer | None:
        """The tokenizer `onnx_embed_pairs` encodes pairs with, None if it does more than that."""
        own = (
            type(self).tokenize is OnnxCrossEncoderModel.tokenize
            and type(self).onnx_embed_pairs is OnnxCrossEncoderModel.onnx_embed_pairs
        )
        return self.tokenizer if own else None

    def _build_onnx_input(
        self, tokenized_input: list[Encoding] | TokenBatch
    ) -> dict[str, NumpyArray]:
        input_names: set[str] = {node.name for node in self.model.get_inputs()}  # type: ignore[union-attr]
        if isinstance(tokenized_input, TokenBatch):
            input_ids, attention_mask, type_ids = tokenized_input.pad()
        else:
            input_ids = np.array([enc.ids for enc in tokenized_input], dtype=np.int64)
            attention_mask = np.array(
                [enc.attention_mask for enc in tokenized_input], dtype=np.int64
            )
            type_ids = np.array([enc.type_ids for enc in tokenized_input], dtype=np.int64)
        inputs: dict[str, NumpyArray] = {"input_ids": input_ids}
        if "token_type_ids" in input_names and type_ids is not None:
            inputs["token_type_ids"] = type_ids
        if "attention_mask" in input_names:
            inputs["attention_mask"] = attention_mask
        return inputs

    def onnx_embed(self, query: str, documents: list[str], **kwargs: Any) -> OnnxOutputContext:
        pairs = [(query, doc) for doc in documents]
        return self.onnx_embed_pairs(pairs, **kwargs)

    def onnx_embed_pairs(
        self, pairs: list[tuple[str, str]] | TokenBatch, **kwargs: Any
    ) -> OnnxOutputContext:
        tokenized_input = (
            pairs if isinstance(pairs, TokenBatch) else self.tokenize(pairs, **kwargs)
        )
        inputs = self._build_onnx_input(tokenized_input)
        onnx_input = self._preprocess_onnx_input(inputs, **kwargs)
        outputs = self._run_model_with_shrinkage(self.ONNX_OUTPUT_NAMES, onnx_input)
        relevant_output = outputs[0]
        scores: NumpyArray = relevant_output[:, 0]
        return OnnxOutputContext(model_output=scores)

    def _rerank_documents(
        self, query: str, documents: Iterable[str], batch_size: int, **kwargs: Any
    ) -> Iterable[float]:
        if not hasattr(self, "model") or self.model is None:
            self.load_onnx_model()
        if isinstance(documents, list) and len(documents) == 1:
            # one pair needs no length sorting or windows
            self._run_state().defer_shrinkage = False
            yield from self._post_process_onnx_output(
                self.onnx_embed_pairs([(query, documents[0])], **kwargs)
            )
            return
        yield from restore_order(
            (indices, self._post_process_onnx_output(self.onnx_embed_pairs(batch, **kwargs)))
            for indices, batch in self._length_sorted_batches(
                ((query, doc) for doc in documents),
                batch_size,
                self._token_counts,
                self._batch_tokenizer(),
                type_ids=True,
            )
        )

    def _rerank_pairs(
        self,
        model_name: str,
        cache_dir: str,
        pairs: Iterable[tuple[str, str]],
        batch_size: int,
        parallel: int | None = None,
        providers: Sequence[OnnxProvider] | None = None,
        cuda: bool | Device = Device.AUTO,
        device_ids: list[int] | None = None,
        local_files_only: bool = False,
        specific_model_path: str | None = None,
        extra_session_options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Iterable[float]:
        parallel = self._resolve_parallel(parallel)
        is_small = False

        if isinstance(pairs, tuple):
            # a single (query, document) pair is a tuple of two strings,
            # while a tuple of pairs is just another sequence of pairs
            if len(pairs) == 2 and all(isinstance(item, str) for item in pairs):
                pairs = [cast(tuple[str, str], pairs)]
                is_small = True
            else:
                pairs = list(pairs)

        if isinstance(pairs, list) and len(pairs) < batch_size:
            is_small = True

        if parallel is None or is_small:
            if not hasattr(self, "model") or self.model is None:
                self.load_onnx_model()
            if isinstance(pairs, list) and len(pairs) == 1:
                # one pair needs no length sorting or windows
                self._run_state().defer_shrinkage = False
                yield from self._post_process_onnx_output(self.onnx_embed_pairs(pairs, **kwargs))
                return
            yield from restore_order(
                (indices, self._post_process_onnx_output(self.onnx_embed_pairs(batch, **kwargs)))
                for indices, batch in self._length_sorted_batches(
                    pairs, batch_size, self._token_counts, self._batch_tokenizer(), type_ids=True
                )
            )
        else:
            if parallel == 0:
                parallel = available_core_count()

            start_method = "forkserver" if "forkserver" in get_all_start_methods() else "spawn"
            params = {
                "model_name": model_name,
                "cache_dir": cache_dir,
                "providers": providers,
                "local_files_only": local_files_only,
                "specific_model_path": specific_model_path,
                **kwargs,
                **self._get_worker_init_kwargs(),
            }

            if extra_session_options is not None:
                params.update(extra_session_options)

            pool = ParallelWorkerPool(
                num_workers=parallel or 1,
                worker=self._get_worker_class(),
                cuda=cuda,
                device_ids=device_ids,
                start_method=start_method,
            )
            batch_indices: deque[list[int]] = deque()
            # with lazy_load nothing has loaded the tokenizer `_batch_tokenizer` returns
            self._ensure_tokenizer()
            sorted_batches = self._length_sorted_batches(
                pairs,
                batch_size,
                self._token_counts,
                self._batch_tokenizer(),
                type_ids=True,
                parallel=True,
            )

            def batches() -> Iterable[list[tuple[str, str]] | TokenBatch]:
                for indices, batch in sorted_batches:
                    batch_indices.append(indices)
                    yield batch

            yield from restore_order(
                (batch_indices.popleft(), self._post_process_onnx_output(output))
                for output in pool.ordered_map(batches(), **params)
            )

    def _post_process_onnx_output(
        self, output: OnnxOutputContext, **kwargs: Any
    ) -> Iterable[float]:
        """Post-process the ONNX model output to convert it into a usable format.

        Args:
            output (OnnxOutputContext): The raw output from the ONNX model.
            **kwargs: Additional keyword arguments that may be needed by specific implementations.

        Returns:
            Iterable[float]: Post-processed output as an iterable of float values.
        """
        raise NotImplementedError("Subclasses must implement this method")

    def _preprocess_onnx_input(
        self, onnx_input: dict[str, NumpyArray], **kwargs: Any
    ) -> dict[str, NumpyArray]:
        """
        Preprocess the onnx input.
        """
        return onnx_input

    def _token_counts(self, pairs: Iterable[tuple[str, str]], batch_size: int = 256) -> list[int]:
        self._ensure_tokenizer()
        assert self.tokenizer is not None
        return [
            sum(encoding.attention_mask)
            for batch in iter_batch(pairs, batch_size)
            for encoding in self.tokenizer.encode_batch_fast(batch)
        ]

    def _token_count(
        self, pairs: Iterable[tuple[str, str]], batch_size: int = 1024, **_: Any
    ) -> int:
        return sum(self._token_counts(pairs, batch_size))


class TextRerankerWorker(EmbeddingWorker[float]):
    def __init__(
        self,
        model_name: str,
        cache_dir: str,
        **kwargs: Any,
    ):
        self.model: OnnxCrossEncoderModel
        super().__init__(model_name, cache_dir, **kwargs)

    def init_embedding(
        self,
        model_name: str,
        cache_dir: str,
        **kwargs: Any,
    ) -> OnnxCrossEncoderModel:
        raise NotImplementedError()

    def process(self, items: Iterable[tuple[int, Any]]) -> Iterable[tuple[int, Any]]:
        for idx, batch in items:
            onnx_output = self.model.onnx_embed_pairs(batch)
            yield idx, onnx_output
