from collections import deque
from collections.abc import Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from multiprocessing import get_all_start_methods
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from tokenizers import Encoding

from fastembed.common._tokenizers_compat import CompatTokenizer
from fastembed.common.onnx_model import EmbeddingWorker, OnnxModel, OnnxOutputContext, T
from fastembed.common.preprocessor_utils import load_tokenizer
from fastembed.common.types import Device, NumpyArray, OnnxProvider
from fastembed.common.utils import TokenBatch, available_core_count, iter_batch, restore_order
from fastembed.parallel_processor import ParallelWorkerPool


class OnnxTextModel(OnnxModel[T]):
    ONNX_OUTPUT_NAMES: list[str] | None = None

    @classmethod
    def _get_worker_class(cls) -> type["TextEmbeddingWorker[T]"]:
        raise NotImplementedError("Subclasses must implement this method")

    def _post_process_onnx_output(self, output: OnnxOutputContext, **kwargs: Any) -> Iterable[T]:
        """Post-process the ONNX model output to convert it into a usable format.

        Args:
            output (OnnxOutputContext): The raw output from the ONNX model.
            **kwargs: Additional keyword arguments that may be needed by specific implementations.

        Returns:
            Iterable[T]: Post-processed output as an iterable of type T.
        """
        raise NotImplementedError("Subclasses must implement this method")

    def __init__(self) -> None:
        super().__init__()
        self.tokenizer: CompatTokenizer | None = None
        self.special_token_to_id: dict[str, int] = {}

    def _load_tokenizer(self, model_dir: Path) -> None:
        self.tokenizer, self.special_token_to_id = load_tokenizer(model_dir=model_dir)

    def _ensure_tokenizer(self) -> None:
        """Load the tokenizer if it has not been loaded yet, leaving the onnx model alone.

        Tokenizer files are lightweight, so counting tokens does not have to resolve
        `lazy_load` into a full onnx session.
        """
        if getattr(self, "tokenizer", None) is None:
            self._load_tokenizer(model_dir=self._model_dir)

    def _preprocess_onnx_input(
        self, onnx_input: dict[str, NumpyArray], **kwargs: Any
    ) -> dict[str, NumpyArray | NDArray[np.int64]]:
        """
        Preprocess the onnx input.
        """
        return onnx_input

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

    def load_onnx_model(self) -> None:
        raise NotImplementedError("Subclasses must implement this method")

    def tokenize(self, documents: list[str], **kwargs: Any) -> list[Encoding]:
        return self.tokenizer.encode_batch(documents)  # type: ignore[union-attr]

    def _batch_tokenizer(self, **kwargs: Any) -> CompatTokenizer | None:
        """The tokenizer `onnx_embed` encodes documents with, None if it does more than that."""
        own = (
            type(self).tokenize is OnnxTextModel.tokenize
            and type(self).onnx_embed is OnnxTextModel.onnx_embed
        )
        return self.tokenizer if own else None

    def onnx_embed(
        self,
        documents: list[str] | TokenBatch,
        **kwargs: Any,
    ) -> OnnxOutputContext:
        if not isinstance(documents, TokenBatch):
            encoded = self.tokenize(documents, **kwargs)
            input_ids = np.array([e.ids for e in encoded])
            attention_mask = np.array([e.attention_mask for e in encoded])
        else:
            input_ids, attention_mask, _ = documents.pad()
        input_names = {node.name for node in self.model.get_inputs()}  # type: ignore[union-attr]
        onnx_input: dict[str, NumpyArray] = {
            "input_ids": np.array(input_ids, dtype=np.int64),
        }
        if "attention_mask" in input_names:
            onnx_input["attention_mask"] = np.array(attention_mask, dtype=np.int64)
        if "token_type_ids" in input_names:
            onnx_input["token_type_ids"] = np.array(
                [np.zeros(len(e), dtype=np.int64) for e in input_ids], dtype=np.int64
            )
        onnx_input = self._preprocess_onnx_input(onnx_input, **kwargs)
        model_output = self._run_model(
            onnx_input=onnx_input, onnx_output_names=self.ONNX_OUTPUT_NAMES
        )

        return OnnxOutputContext(
            model_output=model_output,
            attention_mask=onnx_input.get("attention_mask", attention_mask),
            input_ids=onnx_input.get("input_ids", input_ids),
        )

    def _run_model(
        self, onnx_input: dict[str, Any], onnx_output_names: list[str] | None = None
    ) -> NumpyArray:
        return self._run_model_with_shrinkage(onnx_output_names, onnx_input)[0]

    def _embed_cpu_batches_concurrently(
        self,
        documents: Iterable[str],
        batch_size: int,
        inference_workers: int,
        kwargs: dict[str, Any],
    ) -> Iterable[T]:
        """Embed length-sorted windows on a shared CPU ONNX session.

        Use the serial path's eight-batch windows to limit padding, then restore
        document order. Finish each window before reading the next, bounding
        input buffering even for infinite iterators. At most twice the worker
        count is outstanding. No extra model sessions or processes are used.
        """
        executor = ThreadPoolExecutor(max_workers=inference_workers)
        pending: deque[tuple[list[int], Future[OnnxOutputContext]]] = deque()

        def embed_window(window: list[str]) -> Iterable[tuple[list[int], Iterable[T]]]:
            """Yield indexed batch outputs with bounded concurrent inference."""
            batches = iter(
                self._length_sorted_batches(
                    window,
                    batch_size,
                    self._token_counts,
                    self._batch_tokenizer(**kwargs),
                    parallel=True,
                )
            )
            for _ in range(inference_workers * 2):
                try:
                    indices, batch = next(batches)
                except StopIteration:
                    break
                pending.append((indices, executor.submit(self.onnx_embed, batch, **kwargs)))

            while pending:
                indices, future = pending.popleft()
                context = future.result()
                yield indices, self._post_process_onnx_output(context, **kwargs)
                try:
                    indices, batch = next(batches)
                except StopIteration:
                    continue
                pending.append((indices, executor.submit(self.onnx_embed, batch, **kwargs)))

        try:
            for window in iter_batch(documents, batch_size * 8):
                # Reuse strict output-count validation and order restoration.
                yield from restore_order(embed_window(window))
        finally:
            # Tasks already running finish; queued batches must not start.
            for _, future in pending:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)

    def _embed_documents(
        self,
        model_name: str,
        cache_dir: str,
        documents: str | Iterable[str],
        batch_size: int = 256,
        parallel: int | None = None,
        providers: Sequence[OnnxProvider] | None = None,
        cuda: bool | Device = Device.AUTO,
        device_ids: list[int] | None = None,
        local_files_only: bool = False,
        specific_model_path: str | None = None,
        extra_session_options: dict[str, Any] | None = None,
        inference_workers: int = 1,
        **kwargs: Any,
    ) -> Iterable[T]:
        if (
            isinstance(inference_workers, bool)
            or not isinstance(inference_workers, int)
            or inference_workers < 1
        ):
            raise ValueError("inference_workers must be a positive integer")
        if inference_workers > 1 and parallel is not None:
            raise ValueError("inference_workers cannot be combined with parallel")
        parallel = self._resolve_parallel(parallel)
        is_small = False

        if isinstance(documents, str):
            documents = [documents]
            is_small = True

        if isinstance(documents, list) and len(documents) < batch_size:
            is_small = True

        if parallel is None or is_small:
            if not hasattr(self, "model") or self.model is None:
                self.load_onnx_model()
            if inference_workers > 1 and (
                self.model is None or self.model.get_providers() != ["CPUExecutionProvider"]
            ):
                raise ValueError("inference_workers requires a CPU-only ONNX session")
            if isinstance(documents, list) and len(documents) == 1:
                # one text needs no length sorting or windows, e.g. a query
                self._run_state().defer_shrinkage = False
                yield from self._post_process_onnx_output(
                    self.onnx_embed(documents, **kwargs), **kwargs
                )
                return
            if inference_workers > 1:
                yield from self._embed_cpu_batches_concurrently(
                    documents, batch_size, inference_workers, kwargs
                )
                return
            yield from restore_order(
                (
                    indices,
                    self._post_process_onnx_output(self.onnx_embed(batch, **kwargs), **kwargs),
                )
                for indices, batch in self._length_sorted_batches(
                    documents, batch_size, self._token_counts, self._batch_tokenizer(**kwargs)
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
                # the call's own options, for workers that post-process (see TextEmbeddingWorker)
                "post_process_kwargs": kwargs,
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
                documents,
                batch_size,
                self._token_counts,
                self._batch_tokenizer(**kwargs),
                parallel=True,
            )

            def batches() -> Iterable[list[str] | TokenBatch]:
                for indices, batch in sorted_batches:
                    batch_indices.append(indices)
                    yield batch

            yield from restore_order(
                (
                    batch_indices.popleft(),
                    # a worker with `post_process` sends results, not an OnnxOutputContext
                    self._post_process_onnx_output(output, **kwargs)
                    if isinstance(output, OnnxOutputContext)
                    else output,
                )
                for output in pool.ordered_map(batches(), **params)
            )

    def _token_counts(self, texts: Iterable[str], batch_size: int = 256) -> list[int]:
        self._ensure_tokenizer()
        assert self.tokenizer is not None
        return [
            sum(encoding.attention_mask)
            for batch in iter_batch(texts, batch_size)
            for encoding in self.tokenizer.encode_batch_fast(batch)
        ]

    def _token_count(self, texts: str | Iterable[str], batch_size: int = 1024, **_: Any) -> int:
        texts = [texts] if isinstance(texts, str) else texts
        return sum(self._token_counts(texts, batch_size))


class TextEmbeddingWorker(EmbeddingWorker[T]):
    # post-process in the worker, for raw outputs far bigger than the results (vocabulary logits)
    post_process = False

    def __init__(
        self,
        model_name: str,
        cache_dir: str,
        post_process_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        # the options of the `embed` call, which the parent would pass to the post-processing
        self._post_process_kwargs = post_process_kwargs or {}
        super().__init__(model_name, cache_dir, **kwargs)

    def process(
        self, items: Iterable[tuple[int, Any]]
    ) -> Iterable[tuple[int, OnnxOutputContext | list[T]]]:
        for idx, batch in items:
            onnx_output = self.model.onnx_embed(batch)
            if self.post_process:
                results = self.model._post_process_onnx_output(
                    onnx_output, **self._post_process_kwargs
                )
                yield idx, list(results)
            else:
                yield idx, onnx_output
