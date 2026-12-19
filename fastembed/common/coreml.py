import hashlib
import os
import shutil
import threading
import time
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
import onnxruntime as ort
from loguru import logger
from PIL import Image

from fastembed.common._tokenizers_compat import CompatTokenizer
from fastembed.common.model_description import BaseModelDescription
from fastembed.common.model_management import ModelManagement
from fastembed.common.onnx_external_data import link_external_data
from fastembed.common.onnx_model import OnnxModel, T
from fastembed.common.types import NumpyArray, OnnxProvider
from fastembed.common.utils import ATTENTION_HEADS

COREML_PROVIDER = "CoreMLExecutionProvider"
COREML_ROWS = 16
# each length is its own compiled model with another copy of the weights. Without 128 and 384,
# bge-base took 28% less memory, ran as fast on short texts and 6% slower on mixed lengths
COREML_LENGTHS = (64, 256, 512)
# smaller batches, e.g. single queries, are faster on the CPU than padded to 16 rows
COREML_MIN_ROWS = 4
DEFAULT_COREML_OPTIONS = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}
# their Gemms make onnxruntime write transposed weights into model.mil as text: slow loads, big caches
COREML_DISABLED_OPTIMIZERS = ("MatMulAddFusion", "MatMul_BatchNormalization_Fusion")

D = TypeVar("D", bound=BaseModelDescription)


def requests_coreml(providers: Sequence[OnnxProvider] | None) -> bool:
    if not providers:
        return False
    first = providers[0]
    return (first if isinstance(first, str) else first[0]) == COREML_PROVIDER


def coreml_options(providers: Sequence[OnnxProvider]) -> dict[str, Any]:
    first = providers[0]
    return {**DEFAULT_COREML_OPTIONS, **({} if isinstance(first, str) else first[1])}


class CoreMLRunner:
    def __init__(
        self,
        model_path: Path,
        cache_dir: Path,
        cpu_session: ort.InferenceSession,
        options: dict[str, Any],
        max_length: int | None = None,
        lengths: Sequence[int] | None = None,
        cpu_max_tokens: int | None = None,
        cpu_run: Callable[[list[str] | None, dict[str, NumpyArray]], list[NumpyArray]]
        | None = None,
        item_shape: Sequence[int] | None = None,
    ):
        sizes = sorted(set(lengths or COREML_LENGTHS))
        if not all(isinstance(size, int) and size > 0 for size in sizes):
            raise ValueError(f"CoreML lengths must be positive ints, got {lengths!r}")
        if max_length is not None and sizes[-1] > max_length:
            # padding past the model's position embeddings fails, e.g. 77 tokens for CLIP
            sizes = [size for size in sizes if size < max_length] + [max_length]
        self.inputs = cpu_session.get_inputs()
        # models without tokens, e.g. images, have one shape: only the batch is padded
        self.tokens = any(model_input.name == "input_ids" for model_input in self.inputs)
        self.lengths = tuple(sizes) if self.tokens else (0,)
        # the shape of one input without tokens, e.g. an image's (3, 224, 224)
        self.item_shape = tuple(item_shape or ())
        self.model_path = str(model_path)
        self.cache_dir = Path(cache_dir)
        self.cpu_run = cpu_run or cpu_session.run
        self.cpu_max_tokens = cpu_max_tokens
        self.options = options
        self.sessions: dict[int, ort.InferenceSession] = {}
        self._sessions_lock = threading.Lock()
        # False once the cache couldn't be written, e.g. a read-only cache_dir
        self._cache_writable = True

    def _create_session(self, length: int) -> ort.InferenceSession:
        session_options = ort.SessionOptions()
        sizes = (COREML_ROWS, length) if length else (COREML_ROWS, *self.item_shape)
        for dim, size in zip(self.inputs[0].shape, sizes):
            if isinstance(dim, str):
                session_options.add_free_dimension_override_by_name(dim, size)

        def create(options: dict[str, Any]) -> ort.InferenceSession:
            return ort.InferenceSession(
                self.model_path,
                sess_options=session_options,
                providers=[(COREML_PROVIDER, options), "CPUExecutionProvider"],
                disabled_optimizers=list(COREML_DISABLED_OPTIMIZERS),
            )

        # onnxruntime keys the cache by the model file, not by the overridden shape
        cache = self.cache_dir / (f"{COREML_ROWS}x{length}" if length else str(COREML_ROWS))
        lock = self._lock_cache(cache)
        if lock is None:
            # onnxruntime compiles into a temporary directory instead
            return create(self.options)
        try:
            cached = cache.exists()
            if not cached:
                logger.info(f"Compiling {self.model_path} for CoreML into {cache}")
            try:
                return create({**self.options, "ModelCacheDirectory": str(cache)})
            except Exception as error:
                if not cached:
                    raise
                # e.g. macOS deleted some of its files, as it does in the temporary directory
                logger.warning(
                    f"Could not load the CoreML cache {cache}, compiling again: {error}"
                )
                shutil.rmtree(cache, ignore_errors=True)
                return create({**self.options, "ModelCacheDirectory": str(cache)})
        finally:
            os.close(lock)

    def _lock_cache(self, cache: Path) -> int | None:
        """Locks `cache`, so that processes compile one at a time and the others load the
        compiled model. Returns the lock's file descriptor, None if the cache can't be written."""
        if not self._cache_writable:
            return None
        lock = None
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            lock = os.open(cache.with_suffix(".lock"), os.O_WRONLY | os.O_CREAT, 0o644)
            import fcntl  # CoreML is macOS only, fcntl isn't on Windows

            fcntl.flock(lock, fcntl.LOCK_EX)
            return lock
        except OSError as error:
            if lock is not None:
                os.close(lock)
            self._cache_writable = False
            logger.warning(
                f"Could not write the CoreML cache in {self.cache_dir}: {error}. CoreML compiles "
                f"{self.model_path} again in every process, which can take minutes. Pass a "
                "writable cache_dir, or a writable ModelCacheDirectory in the "
                f"{COREML_PROVIDER} options."
            )
            return None

    def session(self, length: int) -> ort.InferenceSession:
        if length not in self.sessions:
            # threads that need a length first, e.g. in a web server, would each load it
            with self._sessions_lock:
                if length not in self.sessions:
                    self.sessions[length] = self._create_session(length)
        return self.sessions[length]

    def warmup(self, lengths: Sequence[int] | None = None) -> None:
        """Loads `lengths` that aren't loaded yet, all by default, running one batch each:
        CoreML finishes compiling for the device on the first run."""
        lengths = lengths or self.lengths
        if unknown := [length for length in lengths if length not in self.lengths]:
            raise ValueError(f"{unknown} aren't among the CoreML lengths {self.lengths}")
        pending = [length for length in dict.fromkeys(lengths) if length not in self.sessions]
        for number, length in enumerate(pending, 1):
            start = time.perf_counter()
            feed = {
                model_input.name: self._warmup_input(model_input, length)
                for model_input in self.inputs
            }
            self.session(length).run(None, feed)
            logger.info(
                f"Loaded CoreML {f'length {length}' if length else 'model'} in "
                f"{time.perf_counter() - start:.1f} s, {len(pending) - number} left"
            )

    def _warmup_input(self, model_input: Any, length: int) -> NumpyArray:
        if length:
            dtype = np.int32 if "int32" in model_input.type else np.int64
            mask = int(model_input.name == "attention_mask")
            return cast(NumpyArray, np.full((COREML_ROWS, length), mask, dtype))
        return np.zeros((COREML_ROWS, *self.item_shape), np.float32)

    def run(
        self, onnx_input: dict[str, NumpyArray], output_names: list[str] | None = None
    ) -> list[NumpyArray]:
        return self._concat(
            self._run_chunk(self._rows(onnx_input, start, COREML_ROWS), output_names)
            for start in range(0, self._count(onnx_input), COREML_ROWS)
        )

    def _run_chunk(
        self, chunk: dict[str, NumpyArray], output_names: list[str] | None
    ) -> list[NumpyArray]:
        if not self.tokens:
            rows = self._count(chunk)
            if rows < COREML_MIN_ROWS or any(
                value.shape[1:] != self.item_shape for value in chunk.values()
            ):
                return self._run_cpu(chunk, output_names)
            feed = {
                name: np.pad(value, [(0, COREML_ROWS - rows)] + [(0, 0)] * (value.ndim - 1))
                for name, value in chunk.items()
            }
            return [output[:rows] for output in self.session(0).run(output_names, feed)]

        rows, width = chunk["input_ids"].shape
        if width == 0:
            return self._run_cpu(chunk, output_names)
        mask = chunk.get("attention_mask")
        used = width if mask is None else int(np.flatnonzero(mask.any(axis=0)).max(initial=0)) + 1
        length = next((size for size in self.lengths if size >= used), None)
        # without a mask the model attends to padding, so only rows can be padded
        if rows < COREML_MIN_ROWS or length is None or (mask is None and length != width):
            return self._run_cpu(chunk, output_names)

        feed = {
            name: np.pad(value[:, :used], ((0, COREML_ROWS - rows), (0, length - used)))
            for name, value in chunk.items()
        }
        outputs = []
        for output in self.session(length).run(output_names, feed):
            output = output[:rows]
            if output.ndim >= 3 and output.shape[1] == length:  # per token
                restored = np.zeros((rows, width, *output.shape[2:]), dtype=output.dtype)
                restored[:, :used] = output[:, :used]
                output = restored
            outputs.append(output)
        return outputs

    def _run_cpu(
        self, chunk: dict[str, NumpyArray], output_names: list[str] | None
    ) -> list[NumpyArray]:
        rows = self._count(chunk)
        step = rows
        if self.tokens and self.cpu_max_tokens is not None:
            # keep long texts within the CPU's token budget, as batching does without CoreML
            step = max(1, self.cpu_max_tokens // max(chunk["input_ids"].shape[1], 1))
        return self._concat(
            self.cpu_run(output_names, self._rows(chunk, start, step))
            for start in range(0, rows, step)
        )

    @staticmethod
    def _count(batch: dict[str, NumpyArray]) -> int:
        return len(next(iter(batch.values())))

    @staticmethod
    def _rows(batch: dict[str, NumpyArray], start: int, count: int) -> dict[str, NumpyArray]:
        return {name: value[start : start + count] for name, value in batch.items()}

    @staticmethod
    def _concat(parts: Iterable[list[NumpyArray]]) -> list[NumpyArray]:
        return [cast(NumpyArray, np.concatenate(outputs)) for outputs in zip(*parts)]


class CoreMLMixin(OnnxModel[T], ModelManagement[D]):
    model_name: str
    model_description: D
    providers: Sequence[OnnxProvider] | None
    threads: int | None
    cache_dir: str | None
    lazy_load: bool
    _extra_session_options: dict[str, Any]
    _local_files_only: bool
    _specific_model_path: str | None

    _coreml_dir: Path | None = None
    _coreml_runner: CoreMLRunner | None = None
    _coreml_lengths: Sequence[int] | None = None

    def _init_coreml(self, lengths: Sequence[int] | None) -> None:
        self._coreml_lengths = lengths
        if not requests_coreml(self.providers):
            return
        if COREML_PROVIDER not in ort.get_available_providers():
            return  # loading the model raises that the provider isn't available
        coreml = self.model_description.coreml
        if coreml is None:
            return  # `_load_onnx_model` runs it on the CPU
        if coreml.sources is None:
            self._coreml_dir = self._model_dir
            return
        if self._specific_model_path:
            coreml_file = coreml.model_file or self.model_description.model_file
            if (self._model_dir / coreml_file).is_file():
                self._coreml_dir = self._model_dir
                return
            # the model's own export uses fused operators CoreML can't run, it's slower than the CPU
            warnings.warn(
                f"{self._specific_model_path} has no {coreml_file}, the export of {self.model_name} "
                f"that runs on CoreML (from {coreml.sources.hf}), so the model runs on the CPU. Add "
                "that file to the folder to run it on CoreML",
                stacklevel=3,
            )
            self.providers = ["CPUExecutionProvider"]
            return
        export = replace(
            self.model_description,
            sources=coreml.sources,
            model_file=coreml.model_file or self.model_description.model_file,
            additional_files=[],
        )
        try:
            self._coreml_dir = self.download_model(
                export, str(self.cache_dir), optional=True, local_files_only=self._local_files_only
            )
        except (OSError, ValueError) as error:
            # the model itself is there, so run it rather than fail, e.g. offline
            warnings.warn(
                f"Could not download {coreml.sources.hf}, the CoreML-compatible copy of "
                f"{self.model_name}, so the model runs on the CPU. To use CoreML, load it once "
                "while huggingface.co (or an `HF_ENDPOINT` mirror) is reachable, without "
                f"`local_files_only=True` or `HF_HUB_OFFLINE=1`. The error: {error}",
                stacklevel=3,
            )
            self.providers = ["CPUExecutionProvider"]

    def _load_coreml_model(self) -> None:
        coreml = self.model_description.coreml
        assert coreml is not None and self._coreml_dir is not None
        model_file = coreml.model_file or self.model_description.model_file
        additional_files = [] if coreml.sources else self.model_description.additional_files
        # the CPU session runs the batches too small for CoreML
        self._load_onnx_model(
            model_dir=self._coreml_dir,
            model_file=model_file,
            threads=self.threads,
            providers=["CPUExecutionProvider"],
            extra_session_options=self._extra_session_options,
            additional_files=additional_files,
        )
        try:
            model_path = link_external_data(self._coreml_dir, model_file, additional_files)
        except OSError:
            model_path = self._coreml_dir / model_file
        assert self.model is not None and self.cache_dir
        files = [self._coreml_dir / name for name in (model_file, *additional_files)]
        # optional files, e.g. miniCOIL's stopwords.txt, can be missing from a local folder
        stats = [
            (stat.st_size, stat.st_mtime_ns, stat.st_ino)
            for stat in map(os.stat, filter(Path.is_file, files))
        ]
        # onnxruntime reuses compiled models by path alone, so key by the files and fusions too
        key = repr((str(model_path), stats, COREML_DISABLED_OPTIMIZERS))
        key = hashlib.sha256(key.encode()).hexdigest()[:16]
        tokenizer: CompatTokenizer | None = getattr(self, "tokenizer", None)
        options = coreml_options(self.providers)  # type: ignore[arg-type]
        cache_dir = Path(
            options.pop("ModelCacheDirectory", None) or Path(self.cache_dir) / "coreml"
        )
        cpu_max_tokens = self._batch_token_budget()
        if cpu_max_tokens is not None:
            # batching gives long texts more tokens when the model has fewer attention heads, so
            # the CPU runs each batch of them in one go
            cpu_max_tokens = (
                cpu_max_tokens * ATTENTION_HEADS // (self._attention_heads or ATTENTION_HEADS)
            )
        self._coreml_runner = CoreMLRunner(
            model_path=model_path,
            cache_dir=cache_dir / self.model_name.replace("/", "--") / key,
            cpu_session=self.model,
            options=options,
            max_length=(tokenizer.truncation or {}).get("max_length") if tokenizer else None,
            lengths=self._coreml_lengths,
            cpu_max_tokens=cpu_max_tokens,
            cpu_run=self._run_cpu_and_shrink,
            item_shape=self._coreml_item_shape(),
        )
        if not self.lazy_load:
            # ready once the constructor returns, as without CoreML, otherwise lengths load on
            # first use or in warmup()
            self._coreml_runner.warmup()

    def _coreml_item_shape(self) -> tuple[int, ...] | None:
        """The shape the image processor gives an image, None for models without one."""
        processor = getattr(self, "processor", None)
        if processor is None:
            return None
        return np.asarray(processor([Image.new("RGB", (64, 64))])).shape[1:]

    def warmup(self, lengths: Sequence[int] | None = None) -> None:
        if getattr(self, "model", None) is None:
            self.load_onnx_model()
        if self._coreml_runner is not None:
            self._coreml_runner.warmup(lengths)

    def _resolve_parallel(self, parallel: int | None) -> int | None:
        if parallel is None or self._coreml_dir is None:
            return super()._resolve_parallel(parallel)
        warnings.warn(
            f"parallel={parallel} is ignored with CoreML, which runs in this process: worker "
            "processes would each compile and load the model again, to share one GPU.",
            stacklevel=5,
        )
        return None

    def _run_model_with_shrinkage(
        self, output_names: list[str] | None, onnx_input: dict[str, Any]
    ) -> list[Any]:
        if self._coreml_runner is not None:
            return self._coreml_runner.run(onnx_input, output_names)
        return super()._run_model_with_shrinkage(output_names, onnx_input)

    def _run_cpu_and_shrink(
        self, output_names: list[str] | None, onnx_input: dict[str, Any]
    ) -> list[Any]:
        # releases the CPU session's memory after each run: the window's last batch, which would
        # otherwise release it, may run on CoreML
        self._run_state().defer_shrinkage = False
        return super()._run_model_with_shrinkage(output_names, onnx_input)

    def _batch_chunks(self) -> tuple[int, int]:
        # CoreML pads batches to 16 rows, so keep them whole. Batches stay within the token budget
        # otherwise: a batch holds every text's per-token output
        if self._coreml_runner is not None and self._max_batch_tokens is None:
            return COREML_ROWS, self._coreml_runner.lengths[-1]
        return super()._batch_chunks()
