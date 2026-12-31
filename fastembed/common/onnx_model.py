import importlib.util
import json
import os
import platform
import sys
import threading
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cache, cached_property, partial
from itertools import chain
from pathlib import Path
from typing import Any, Generic, TypeVar

import numpy as np
import onnxruntime as ort
from loguru import logger
from numpy.typing import NDArray
from onnxruntime.capi.onnxruntime_pybind11_state import InvalidArgument

from fastembed.common._tokenizers_compat import CompatTokenizer
from fastembed.common.onnx_external_data import ONNX_SNAPSHOTS_DIR, link_external_data
from fastembed.common.types import Device, NumpyArray, OnnxProvider
from fastembed.common.utils import (
    ATTENTION_LENGTH,
    MAX_BATCH_TOKENS,
    TokenBatch,
    allowed_core_count,
    available_core_count,
    available_cpu_count,
    iter_batch,
    iter_encoded_windows,
    iter_length_sorted_windows,
    padded_length,
)
from fastembed.parallel_processor import Worker

# onnxruntime imported before fastembed: stop telemetry for the sessions created here.
if os.environ.get("ORT_DISABLE_TELEMETRY", "1").lower() not in ("0", "false") and hasattr(
    ort, "disable_telemetry_events"
):
    ort.disable_telemetry_events()

# Holds type of the embedding result
T = TypeVar("T")
# A batch of model inputs
B = TypeVar("B")

_SHRINKAGE_KEY = "memory.enable_memory_arena_shrinkage"


@cache
def preload_pip_cuda_libraries() -> None:
    """Load the CUDA and cuDNN libraries of the `nvidia-*` pip packages before CUDA sessions.

    onnxruntime uses them only after `onnxruntime.preload_dlls()`; otherwise it looks for the
    system's libraries. The call is skipped where it would only print: without the packages, or
    when torch has already loaded the libraries.
    """
    if (
        not hasattr(ort, "preload_dlls")
        or importlib.util.find_spec("nvidia") is None
        or torch_loaded_cuda_libraries()
    ):
        return
    ort.preload_dlls()


def ort_cuda_version() -> str | None:
    """The CUDA version onnxruntime is built for, such as "12.2"; None for builds without CUDA."""
    try:
        from onnxruntime.capi import build_and_package_info
    except ImportError:
        return None
    return getattr(build_and_package_info, "cuda_version", None)


def torch_loaded_cuda_libraries() -> bool:
    """Whether an imported torch built for the same major CUDA version loaded the libraries.

    On Windows, `onnxruntime.preload_dlls()` then only prints that it skips them.
    """
    torch = sys.modules.get("torch")
    if platform.system() != "Windows" or torch is None:
        return False
    torch_cuda = getattr(getattr(torch, "version", None), "cuda", None)
    ort_cuda = ort_cuda_version()
    if not torch_cuda or not ort_cuda:
        return False
    return torch_cuda.split(".")[0] == ort_cuda.split(".")[0]


def cuda_fallback_message(current_providers: list[str]) -> str:
    """Why a CUDA session fell back to other providers, and how to install matching libraries."""
    cuda_version = ort_cuda_version()
    cuda = f"CUDA {cuda_version.split('.')[0]}" if cuda_version else "a matching CUDA version"
    return (
        f"Attempt to set CUDAExecutionProvider failed. Current providers: {current_providers}. "
        f"onnxruntime-gpu {ort.__version__} needs {cuda} and cuDNN 9. To install both from pip: "
        '`pip install -U "onnxruntime-gpu[cuda,cudnn]"` (CUDA 13, NVIDIA driver 580 or newer), '
        'or `pip install "onnxruntime-gpu[cuda,cudnn]>=1.21,<1.27"` (CUDA 12).'
    )


# sysctl with the number of performance cores on Apple silicon (macOS 12 and later)
PERFORMANCE_CORES_SYSCTL = b"hw.perflevel0.physicalcpu"
# sysctl with the name of the second core type on Apple silicon, "Efficiency" for efficiency cores
SECOND_CORE_TYPE_SYSCTL = b"hw.perflevel1.name"
EFFICIENCY_CORE_TYPE = "Efficiency"
# sysconf with the number of online CPUs, which Python 3.13's PYTHON_CPU_COUNT doesn't change
ONLINE_CPUS_SYSCONF = "SC_NPROCESSORS_ONLN"


def default_intra_op_threads() -> int | None:
    """Threads per session when the caller sets none, or None to keep onnxruntime's default.

    On Apple silicon, one thread per core of the fastest type when the other cores are efficiency
    cores, otherwise onnxruntime's default. On Linux, one thread per core the process may use,
    where onnxruntime would count every core of the host.
    """
    try:
        if sys.platform == "darwin":
            cores = _sysctl_int(PERFORMANCE_CORES_SYSCTL)
            second_core_type = _sysctl_str(SECOND_CORE_TYPE_SYSCTL)
            if second_core_type not in (None, EFFICIENCY_CORE_TYPE):
                return None
            # macOS has no quota or affinity mask, so this cap only matters with PYTHON_CPU_COUNT
            return None if cores is None else min(cores, available_cpu_count())
        if sys.platform.startswith("linux"):
            # not os.cpu_count(), which PYTHON_CPU_COUNT lowers to the limit and so hides it
            limited = available_cpu_count() < os.sysconf(ONLINE_CPUS_SYSCONF)
            # without a core count only under a limit: every CPU would double onnxruntime's
            # threads on a host with hyperthreads
            if limited or allowed_core_count() is not None:
                return available_core_count()
    except Exception:  # a failed CPU check must never stop a model from loading  # noqa: BLE001, S110
        pass
    return None


def _sysctl_int(name: bytes) -> int | None:
    try:
        import ctypes
        import ctypes.util

        libc = ctypes.CDLL(ctypes.util.find_library("c"))
        value = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if libc.sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, 0) != 0:
            return None  # e.g. Intel Macs, which have a single performance level
        return value.value if value.value > 0 else None
    except Exception:  # noqa: BLE001
        return None


def _sysctl_str(name: bytes) -> str | None:
    try:
        import ctypes
        import ctypes.util

        libc = ctypes.CDLL(ctypes.util.find_library("c"))
        value = ctypes.create_string_buffer(64)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if libc.sysctlbyname(name, value, ctypes.byref(size), None, 0) != 0:
            return None  # e.g. a chip with a single performance level
        return value.value.decode()
    except Exception:  # noqa: BLE001
        return None


@dataclass
class OnnxOutputContext:
    model_output: NumpyArray
    attention_mask: NDArray[np.int64] | None = None
    input_ids: NDArray[np.int64] | None = None
    metadata: dict[str, Any] | None = None


class OnnxModel(Generic[T]):
    EXPOSED_SESSION_OPTIONS = ("enable_cpu_mem_arena",)
    # set by the concrete model classes in their __init__
    _model_dir: Path
    # the `max_batch_tokens` model option, see `_batch_token_budget`
    _max_batch_tokens: int | None = None
    run_options: ort.RunOptions | None = None
    # False in parallel workers: a worker stops at the end of its call, which frees all its memory
    _shrink_arenas: bool = True
    # text runs up to this many padded tokens and ATTENTION_LENGTH tokens per text keep the arenas
    _kept_arena_tokens: int = MAX_BATCH_TOKENS
    # whether a run since the last shrink grew the arenas past what `_kept_arena_tokens` needs
    _arenas_grown: bool = False
    # guards `_arenas_grown`; one for all models, as it's held only while the flag changes
    _arena_lock = threading.Lock()

    @classmethod
    def _get_worker_class(cls) -> type["EmbeddingWorker[T]"]:
        raise NotImplementedError("Subclasses must implement this method")

    def _get_worker_init_kwargs(self) -> dict[str, Any]:
        """Additional kwargs a worker process needs to reconstruct this model.

        Workers are started with `spawn`/`forkserver`, hence they don't inherit class-level state
        which has been set up in runtime, e.g. models registered via `add_custom_model`.
        Such state has to be shipped to the workers explicitly.

        Returns:
            dict[str, Any]: kwargs to pass to `_get_worker_class().init_embedding`.
        """
        return {}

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
        self.model: ort.InferenceSession | None = None
        self.tokenizer: CompatTokenizer | None = None

    def _preprocess_onnx_input(
        self, onnx_input: dict[str, NumpyArray], **kwargs: Any
    ) -> dict[str, NumpyArray]:
        """
        Preprocess the onnx input.
        """
        return onnx_input

    def _batch_token_budget(self) -> int | None:
        """Padded tokens per batch, None to keep batches of `batch_size`.

        `MAX_BATCH_TOKENS` on every provider unless the `max_batch_tokens` model option sets
        another number, 0 turns the budget off."""
        if self._max_batch_tokens is not None:
            return self._max_batch_tokens or None
        return MAX_BATCH_TOKENS

    def _batch_chunks(self) -> tuple[int, int]:
        """(rows, length): batches of texts up to `length` tokens hold whole chunks of `rows`."""
        return 1, 0

    def _resolve_parallel(self, parallel: int | None) -> int | None:
        """The `parallel` to embed with: as requested, or None where worker processes can't help."""
        return parallel

    @cached_property
    def _attention_heads(self) -> int | None:
        """Attention heads per layer from config.json, None when the model doesn't say."""
        config_path = getattr(self, "_model_dir", Path()) / "config.json"
        if not config_path.is_file():
            return None
        with open(config_path, encoding="utf-8") as config_file:
            config = json.load(config_file)
        heads = config.get("num_attention_heads", config.get("n_head"))
        return heads if type(heads) is int and heads > 0 else None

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
        # List of Execution Providers: https://onnxruntime.ai/docs/execution-providers
        available_providers = ort.get_available_providers()
        cuda_available = "CUDAExecutionProvider" in available_providers
        explicit_cuda = cuda is True or cuda == Device.CUDA

        if explicit_cuda and providers is not None:
            warnings.warn(
                f"`cuda` and `providers` are mutually exclusive parameters, "
                f"cuda: {cuda}, providers: {providers}. If you'd like to use providers, cuda should be one of "
                f"[False, Device.CPU, Device.AUTO].",
                category=UserWarning,
                stacklevel=6,
            )

        if providers is not None:
            onnx_providers = list(providers)
        elif explicit_cuda or (cuda == Device.AUTO and cuda_available):
            if device_id is None:
                onnx_providers = ["CUDAExecutionProvider"]
            else:
                onnx_providers = [("CUDAExecutionProvider", {"device_id": device_id})]
        else:
            onnx_providers = ["CPUExecutionProvider"]

        first = onnx_providers[0] if onnx_providers else ""
        first_name = first if isinstance(first, str) else first[0]
        if first_name == "CoreMLExecutionProvider" and first_name in available_providers:
            # fixed-shape CoreML (`CoreMLMixin`) never gets here; onnxruntime's own CoreML runs
            # slower than the CPU, or fails
            warnings.warn(
                f"{getattr(self, 'model_name', model_file)} has no CoreML support, so it runs on "
                "the CPU",
                category=UserWarning,
                stacklevel=6,
            )
            onnx_providers = onnx_providers[1:] or ["CPUExecutionProvider"]

        requested_provider_names: list[str] = []
        for provider in onnx_providers:
            # check providers available
            provider_name = provider if isinstance(provider, str) else provider[0]
            requested_provider_names.append(provider_name)
            if provider_name not in available_providers:
                raise ValueError(
                    f"Provider {provider_name} is not available. Available providers: {available_providers}"
                )

        if "CUDAExecutionProvider" in requested_provider_names:
            preload_pip_cuda_libraries()

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # onnxruntime plans and caches a memory layout for every new input shape, but fastembed's
        # shapes change with almost every batch (padded text lengths, a shorter last batch), so
        # the plans are rarely reused and only make the memory arenas grow.
        so.enable_mem_pattern = False

        if threads is not None:
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = threads
        elif (default_threads := default_intra_op_threads()) is not None:
            so.intra_op_num_threads = default_threads

        if extra_session_options is not None:
            self.add_extra_session_options(so, extra_session_options)

        model_path = model_dir / model_file
        link_error: OSError | None = None
        try:
            model_path = link_external_data(model_dir, model_file, additional_files or [])
        except OSError as e:
            # e.g. a read-only cache, which onnxruntime<1.24 loads from all the same
            link_error = e

        try:
            self.model = ort.InferenceSession(
                str(model_path), providers=onnx_providers, sess_options=so
            )
        except Exception:
            if link_error is not None:
                logger.warning(
                    f"Could not link the files of {model_path} into {ONNX_SNAPSHOTS_DIR}: "
                    f"{link_error}. onnxruntime>=1.24 refuses external data that resolves "
                    "outside of the model directory, as in a huggingface_hub>=1.32 cache. "
                    "Download the model with fastembed into a writable cache_dir on a "
                    "filesystem with hardlinks, or delete it from the cache and download it "
                    "again with HF_HUB_DISABLE_SHARED_BLOBS=1."
                )
            raise
        self.run_options = self._shrink_run_options(self._arenas_to_shrink(so))
        # loading doubled the size of onnxruntime's next arena region; only a shrink resets it
        self._arenas_grown = True
        if "CUDAExecutionProvider" in requested_provider_names:
            assert self.model is not None
            current_providers = self.model.get_providers()
            if "CUDAExecutionProvider" not in current_providers:
                warnings.warn(cuda_fallback_message(current_providers), RuntimeWarning)

    def _arenas_to_shrink(self, so: ort.SessionOptions) -> list[str]:
        # onnxruntime rejects "cpu:0" in the list when the CPU arena is off.
        arenas = ["cpu:0"] if so.enable_cpu_mem_arena else []
        cuda_options = self.model.get_provider_options().get("CUDAExecutionProvider")  # type: ignore[union-attr]
        if cuda_options is None:
            return arenas
        # An external CUDA allocator replaces the CUDA arena, so there is nothing to shrink.
        external_allocator = all(
            cuda_options.get(name, "0") != "0"
            for name in ("gpu_external_alloc", "gpu_external_free")
        )
        # Shrinkage could free memory that a captured CUDA graph uses again in later runs.
        cuda_graph = cuda_options.get("enable_cuda_graph", "0") != "0"
        if not external_allocator and not cuda_graph:
            arenas.append(f"gpu:{cuda_options['device_id']}")
        return arenas

    @staticmethod
    def _shrink_run_options(arenas: list[str]) -> ort.RunOptions | None:
        if not arenas:
            return None
        run_options = ort.RunOptions()
        run_options.add_run_config_entry(_SHRINKAGE_KEY, ";".join(arenas))
        return run_options

    def _run_state(self) -> threading.local:
        # per thread, so that concurrent calls on one model don't defer each other's shrinkage
        return self.__dict__.setdefault("_thread_run_state", threading.local())

    def _grows_arenas(self, onnx_input: dict[str, Any]) -> bool:
        """Whether a run on these inputs can grow the arenas past what small text runs need.

        A batch within the default token budget of texts up to `ATTENTION_LENGTH` tokens leaves
        little memory in the arenas, and freeing it would only make the next call allocate it
        again. Longer texts need attention memory that grows with the square of their length.
        Image inputs always count as large.
        """
        input_ids = onnx_input.get("input_ids")
        if input_ids is None or np.ndim(input_ids) != 2:
            return True
        if any(np.ndim(value) > 2 for value in onnx_input.values()):
            return True
        rows, length = np.shape(input_ids)
        return length > ATTENTION_LENGTH or rows * length > self._kept_arena_tokens

    def _shrink_at_window_ends(self, windows: Iterable[list[B]]) -> Iterable[B]:
        """Yield the batches of each window so that only a window's last batch shrinks the arenas,
        if a batch since the last shrink grew them (see `_grows_arenas`).

        Without this, every run with large inputs shrinks the arenas, which frees memory that the
        next batch allocates again and costs time. A window's input is read before its first batch
        runs, so its last batch is the last run before fastembed reads more input or the call ends:
        shrinking there still releases the memory whenever a call ends or waits for input, and
        needs no reading ahead.
        """
        try:
            for window in windows:
                for i, batch in enumerate(window):
                    # looked up at every batch: a generator can be resumed from another thread
                    self._run_state().defer_shrinkage = i < len(window) - 1
                    yield batch
        finally:
            # a batch that was yielded but never ran must not defer another call's shrinkage
            self._run_state().defer_shrinkage = False

    def _length_sorted_batches(
        self,
        items: Iterable[Any],
        batch_size: int,
        token_counts: Callable[[list[Any]], list[int]],
        tokenizer: CompatTokenizer | None = None,
        type_ids: bool = False,
        parallel: bool = False,
    ) -> Iterable[tuple[list[int], Any]]:
        """With the tokenizer embedding uses, batches are the encodings that counted their tokens."""
        budget: dict[str, Any] = {
            "max_batch_tokens": self._batch_token_budget(),
            "attention_heads": self._attention_heads,
            "chunks": (1, 0) if parallel else self._batch_chunks(),
        }
        windows: Iterable[list[tuple[list[int], Any]]]
        if tokenizer is None:

            def padded_counts(chunk: list[Any]) -> list[int]:
                counts = token_counts(chunk)  # loads the tokenizer with lazy_load
                padding = self.tokenizer.padding if self.tokenizer is not None else None
                return [padded_length(count, padding) for count in counts]

            windows = iter_length_sorted_windows(items, batch_size, padded_counts, **budget)
        else:
            padding = tokenizer.padding
            assert padding is not None
            encode = partial(self._encode_window, tokenizer, type_ids=type_ids)
            windows = (
                [
                    (indices, TokenBatch.from_encoded(encoded, padding))
                    for indices, encoded in window
                ]
                for window in iter_encoded_windows(
                    items, batch_size, encode, padding=padding, **budget
                )
            )
        return chain.from_iterable(windows) if parallel else self._shrink_at_window_ends(windows)

    @staticmethod
    def _encode_window(
        tokenizer: CompatTokenizer, items: list[Any], type_ids: bool = False, batch_size: int = 256
    ) -> list[NDArray[np.int32]]:
        left = tokenizer.padding is not None and tokenizer.padding["direction"] == "left"
        encoded: list[NDArray[np.int32]] = []
        for batch in iter_batch(items, batch_size):
            for encoding in tokenizer.encode_batch_fast(batch):
                length = sum(encoding.attention_mask)
                tokens = slice(len(encoding) - length, None) if left else slice(length)
                ids = encoding.ids[tokens]
                if type_ids:
                    encoded.append(np.array((ids, encoding.type_ids[tokens]), dtype=np.int32).T)
                else:
                    encoded.append(np.array(ids, dtype=np.int32))
        return encoded

    def _match_int32_inputs(self, onnx_input: dict[str, Any]) -> dict[str, Any]:
        """Match int32 graph inputs without changing the arrays used for post-processing."""
        assert self.model is not None
        converted = {}
        for node in self.model.get_inputs():
            if node.type != "tensor(int32)":
                continue
            name = node.name
            values = onnx_input.get(name)
            if not isinstance(values, np.ndarray) or values.dtype != np.int64:
                continue
            int32_values = values.astype(np.int32)
            if np.any(int32_values != values):
                raise ValueError(f"ONNX input {name!r} contains values outside the int32 range")
            converted[name] = int32_values
        return {**onnx_input, **converted} if converted else onnx_input

    def _run_model_with_shrinkage(
        self, output_names: list[str] | None, onnx_input: dict[str, Any]
    ) -> list[Any]:
        # a deferral applies to the next run only, so that a run outside the window, e.g. a query
        # between two batches of a paused call, still shrinks
        state = self._run_state()
        defer = getattr(state, "defer_shrinkage", False)
        state.defer_shrinkage = False
        onnx_input = self._match_int32_inputs(onnx_input)
        # the arenas keep what the largest run since the last shrink needed, so a small run after a
        # large one shrinks them too; per model, not per thread, as threads share the arenas
        grows = self._grows_arenas(onnx_input)
        with self._arena_lock:
            shrink = (self._arenas_grown or grows) and not defer and self._shrink_arenas
            if shrink:
                self._arenas_grown = False
        run_options = self.run_options if shrink else None
        try:
            return self.model.run(output_names, onnx_input, run_options)  # type: ignore[union-attr]
        except InvalidArgument:
            if run_options is None:
                raise
            # Builds with jemalloc, mimalloc, AddressSanitizer, or 32 bits have no CPU arena and
            # reject "cpu:0", and Python can't detect them, so retry without "cpu:0". The GPU
            # entries come from fastembed's own checks; if onnxruntime rejects them as well,
            # retry without the list.
            arenas = run_options.get_run_config_entry(_SHRINKAGE_KEY).split(";")
            accepted = [arena for arena in arenas if arena != "cpu:0"]
            if accepted == arenas:
                accepted = []
            fallback = self._shrink_run_options(accepted)
            try:
                outputs = self.model.run(output_names, onnx_input, fallback)  # type: ignore[union-attr]
            except InvalidArgument:
                if fallback is None:
                    raise
                accepted, fallback = [], None
                outputs = self.model.run(output_names, onnx_input)  # type: ignore[union-attr]
            releases = (
                f"releases arena memory only for {';'.join(accepted)}"
                if accepted
                else "doesn't release arena memory"
            )
            logger.warning(
                f"onnxruntime rejected the memory arena shrink list {';'.join(arenas)}, so "
                f"fastembed {releases}."
            )
            self.run_options = fallback
            return outputs
        finally:
            # marked after the run: a shrink during it can't free the memory it uses
            if grows and not shrink:
                with self._arena_lock:
                    self._arenas_grown = True

    @classmethod
    def _select_exposed_session_options(cls, model_kwargs: dict[str, Any]) -> dict[str, Any]:
        """A convenience method to select the exposed session options in models

        Args:
            model_kwargs (dict[str, Any]): The model kwargs.

        Returns:
            dict[str, Any]: a dict with filtered exposed session options.
        """
        return {k: v for k, v in model_kwargs.items() if k in cls.EXPOSED_SESSION_OPTIONS}

    @staticmethod
    def _select_max_batch_tokens(model_kwargs: dict[str, Any]) -> int | None:
        """The `max_batch_tokens` model option, None when it isn't set.

        Raises:
            ValueError: If it is set to anything but an int >= 0.
        """
        max_batch_tokens = model_kwargs.get("max_batch_tokens")
        if max_batch_tokens is not None and (
            isinstance(max_batch_tokens, bool)
            or not isinstance(max_batch_tokens, int)
            or max_batch_tokens < 0
        ):
            raise ValueError(f"max_batch_tokens must be an int >= 0, got {max_batch_tokens!r}")
        return max_batch_tokens

    @classmethod
    def add_extra_session_options(
        cls, session_options: ort.SessionOptions, extra_options: dict[str, Any]
    ) -> None:
        """Add extra session options to the existing options object in-place

        Args:
            session_options (ort.SessionOptions): The existing session options object.
            extra_options (dict[str, Any]): The extra session options available in cls.EXPOSED_SESSION_OPTIONS.

        Returns:
            None
        """
        for option in extra_options:
            assert option in cls.EXPOSED_SESSION_OPTIONS, (
                f"{option} is unknown or not exposed (exposed options: {cls.EXPOSED_SESSION_OPTIONS})"
            )
        if "enable_cpu_mem_arena" in extra_options:
            session_options.enable_cpu_mem_arena = extra_options["enable_cpu_mem_arena"]

    def load_onnx_model(self) -> None:
        raise NotImplementedError("Subclasses must implement this method")

    def onnx_embed(self, *args: Any, **kwargs: Any) -> OnnxOutputContext:
        raise NotImplementedError("Subclasses must implement this method")


class EmbeddingWorker(Worker, Generic[T]):
    def init_embedding(
        self,
        model_name: str,
        cache_dir: str,
        **kwargs: Any,
    ) -> OnnxModel[T]:
        raise NotImplementedError()

    def __init__(
        self,
        model_name: str,
        cache_dir: str,
        **kwargs: Any,
    ):
        self.model = self.init_embedding(model_name, cache_dir, **kwargs)
        self.model._shrink_arenas = False

    @classmethod
    def start(cls, model_name: str, cache_dir: str, **kwargs: Any) -> "EmbeddingWorker[T]":
        return cls(model_name=model_name, cache_dir=cache_dir, **kwargs)

    def process(self, items: Iterable[tuple[int, Any]]) -> Iterable[tuple[int, Any]]:
        raise NotImplementedError("Subclasses must implement this method")
