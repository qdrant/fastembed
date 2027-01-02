import hashlib
import os
import re
import shutil
import threading
import time
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
import onnxruntime as ort
from loguru import logger

from fastembed.common._tokenizers_compat import CompatTokenizer
from fastembed.common.model_description import BaseModelDescription
from fastembed.common.model_management import ModelManagement
from fastembed.common.onnx_external_data import link_external_data
from fastembed.common.onnx_model import OnnxModel, T
from fastembed.common.types import NumpyArray, OnnxProvider

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

OPENVINO_PROVIDER = "OpenVINOExecutionProvider"
OPENVINO_LENGTHS = (64, 128, 256, 512)
DEFAULT_OPENVINO_OPTIONS: dict[str, Any] = {
    "device_type": "AUTO",
    "performance_hint": "LATENCY",
}

D = TypeVar("D", bound=BaseModelDescription)


def requests_openvino(providers: Sequence[OnnxProvider] | None) -> bool:
    if not providers:
        return False
    first = providers[0]
    return (first if isinstance(first, str) else first[0]) == OPENVINO_PROVIDER


def openvino_options(providers: Sequence[OnnxProvider]) -> dict[str, Any]:
    first = providers[0]
    raw = {} if isinstance(first, str) else dict(first[1])
    opts = {**DEFAULT_OPENVINO_OPTIONS, **raw}
    device = opts.get("device_type")
    opts["device_type"] = str(device or "AUTO").upper()
    return opts


def _is_npu_device(device_type: str) -> bool:
    return "NPU" in device_type.upper()


def _sanitize_tag(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "device"


def _import_openvino() -> Any:
    try:
        import openvino as ov

        return ov
    except ImportError as exc:
        raise ImportError(
            "OpenVINOExecutionProvider requires the `openvino` Python package. "
            "Install it with `pip install openvino` (or system package on Linux)."
        ) from exc


def _is_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".fastembed_write_probe_{os.getpid()}_{threading.get_ident()}"
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _output_names_set(out: Any) -> set[str]:
    names: set[str] = set()
    if hasattr(out, "get_names"):
        with suppress(RuntimeError, AttributeError):
            names.update(str(n) for n in out.get_names())
    if not names and hasattr(out, "get_any_name"):
        with suppress(RuntimeError, AttributeError):
            names.add(str(out.get_any_name()))
    return names


class OpenVINORunner:
    """Runs ONNX embedding models via native OpenVINO Runtime (NPU / GPU / CPU / AUTO).

    Uses static-shape sequence-length bucketing (with `batch_size=1` by default on Intel NPU
    to avoid VPUX multi-batch compilation failures) and on-disk compiled blob caching via
    `CACHE_DIR`. Any unsupported shape or compilation failure transparently falls back to the
    companion ONNX Runtime CPU session.
    """

    def __init__(
        self,
        model_path: Path,
        cache_dir: Path,
        cpu_session: ort.InferenceSession,
        options: dict[str, Any],
        max_length: int | None = None,
        lengths: Sequence[int] | None = None,
        cpu_run: Callable[[list[str] | None, dict[str, NumpyArray]], list[NumpyArray]]
        | None = None,
    ) -> None:
        raw_lengths = (
            options["lengths"]
            if "lengths" in options and options["lengths"] is not None
            else (lengths if lengths is not None else OPENVINO_LENGTHS)
        )
        if not isinstance(raw_lengths, Sequence) or isinstance(raw_lengths, (str, bytes)):
            raise TypeError(
                f"OpenVINO lengths must be a sequence of positive ints, got {raw_lengths!r}"
            )
        if len(raw_lengths) == 0 or not all(
            isinstance(size, int) and not isinstance(size, bool) and size > 0
            for size in raw_lengths
        ):
            raise ValueError(f"OpenVINO lengths must be positive ints, got {raw_lengths!r}")
        sizes = sorted(set(raw_lengths))
        if max_length is not None and sizes[-1] > max_length:
            sizes = [size for size in sizes if size < max_length] + [max_length]

        self.inputs = cpu_session.get_inputs()
        self.outputs = cpu_session.get_outputs()
        self.tokens = any(model_input.name == "input_ids" for model_input in self.inputs)
        self.lengths = tuple(sizes) if self.tokens else (0,)
        self.model_path = Path(model_path)
        self.cache_dir = Path(cache_dir)
        self.cpu_run = cpu_run or cpu_session.run
        self.options = dict(options)
        self.device_type = str(self.options.get("device_type") or "AUTO").upper()

        raw_batch = self.options.get("batch_size", 1)
        if isinstance(raw_batch, bool) or not isinstance(raw_batch, int) or raw_batch < 1:
            raise ValueError(f"OpenVINO batch_size must be a positive int, got {raw_batch!r}")
        self.batch_size = raw_batch

        self._ov = _import_openvino()
        self._core = self._ov.Core()
        self._base_model: Any | None = None
        self._compiled: dict[int, Any] = {}
        self._failed_lengths: set[int] = set()
        self._lock = threading.Lock()
        self._cache_writable = True

    @contextmanager
    def _lock_cache(self, bucket_cache: Path) -> Iterator[None]:
        if fcntl is None or not self._cache_writable:
            yield
            return
        lock_file = bucket_cache.parent / f".{bucket_cache.name}.lock"
        fh = None
        try:
            bucket_cache.parent.mkdir(parents=True, exist_ok=True)
            fh = lock_file.open("w")
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        except OSError:
            if fh is not None:
                fh.close()
                fh = None
        try:
            yield
        finally:
            if fh is not None:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                finally:
                    fh.close()

    def _compile_config(self, bucket_cache: Path | None) -> dict[str, Any]:
        config: dict[str, Any] = {}
        perf_hint = self.options.get("performance_hint")
        if perf_hint:
            config["PERFORMANCE_HINT"] = str(perf_hint)
        num_streams = self.options.get("num_streams")
        if num_streams is not None and not _is_npu_device(self.device_type):
            config["NUM_STREAMS"] = str(num_streams)
        if bucket_cache is not None and self._cache_writable:
            if _is_dir_writable(bucket_cache):
                config["CACHE_DIR"] = str(bucket_cache)
            else:
                self._cache_writable = False
                logger.warning(
                    f"OpenVINO cache directory {bucket_cache} is not writable; disabling blob cache."
                )
        if _is_npu_device(self.device_type) and self.options.get("npu_turbo"):
            config["NPU_TURBO"] = "YES"
        return config

    def _ensure_base_model(self) -> Any:
        if self._base_model is None:
            self._base_model = self._core.read_model(str(self.model_path))
        return self._base_model

    def _prepare_model(self, length: int) -> Any:
        base_model = self._ensure_base_model()
        # Clone so reshaping one bucket never mutates another bucket's graph
        model = (
            base_model.clone()
            if hasattr(base_model, "clone")
            else self._core.read_model(str(self.model_path))
        )
        if length > 0:
            new_shapes: dict[Any, list[int]] = {}
            for inp in model.inputs:
                ps = inp.get_partial_shape()
                if ps.rank.is_static and ps.rank.get_length() == 2:
                    new_shapes[inp] = [self.batch_size, length]
            if new_shapes:
                model.reshape(new_shapes)
        return model

    def _compile_for_length(self, length: int) -> Any:
        bucket_tag = f"{_sanitize_tag(self.device_type)}_b{self.batch_size}_l{length}"
        bucket_cache = self.cache_dir / bucket_tag

        with self._lock_cache(bucket_cache):
            model = self._prepare_model(length)
            config = self._compile_config(bucket_cache)
            start = time.perf_counter()
            try:
                compiled = self._core.compile_model(model, self.device_type, config)
            except Exception as exc:
                if "CACHE_DIR" not in config:
                    raise
                logger.warning(
                    f"OpenVINO cached compile failed for {bucket_tag} ({exc}); "
                    "clearing cache and retrying without CACHE_DIR."
                )
                shutil.rmtree(bucket_cache, ignore_errors=True)
                fresh_model = self._prepare_model(length)
                no_cache_cfg = self._compile_config(None)
                compiled = self._core.compile_model(fresh_model, self.device_type, no_cache_cfg)

        elapsed = time.perf_counter() - start
        logger.info(
            f"Compiled OpenVINO model on {self.device_type} (batch={self.batch_size}, len={length}) "
            f"in {elapsed:.2f}s"
        )
        return compiled

    def compiled_model(self, length: int) -> Any | None:
        if length in self._failed_lengths:
            return None
        if length not in self._compiled:
            with self._lock:
                if length in self._failed_lengths:
                    return None
                if length not in self._compiled:
                    try:
                        self._compiled[length] = self._compile_for_length(length)
                    except Exception as exc:  # noqa: BLE001 - intentional fallback to CPU
                        logger.warning(
                            f"OpenVINO compilation failed on {self.device_type} for length={length}: "
                            f"{exc}. Falling back to CPU for this shape."
                        )
                        self._failed_lengths.add(length)
                        return None
        return self._compiled[length]

    def warmup(self, lengths: Sequence[int] | None = None) -> None:
        if not self.tokens:
            return
        target = lengths or (self.lengths[0],)
        for length in dict.fromkeys(target):
            if length not in self.lengths:
                raise ValueError(f"{length} is not among OpenVINO lengths {self.lengths}")
            self.compiled_model(length)

    def select_length(self, used: int) -> int | None:
        return next((size for size in self.lengths if size >= used), None)

    def _run_compiled(
        self,
        compiled: Any,
        feed: dict[str, NumpyArray],
        output_names: list[str] | None,
    ) -> list[NumpyArray]:
        # Use infer_new_request for thread-safety when concurrent callers share one runner.
        if hasattr(compiled, "infer_new_request"):
            result = compiled.infer_new_request(feed)
        else:
            result = compiled(feed)

        if output_names:
            out_map: dict[str, NumpyArray] = {}
            for out in compiled.outputs:
                arr = cast(NumpyArray, np.array(result[out], copy=True))
                for name in _output_names_set(out):
                    out_map[name] = arr
            missing = [name for name in output_names if name not in out_map]
            if missing:
                raise KeyError(f"Requested output(s) {missing!r} not found in OpenVINO outputs")
            return [out_map[name] for name in output_names]
        return [cast(NumpyArray, np.array(result[out], copy=True)) for out in compiled.outputs]

    def run(
        self, onnx_input: dict[str, NumpyArray], output_names: list[str] | None = None
    ) -> list[NumpyArray]:
        if not self.tokens:
            return self.cpu_run(output_names, onnx_input)

        if any(value.ndim != 2 for value in onnx_input.values()):
            return self.cpu_run(output_names, onnx_input)

        rows, width = onnx_input["input_ids"].shape
        if rows == 0:
            return self.cpu_run(output_names, onnx_input)

        mask = onnx_input.get("attention_mask")
        used = width if mask is None else int(np.flatnonzero(mask.any(axis=0)).max(initial=0)) + 1
        length = self.select_length(used)
        if length is None or (mask is None and length != width):
            return self.cpu_run(output_names, onnx_input)

        compiled = self.compiled_model(length)
        if compiled is None:
            return self.cpu_run(output_names, onnx_input)

        chunks_out: list[list[NumpyArray]] = []
        try:
            for start in range(0, rows, self.batch_size):
                end = min(start + self.batch_size, rows)
                n = end - start
                pad_rows = self.batch_size - n
                pad_cols = length - used
                feed: dict[str, NumpyArray] = {}
                for name, value in onnx_input.items():
                    sub = value[start:end, :used]
                    if pad_rows > 0 or pad_cols > 0:
                        sub = np.pad(
                            sub, ((0, pad_rows), (0, pad_cols)), mode="constant", constant_values=0
                        )
                    feed[name] = cast(NumpyArray, np.ascontiguousarray(sub))

                raw_outputs = self._run_compiled(compiled, feed, output_names)
                sliced: list[NumpyArray] = []
                for out in raw_outputs:
                    out_slice = np.array(out[:n], copy=True)
                    if out_slice.ndim >= 3 and out_slice.shape[1] == length:
                        restored = np.zeros(
                            (n, width, *out_slice.shape[2:]), dtype=out_slice.dtype
                        )
                        restored[:, :used] = out_slice[:, :used]
                        out_slice = restored
                    sliced.append(cast(NumpyArray, out_slice))
                chunks_out.append(sliced)
        except Exception as exc:  # noqa: BLE001 - intentional fallback to CPU
            logger.warning(
                f"OpenVINO inference failed on {self.device_type} (len={length}): {exc}. "
                "Falling back to CPU."
            )
            return self.cpu_run(output_names, onnx_input)

        return [cast(NumpyArray, np.concatenate(parts, axis=0)) for parts in zip(*chunks_out)]


class OpenVINOMixin(OnnxModel[T], ModelManagement[D]):
    model_name: str
    model_description: D
    providers: Sequence[OnnxProvider] | None
    threads: int | None
    cache_dir: str | None
    lazy_load: bool
    _extra_session_options: dict[str, Any]
    _local_files_only: bool
    _specific_model_path: str | None

    _openvino_dir: Path | None = None
    _openvino_model_file: str | None = None
    _openvino_runner: OpenVINORunner | None = None
    _openvino_lengths: Sequence[int] | None = None

    def _init_openvino(self, lengths: Sequence[int] | None = None) -> None:
        self._openvino_lengths = lengths
        if not requests_openvino(self.providers):
            return
        # Fail fast if `openvino` is not installed before downloading extra model exports.
        _import_openvino()
        # Prefer standard unfused ONNX export (same as CoreML export) when available,
        # because ORT-fused model_optimized.onnx often contains com.microsoft custom ops.
        coreml = getattr(self.model_description, "coreml", None)
        if coreml is not None and coreml.sources is not None and not self._specific_model_path:
            export = replace(
                self.model_description,
                sources=coreml.sources,
                model_file=coreml.model_file or self.model_description.model_file,
                additional_files=[],
            )
            try:
                self._openvino_dir = self.download_model(
                    export,
                    str(self.cache_dir),
                    optional=True,
                    local_files_only=self._local_files_only,
                )
                self._openvino_model_file = export.model_file
                return
            except (OSError, ValueError) as exc:
                warnings.warn(
                    f"Could not download standard ONNX export {coreml.sources.hf} for OpenVINO "
                    f"({exc}); falling back to default model file.",
                    stacklevel=3,
                )
        self._openvino_dir = self._model_dir
        self._openvino_model_file = self.model_description.model_file

    def _load_openvino_model(self) -> None:
        assert self._openvino_dir is not None and self._openvino_model_file is not None
        ov = _import_openvino()
        additional_files = (
            []
            if self._openvino_dir != self._model_dir
            else self.model_description.additional_files
        )
        # Keep a CPU ONNX Runtime session for tokenizer input metadata & fallback
        self._load_onnx_model(
            model_dir=self._openvino_dir,
            model_file=self._openvino_model_file,
            threads=self.threads,
            providers=["CPUExecutionProvider"],
            extra_session_options=self._extra_session_options,
            additional_files=additional_files,
        )
        try:
            model_path = link_external_data(
                self._openvino_dir, self._openvino_model_file, additional_files
            )
        except OSError:
            model_path = self._openvino_dir / self._openvino_model_file

        assert self.model is not None and self.cache_dir
        files = [
            self._openvino_dir / name for name in (self._openvino_model_file, *additional_files)
        ]
        stats = [
            (stat.st_size, stat.st_mtime_ns, stat.st_ino)
            for stat in map(os.stat, filter(Path.is_file, files))
        ]
        options = openvino_options(self.providers)  # type: ignore[arg-type]
        key_src = repr(
            (
                str(model_path),
                stats,
                options.get("device_type"),
                options.get("performance_hint"),
                options.get("npu_turbo"),
                options.get("num_streams"),
                getattr(ov, "__version__", ""),
            )
        )
        key = hashlib.sha256(key_src.encode()).hexdigest()[:16]
        cache_root = Path(options.pop("cache_dir", None) or Path(self.cache_dir) / "openvino")
        tokenizer: CompatTokenizer | None = getattr(self, "tokenizer", None)
        self._openvino_runner = OpenVINORunner(
            model_path=model_path,
            cache_dir=cache_root / self.model_name.replace("/", "--") / key,
            cpu_session=self.model,
            options=options,
            max_length=(tokenizer.truncation or {}).get("max_length") if tokenizer else None,
            lengths=self._openvino_lengths,
            cpu_run=self._run_openvino_cpu_fallback,
        )

    def warmup(self, lengths: Sequence[int] | None = None) -> None:
        if self._openvino_dir is not None:
            if self._openvino_runner is None:
                self._load_openvino_model()
            assert self._openvino_runner is not None
            self._openvino_runner.warmup(lengths)
            return
        parent_warmup = getattr(super(), "warmup", None)
        if callable(parent_warmup):
            parent_warmup(lengths)

    def _run_openvino_cpu_fallback(
        self, output_names: list[str] | None, onnx_input: dict[str, Any]
    ) -> list[Any]:
        self._run_state().defer_shrinkage = False
        return OnnxModel._run_model_with_shrinkage(self, output_names, onnx_input)

    def _resolve_parallel(self, parallel: int | None) -> int | None:
        if parallel is None or self._openvino_dir is None:
            return super()._resolve_parallel(parallel)
        warnings.warn(
            f"parallel={parallel} is ignored with OpenVINO, which runs in-process on the accelerator.",
            stacklevel=5,
        )
        return None

    def _run_model_with_shrinkage(
        self, output_names: list[str] | None, onnx_input: dict[str, Any]
    ) -> list[Any]:
        if self._openvino_runner is not None:
            return self._openvino_runner.run(onnx_input, output_names)
        return super()._run_model_with_shrinkage(output_names, onnx_input)
