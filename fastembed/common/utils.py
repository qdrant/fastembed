import os
import re
import sys
import tempfile
import unicodedata
from collections.abc import Callable, Iterable, Sized
from dataclasses import dataclass
from itertools import chain, islice
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray

from fastembed.common.types import NumpyArray

T = TypeVar("T")
E = TypeVar("E", bound=Sized)


def normalize(input_array: NumpyArray, p: int = 2, dim: int = 1, eps: float = 1e-12) -> NumpyArray:
    if input_array.dtype == np.float16:
        # the sum of squares overflows float16 (max 65504) already for moderate values,
        # which turns the norm into inf and the embedding into zeros
        return normalize(input_array.astype(np.float32), p=p, dim=dim, eps=eps).astype(np.float16)

    # Calculate the Lp norm along the specified dimension. Suppress intermediate
    # overflow warnings for floating inputs since overflowing finite rows are rescaled below.
    norm: NDArray[Any]
    if np.issubdtype(input_array.dtype, np.floating):
        with np.errstate(over="ignore"):
            norm = np.linalg.norm(input_array, ord=p, axis=dim, keepdims=True)
        if np.isinf(norm).any():
            scale = np.max(np.abs(input_array), axis=dim, keepdims=True)
            overflow = np.isinf(norm) & np.isfinite(scale) & (scale > 0)
            if overflow.any():
                normalized_array = input_array / np.maximum(norm, eps)
                safe_scale: NDArray[Any] = np.where(overflow, scale, 1.0).astype(
                    input_array.dtype, copy=False
                )
                scaled = input_array / safe_scale
                scaled_norm = np.linalg.norm(scaled, ord=p, axis=dim, keepdims=True)
                scaled_eps: NDArray[Any] = np.divide(
                    np.float64(eps),
                    safe_scale.astype(np.float64),
                    out=np.zeros(safe_scale.shape, dtype=np.float64),
                    where=overflow,
                )
                safe_scaled_norm: NDArray[Any] = np.where(
                    overflow, np.maximum(scaled_norm.astype(np.float64), scaled_eps), 1.0
                )
                rescaled = (scaled.astype(np.float64) / safe_scaled_norm).astype(
                    input_array.dtype, copy=False
                )
                np.copyto(
                    normalized_array,
                    rescaled,
                    where=np.broadcast_to(overflow, input_array.shape),
                )
                return normalized_array
    else:
        norm = np.linalg.norm(input_array, ord=p, axis=dim, keepdims=True)
    norm = np.maximum(norm, eps)  # Avoid division by zero
    normalized_array = input_array / norm
    return normalized_array


def mean_pooling(input_array: NumpyArray, attention_mask: NDArray[np.int64]) -> NumpyArray:
    """Average the embeddings of the tokens which the attention mask marks as real.

    The sum is accumulated in float64, so the result is float64 for any input dtype,
    callers cast it back to the dtype of the model once post-processing is done.
    """
    # `where` skips the padding without materializing a (batch_size, seq_len, dim) mask
    sum_embeddings = np.sum(
        input_array, axis=1, where=attention_mask[:, :, np.newaxis].astype(bool), dtype=np.float64
    )
    sum_mask = np.sum(attention_mask, axis=1, keepdims=True)
    pooled_embeddings = sum_embeddings / np.maximum(sum_mask, 1e-9)
    return pooled_embeddings


def first_token_pooling(
    input_array: NumpyArray, attention_mask: NDArray[np.int64] | None
) -> NumpyArray:
    """Take the first non-padding token's embedding in each sequence."""
    if attention_mask is None or np.all(attention_mask[:, 0]):
        return input_array[:, 0]

    first_token_indices = np.argmax(attention_mask, axis=1)
    return input_array[np.arange(input_array.shape[0]), first_token_indices]


def last_token_pooling(input_array: NumpyArray, attention_mask: NDArray[np.int64]) -> NumpyArray:
    """Take the embedding of the last non-padding token of each sequence.

    Locates the last position the attention mask marks as real, so it holds whichever
    side the tokenizer pads on.
    """
    last_token_indices = attention_mask.shape[1] - 1 - np.argmax(attention_mask[:, ::-1], axis=1)
    return input_array[np.arange(input_array.shape[0]), last_token_indices]


def iter_batch(iterable: Iterable[T], size: int) -> Iterable[list[T]]:
    """Validate the batch size immediately and consume the iterable lazily.

    >>> list(iter_batch([1,2,3,4,5], 3))
    [[1, 2, 3], [4, 5]]
    """
    if size < 1:
        raise ValueError(f"batch_size must be >= 1, got {size}")

    def batches() -> Iterable[list[T]]:
        source_iter = iter(iterable)
        while source_iter:
            b = list(islice(source_iter, size))
            if len(b) == 0:
                break
            yield b

    return batches()


# padded tokens per batch, see `iter_length_sorted_windows`
MAX_BATCH_TOKENS = 2048
# texts longer than this get a budget scaled by the model's attention heads
ATTENTION_LENGTH = 512
# the most attention heads of any supported model, the head count the budget is set for
ATTENTION_HEADS = 16


def iter_length_sorted_windows(
    texts: Iterable[T],
    batch_size: int,
    token_counts: Callable[[list[T]], list[int]],
    window_batches: int = 8,
    max_batch_tokens: int | None = None,
    attention_heads: int | None = None,
    chunks: tuple[int, int] = (1, 0),
) -> Iterable[list[tuple[list[int], list[T]]]]:
    """Batch texts of similar length together, sorting within windows of `window_batches` batches.

    Yields the batches of one window at a time, as (indices in `texts`, texts) pairs; the texts of
    the next window are read only after that.

    A larger window saves more padding, but reads more texts ahead and delays the first output.
    Length is the token count after truncation, so truncated texts tie and keep their order.
    `token_counts` gets a whole window, so a tokenizer can count it in batches.

    `max_batch_tokens` (e.g. `MAX_BATCH_TOKENS`) caps a batch below `batch_size` texts: it holds
    at most that many padded tokens (texts x the longest text). Past `ATTENTION_LENGTH` tokens the
    budget is multiplied by `ATTENTION_HEADS` / `attention_heads`: a model with fewer heads has
    less attention per text (heads x length x length scores), so it batches more texts for the
    same attention work, which onnxruntime's CPU attention, split over texts x heads, needs to keep
    its threads busy. A single text always makes a batch. `chunks` is (rows, length): batches of
    texts up to `length` tokens hold whole chunks of `rows` texts, at least one, e.g. the 16 rows
    CoreML runs at once and pads smaller batches to.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    heads = attention_heads or ATTENTION_HEADS
    rows, rows_length = chunks
    offset = 0
    for window in iter_batch(texts, batch_size * window_batches):
        lengths = token_counts(window)
        order = sorted(range(len(window)), key=lambda i: lengths[i], reverse=True)
        batches = []
        start = 0
        while start < len(order):
            size = batch_size
            longest = max(lengths[order[start]], 1)
            if max_batch_tokens is not None:
                budget = max_batch_tokens
                if longest > ATTENTION_LENGTH:
                    budget = max_batch_tokens * ATTENTION_HEADS // heads
                size = max(1, min(size, budget // longest))
                if longest <= rows_length:
                    size = min(batch_size, max(rows, size - size % rows))
            indices = order[start : start + size]
            batches.append(([offset + i for i in indices], [window[i] for i in indices]))
            start += size
        yield batches
        offset += len(window)


def iter_encoded_windows(
    texts: Iterable[T],
    batch_size: int,
    encode: Callable[[list[T]], list[E]],
    window_batches: int = 8,
    max_batch_tokens: int | None = None,
    attention_heads: int | None = None,
    chunks: tuple[int, int] = (1, 0),
    padding: dict[str, Any] | None = None,
) -> Iterable[list[tuple[list[int], list[E]]]]:
    """`iter_length_sorted_windows` over each window's encodings, counting their padded lengths."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    windows = (encode(window) for window in iter_batch(texts, batch_size * window_batches))
    return iter_length_sorted_windows(
        chain.from_iterable(windows),
        batch_size,
        lambda window: [padded_length(len(encoding), padding) for encoding in window],
        window_batches,
        max_batch_tokens,
        attention_heads,
        chunks,
    )


def padded_length(length: int, padding: dict[str, Any] | None) -> int:
    """The width the tokenizer pads a batch whose longest text has `length` tokens to."""
    if not padding:
        return length
    # a fixed length, e.g. SigLIP's 64, pads every batch to at least that
    length = max(length, padding.get("length") or 0)
    if multiple := padding.get("pad_to_multiple_of"):
        length = -(-length // multiple) * multiple
    return length


@dataclass(frozen=True)
class TokenBatch:
    """Unpadded token ids of a batch, rows of (id, type id) for pairs, padded as `padding` says."""

    tokens: NDArray[np.int32]
    lengths: NDArray[np.int64]
    padding: dict[str, Any]

    @classmethod
    def from_encoded(
        cls, encoded: list[NDArray[np.int32]], padding: dict[str, Any]
    ) -> "TokenBatch":
        lengths = np.array([len(tokens) for tokens in encoded], dtype=np.int64)
        return cls(np.concatenate(encoded), lengths, padding)

    def pad(self) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64] | None]:
        width = padded_length(int(self.lengths.max(initial=0)), self.padding)
        positions = np.arange(width)
        if self.padding.get("direction") == "left":
            mask = positions >= width - self.lengths[:, None]
        else:
            mask = positions < self.lengths[:, None]
        input_ids = np.full(mask.shape, self.padding["pad_id"], dtype=np.int64)
        type_ids = None
        if self.tokens.ndim == 1:
            input_ids[mask] = self.tokens
        else:
            input_ids[mask] = self.tokens[:, 0]
            type_ids = np.full(mask.shape, self.padding["pad_type_id"], dtype=np.int64)
            type_ids[mask] = self.tokens[:, 1]
        return input_ids, mask.astype(np.int64), type_ids


def restore_order(indexed_outputs: Iterable[tuple[list[int], Iterable[T]]]) -> Iterable[T]:
    pending: dict[int, T] = {}
    next_index = 0
    for indices, outputs in indexed_outputs:
        pending.update(zip(indices, outputs, strict=True))
        while next_index in pending:
            yield pending.pop(next_index)
            next_index += 1


def define_cache_dir(cache_dir: str | None = None) -> Path:
    """
    Define the cache directory for fastembed
    """
    if cache_dir is None:
        default_cache_dir = os.path.join(tempfile.gettempdir(), "fastembed_cache")
        cache_path = Path(os.getenv("FASTEMBED_CACHE_PATH", default_cache_dir))
    else:
        cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    return cache_path


# the process's cgroups: "0::<path>" for v2, "<id>:<controllers>:<path>" for each v1 hierarchy
PROC_SELF_CGROUP = Path("/proc/self/cgroup")
CGROUP_V2_ROOT = Path("/sys/fs/cgroup")
CGROUP_V1_CPU_ROOT = Path("/sys/fs/cgroup/cpu")
# the CPU quota of a cgroup: v2 keeps "<quota> <period>" in one file, v1 in two
CGROUP_V2_CPU_MAX = "cpu.max"
CGROUP_V1_CPU_QUOTA = "cpu.cfs_quota_us"
CGROUP_V1_CPU_PERIOD = "cpu.cfs_period_us"
# the quota values of a cgroup without a CPU limit, in v2 and v1
CGROUP_NO_QUOTA = ("max", "-1")
# a directory per CPU; topology/thread_siblings_list names the CPUs sharing its core (hyperthreads)
CPU_SYSFS = Path("/sys/devices/system/cpu")


def available_cpu_count() -> int:
    """CPUs this process may use.

    On Linux that's the smaller of the affinity mask (taskset, a container's cpuset) and the
    cgroup CPU quota (`docker --cpus`, Kubernetes CPU limits), which `os.cpu_count()` ignores.
    """
    count = os.cpu_count() or 1
    if not sys.platform.startswith("linux"):
        return count
    # separate tries, so that a failed affinity call (a sandbox may block it) keeps the quota
    try:
        # the cap keeps Python 3.13's PYTHON_CPU_COUNT override, which only os.cpu_count() honors
        count = min(count, len(os.sched_getaffinity(0)))
    except Exception:  # noqa: BLE001, S110
        pass
    quota = _cgroup_cpu_limit()
    return count if quota is None else min(count, quota)


def available_core_count() -> int:
    """Cores this process may use: `available_cpu_count()`, but on Linux at most one per core of
    the allowed CPUs, counting a core's hyperthreads once.

    For onnxruntime threads and workers: on a host with hyperthreads, one per core ran faster than
    one per hyperthread unless only a few cores were allowed, and workers need half the memory.
    """
    count = available_cpu_count()
    cores = allowed_core_count()
    return count if cores is None else min(count, cores)


def allowed_core_count() -> int | None:
    """Cores behind the CPUs this process may use, counting a core's hyperthreads once; None off
    Linux or when sysfs can't be read."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        cpus: Iterable[int] | None = os.sched_getaffinity(0)
    except Exception:  # a sandbox may block the call: count every core  # noqa: BLE001
        cpus = None
    return _core_count(cpus)


def _core_count(cpus: Iterable[int] | None) -> int | None:
    """Cores behind the given CPUs (every CPU when None), None when sysfs can't be read."""
    try:
        if cpus is None:
            paths = list(CPU_SYSFS.glob("cpu[0-9]*"))
        else:
            paths = [CPU_SYSFS / f"cpu{cpu}" for cpu in cpus]
        cores = set()
        for path in paths:
            try:
                cores.add((path / "topology" / "thread_siblings_list").read_text().strip())
            except Exception:  # an offline CPU has no topology  # noqa: BLE001, S112
                continue
        return len(cores) or None
    except Exception:  # noqa: BLE001
        return None


def _cgroup_cpu_limit() -> int | None:
    """Whole CPUs of the tightest quota of the process's cgroup and its ancestors, else None."""
    limits = [_cpu_quota_limit(directory, v2) for directory, v2 in _cgroup_dirs()]
    return min((limit for limit in limits if limit is not None), default=None)


def _cgroup_dirs() -> list[tuple[Path, bool]]:
    """The cgroup mounts, plus the process's nested cgroup and its ancestors, with True for v2."""
    dirs = [(CGROUP_V2_ROOT, True), (CGROUP_V1_CPU_ROOT, False)]
    try:
        for line in PROC_SELF_CGROUP.read_text().splitlines():
            hierarchy, controllers, path = line.split(":", 2)
            v2 = hierarchy == "0"
            if not v2 and "cpu" not in controllers.split(","):
                continue
            root = CGROUP_V2_ROOT if v2 else CGROUP_V1_CPU_ROOT
            parts = [part for part in path.split("/") if part]
            # a container's mount may be its own cgroup only, where the host path leads nowhere
            if ".." not in parts and root.joinpath(*parts).is_dir():
                dirs += [(root.joinpath(*parts[:depth]), v2) for depth in range(1, len(parts) + 1)]
    except Exception:  # noqa: BLE001, S110
        pass
    return dirs


def _cpu_quota_limit(directory: Path, v2: bool) -> int | None:
    """Whole CPUs of a cgroup's v2 or v1 quota, None without a quota or when it can't be read."""
    try:
        # on v2 the v1 mount path may be a cgroup named cpu: read only this hierarchy's format
        if v2:
            quota, period = (directory / CGROUP_V2_CPU_MAX).read_text().split()
        else:
            quota = (directory / CGROUP_V1_CPU_QUOTA).read_text().strip()
            period = (directory / CGROUP_V1_CPU_PERIOD).read_text().strip()
        if quota in CGROUP_NO_QUOTA:
            return None
        return max(1, int(quota) // int(period))
    except Exception:  # noqa: BLE001
        return None


def get_all_punctuation() -> set[str]:
    return {chr(i) for i in range(sys.maxunicode) if unicodedata.category(chr(i)).startswith("P")}


def remove_non_alphanumeric(text: str) -> str:
    return re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
