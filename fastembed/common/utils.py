import os
import re
import sys
import tempfile
import unicodedata
from collections.abc import Callable, Iterable
from itertools import islice
from pathlib import Path
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray

from fastembed.common.types import NumpyArray

T = TypeVar("T")


def normalize(input_array: NumpyArray, p: int = 2, dim: int = 1, eps: float = 1e-12) -> NumpyArray:
    if input_array.dtype == np.float16:
        # the sum of squares overflows float16 (max 65504) already for moderate values,
        # which turns the norm into inf and the embedding into zeros
        return normalize(input_array.astype(np.float32), p=p, dim=dim, eps=eps).astype(np.float16)

    # Calculate the Lp norm along the specified dimension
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
    """Take the first non-padding token's embedding in each sequence.

    Fully masked or empty sequences return zeros.
    """
    if input_array.shape[1] == 0:
        return np.zeros((input_array.shape[0], input_array.shape[2]), dtype=input_array.dtype)

    if attention_mask is None or np.all(attention_mask[:, 0]):
        return input_array[:, 0]

    first_token_indices = np.argmax(attention_mask, axis=1)
    pooled = input_array[np.arange(input_array.shape[0]), first_token_indices]
    # argmax returns 0 for an all-zero row, which is the pad position.
    return np.where(attention_mask.any(axis=1, keepdims=True), pooled, 0)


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


# padded tokens per batch, see `iter_length_sorted_batches`
MAX_BATCH_TOKENS = 2048
# texts longer than this get a budget scaled by the model's attention heads
ATTENTION_LENGTH = 512
# the most attention heads of any supported model, the head count the budget is set for
ATTENTION_HEADS = 16


def iter_length_sorted_windows(
    texts: Iterable[T],
    batch_size: int,
    token_count: Callable[[T], int],
    window_batches: int = 8,
    max_batch_tokens: int | None = None,
    attention_heads: int | None = None,
    unbudgeted_length: int = 0,
) -> Iterable[list[tuple[list[int], list[T]]]]:
    """Batch texts of similar length together, sorting within windows of `window_batches` batches.

    Yields the batches of one window at a time, as (indices in `texts`, texts) pairs; the texts of
    the next window are read only after that.

    A larger window saves more padding, but reads more texts ahead and delays the first output.
    Length is the token count after truncation, so truncated texts tie and keep their order.

    `max_batch_tokens` (e.g. `MAX_BATCH_TOKENS`) caps a batch below `batch_size` texts: it holds
    at most that many padded tokens (texts x the longest text). Past `ATTENTION_LENGTH` tokens the
    budget is multiplied by `ATTENTION_HEADS` / `attention_heads`: a model with fewer heads has
    less attention per text (heads x length x length scores), so it batches more texts for the
    same attention work, which onnxruntime's CPU attention, split over texts x heads, needs to keep
    its threads busy. A single text always makes a batch. Batches whose texts have at most
    `unbudgeted_length` tokens ignore the budget, e.g. the lengths CoreML runs, padded to 16 rows.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    heads = attention_heads or ATTENTION_HEADS
    offset = 0
    for window in iter_batch(texts, batch_size * window_batches):
        lengths = [token_count(text) for text in window]
        order = sorted(range(len(window)), key=lambda i: lengths[i], reverse=True)
        batches = []
        start = 0
        while start < len(order):
            size = batch_size
            longest = max(lengths[order[start]], 1)
            if max_batch_tokens is not None and longest > unbudgeted_length:
                budget = max_batch_tokens
                if longest > ATTENTION_LENGTH:
                    budget = max_batch_tokens * ATTENTION_HEADS // heads
                size = max(1, min(size, budget // longest))
            indices = order[start : start + size]
            batches.append(([offset + i for i in indices], [window[i] for i in indices]))
            start += size
        yield batches
        offset += len(window)


def iter_length_sorted_batches(
    texts: Iterable[T],
    batch_size: int,
    token_count: Callable[[T], int],
    window_batches: int = 8,
    max_batch_tokens: int | None = None,
    attention_heads: int | None = None,
) -> Iterable[tuple[list[int], list[T]]]:
    """The batches of `iter_length_sorted_windows`, one at a time."""
    for window in iter_length_sorted_windows(
        texts, batch_size, token_count, window_batches, max_batch_tokens, attention_heads
    ):
        yield from window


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


# the CPU quota of the process's cgroup: v2 keeps "<quota> <period>" in one file, v1 in two
CGROUP_V2_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")
CGROUP_V1_CPU_QUOTA = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
CGROUP_V1_CPU_PERIOD = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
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
    """Whole CPUs of the cgroup v2 or v1 quota, None without a quota or when it can't be read."""
    try:
        try:
            quota, period = CGROUP_V2_CPU_MAX.read_text().split()
        except Exception:  # no cgroup v2, or a cpu.max that can't be parsed  # noqa: BLE001
            quota = CGROUP_V1_CPU_QUOTA.read_text().strip()
            period = CGROUP_V1_CPU_PERIOD.read_text().strip()
        if quota in CGROUP_NO_QUOTA:
            return None
        return max(1, int(quota) // int(period))
    except Exception:  # noqa: BLE001
        return None


def get_all_punctuation() -> set[str]:
    return {chr(i) for i in range(sys.maxunicode) if unicodedata.category(chr(i)).startswith("P")}


def remove_non_alphanumeric(text: str) -> str:
    return re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
