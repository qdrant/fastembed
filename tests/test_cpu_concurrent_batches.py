"""Focused, offline tests for the opt-in bounded CPU inference path.

Run from the FastEmbed repository root after applying the patch:
  python -m pytest -q tests/test_cpu_concurrent_batches.py
"""

import threading
import time

import numpy as np
import pytest

from fastembed.common.onnx_model import OnnxOutputContext
from fastembed.text.onnx_text_model import OnnxTextModel


class FakeSession:
    def __init__(self, providers=None):
        self.providers = providers or ["CPUExecutionProvider"]

    def get_providers(self):
        return self.providers


class DummyModel(OnnxTextModel[int]):
    """Deliberately returns batches in a different completion order."""

    def __init__(self, *, providers=None, fail_on=None):
        super().__init__()
        self.model = FakeSession(providers)
        self.fail_on = fail_on
        self.calls = []
        self.batches = []
        self.lock = threading.Lock()

    def _token_counts(self, texts, batch_size=256):
        return [len(text) for text in texts]

    def _get_worker_class(self):
        raise NotImplementedError

    def onnx_embed(self, documents, **kwargs):
        numbers = [int(d) for d in documents]
        with self.lock:
            self.calls.append(numbers[0])
            self.batches.append(tuple(documents))
        # Force small, deterministic skew. All work is bounded.
        time.sleep(0.001 * (numbers[0] % 3))
        if self.fail_on in numbers:
            raise RuntimeError("inference failure")
        return OnnxOutputContext(
            model_output=np.asarray(numbers, dtype=np.int64),
            attention_mask=None,
            input_ids=None,
        )

    def _post_process_onnx_output(self, output, **kwargs):
        return iter(output.model_output.tolist())


def encode(model, docs, inference_workers=1, parallel=None, batch_size=2):
    return list(
        model._embed_documents(
            model_name="dummy",
            cache_dir=".",
            documents=docs,
            batch_size=batch_size,
            parallel=parallel,
            inference_workers=inference_workers,
        )
    )


def test_order_and_values_match_existing_serial_path():
    docs = [str(i) for i in range(20)]
    serial = encode(DummyModel(), docs, inference_workers=1)
    concurrent = encode(DummyModel(), docs, inference_workers=4)
    assert serial == concurrent == list(range(20))


@pytest.mark.parametrize("docs", ["7", ["7"]])
def test_single_text_skips_worker_pool(monkeypatch, docs):
    def unexpected_pool(*args, **kwargs):
        pytest.fail("single text should use direct inference")

    monkeypatch.setattr("fastembed.text.onnx_text_model.ThreadPoolExecutor", unexpected_pool)
    assert encode(DummyModel(), docs, inference_workers=3) == [7]


def test_concurrent_workers_actually_overlap():
    """Require a second inference batch to start before the first finishes."""
    first_running = threading.Event()
    second_running = threading.Event()
    call_lock = threading.Lock()
    calls_started = 0

    class ConcurrentProbeModel(DummyModel):
        def onnx_embed(self, documents, **kwargs):
            nonlocal calls_started
            with call_lock:
                calls_started += 1
                order = calls_started
            if order == 1:
                first_running.set()
                if not second_running.wait(timeout=5):
                    raise AssertionError("a second inference batch failed to start concurrently")
            elif order == 2:
                second_running.set()
            return super().onnx_embed(documents, **kwargs)

    docs = [str(i) for i in range(12)]
    assert encode(ConcurrentProbeModel(), docs, inference_workers=2, batch_size=2) == list(
        range(12)
    )
    assert first_running.is_set() and second_running.is_set()


def test_generator_is_bounded_and_lazy():
    state = {"consumed": 0}

    def unlimited():
        while True:
            current = state["consumed"]
            state["consumed"] += 1
            yield str(current)

    output = DummyModel()._embed_documents(
        model_name="dummy",
        cache_dir=".",
        documents=unlimited(),
        batch_size=2,
        parallel=None,
        inference_workers=3,
    )
    assert next(output) == 0
    assert state["consumed"] == 16  # one eight-batch sorting window
    output.close()  # Must not hang or consume unbounded input


def test_empty_input_returns_empty_result():
    assert encode(DummyModel(), [], inference_workers=3) == []


@pytest.mark.parametrize("bad", [0, -1, False, True, 1.5, "4"])
def test_invalid_worker_counts_rejected(bad):
    with pytest.raises(ValueError, match="positive integer"):
        encode(DummyModel(), ["1", "2", "3"], inference_workers=bad)


def test_existing_parallel_processes_not_combined_with_threads():
    with pytest.raises(ValueError, match="cannot be combined"):
        encode(DummyModel(), ["1", "2", "3"], inference_workers=2, parallel=2)


def test_non_cpu_provider_is_rejected():
    with pytest.raises(ValueError, match="CPU-only"):
        encode(
            DummyModel(providers=["CoreMLExecutionProvider", "CPUExecutionProvider"]),
            ["1", "2", "3"],
            inference_workers=2,
        )


def test_exception_from_inference_is_propagated():
    with pytest.raises(RuntimeError, match="inference failure"):
        encode(DummyModel(fail_on=5), [str(i) for i in range(10)], inference_workers=3)


def test_non_cpu_provider_is_rejected_even_for_short_input():
    # The CPU-only guarantee must not silently disappear for short lists.
    with pytest.raises(ValueError, match="CPU-only"):
        encode(
            DummyModel(providers=["CoreMLExecutionProvider", "CPUExecutionProvider"]),
            ["1"],
            inference_workers=3,
            batch_size=16,
        )


def test_early_close_cancels_queued_batches(monkeypatch):
    import fastembed.text.onnx_text_model as target

    created = []

    from concurrent.futures import Future

    class RecordedExecutor:
        """Run only the first task; keep all remaining tasks genuinely pending."""

        def __init__(self, max_workers):
            self.max_workers = max_workers
            self.submissions = []
            self.shutdown_kwargs = None
            created.append(self)

        def submit(self, fn, *args, **kwargs):
            future = Future()
            self.submissions.append((future, fn, args, kwargs))
            if len(self.submissions) == 1:
                future.set_running_or_notify_cancel()
                future.set_result(fn(*args, **kwargs))
            return future

        def shutdown(self, **kwargs):
            self.shutdown_kwargs = kwargs
            if kwargs.get("cancel_futures"):
                for future, _, _, _ in self.submissions:
                    future.cancel()

        def run_queued(self):
            """Model a worker attempting to take every remaining queued task."""
            for future, fn, args, kwargs in self.submissions[1:]:
                if future.set_running_or_notify_cancel():
                    future.set_result(fn(*args, **kwargs))

    monkeypatch.setattr(target, "ThreadPoolExecutor", RecordedExecutor)
    model = DummyModel()
    monkeypatch.setattr(model, "_token_counts", lambda texts: [1] * len(texts))
    output = model._embed_documents(
        model_name="dummy",
        cache_dir=".",
        documents=(str(i) for i in range(100)),
        batch_size=2,
        inference_workers=2,
    )
    assert next(output) == 0
    output.close()
    assert len(created) == 1
    executor = created[0]
    assert executor.shutdown_kwargs == {"wait": True, "cancel_futures": True}
    assert len(executor.submissions) == 4
    assert executor.submissions[0][0].done()
    assert all(f.cancelled() for f, _, _, _ in executor.submissions[1:])
    executor.run_queued()
    assert model.calls == [0]


@pytest.mark.parametrize("inference_workers", [1, 3])
def test_short_input_preserves_upstream_length_sorting(inference_workers):
    model = DummyModel()
    assert encode(model, ["1", "222", "33"], inference_workers, batch_size=8) == [1, 222, 33]
    assert model.calls == [222]


def test_serial_path_preserves_upstream_length_sorting():
    model = DummyModel()
    assert encode(model, ["1", "222", "33", "4444"], batch_size=2) == [1, 222, 33, 4444]
    assert model.calls == [4444, 33]


@pytest.mark.parametrize("inference_workers", [2, 3, 8])
def test_concurrent_path_preserves_length_sorting_and_window_boundaries(inference_workers):
    """Mixed lengths use serial batch composition without reading the next window."""
    docs = ["1", "222", "33", "4444"] * 9
    consumed = []

    def source():
        for doc in docs:
            consumed.append(doc)
            yield doc

    serial = DummyModel()
    expected = encode(serial, docs)
    model = DummyModel()
    output = model._embed_documents(
        model_name="dummy",
        cache_dir=".",
        documents=source(),
        batch_size=2,
        inference_workers=inference_workers,
    )
    first_window = [next(output) for _ in range(16)]
    assert len(consumed) == 16
    assert first_window + list(output) == expected
    assert sorted(model.batches) == sorted(serial.batches)


@pytest.mark.parametrize("delta", [-1, 1])
@pytest.mark.parametrize("inference_workers", [1, 3])
def test_incorrect_batch_output_count_raises(delta, inference_workers):
    """Both paths reject missing or extra embeddings instead of shifting results."""

    class WrongCountModel(DummyModel):
        def _post_process_onnx_output(self, output, **kwargs):
            values = list(super()._post_process_onnx_output(output, **kwargs))
            return iter(values[:-1] if delta < 0 else values + [999])

    with pytest.raises(ValueError, match="zip"):
        encode(WrongCountModel(), [str(i) for i in range(20)], inference_workers)


@pytest.mark.parametrize("max_batch_tokens", [9, 0])
def test_concurrent_preserves_upstream_padded_token_budget(max_batch_tokens):
    docs = [str(i).zfill(width) for i, width in enumerate([3, 7, 2, 6, 3, 5, 4, 4])]
    serial, concurrent = DummyModel(), DummyModel()
    for model in (serial, concurrent):
        model._max_batch_tokens = max_batch_tokens

    assert encode(serial, docs, batch_size=4) == list(range(len(docs)))
    assert encode(concurrent, docs, inference_workers=3, batch_size=4) == list(range(len(docs)))
    assert sorted(concurrent.batches) == sorted(serial.batches)
    if max_batch_tokens:
        assert all(
            len(batch) * max(map(len, batch)) <= max_batch_tokens for batch in concurrent.batches
        )
    else:
        assert [len(batch) for batch in concurrent.batches] == [4, 4]
