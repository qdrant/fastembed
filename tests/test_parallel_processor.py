import threading
from itertools import count
from multiprocessing import get_all_start_methods
from pathlib import Path
from unittest.mock import Mock

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from fastembed import TextEmbedding
from fastembed.common import model_management
from fastembed.common.utils import TokenBatch
from fastembed.parallel_processor import ParallelWorkerPool, Worker
from fastembed.rerank.cross_encoder import TextCrossEncoder


class EchoWorker(Worker):
    @classmethod
    def start(cls, **kwargs):
        return cls()

    def process(self, items):
        yield from items


@pytest.mark.parametrize("rerank", [False, True])
def test_workers_use_parent_tokenizer_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rerank: bool
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    for snapshot in (first, second):
        weights = snapshot / ("onnx/model.onnx" if rerank else "model_optimized.onnx")
        weights.parent.mkdir(parents=True)
        weights.touch()
    tokenizer = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "hello": 2}, unk_token="[UNK]"))
    tokenizer.save(str(first / "tokenizer.json"))
    (first / "tokenizer_config.json").write_text('{"model_max_length": 64, "pad_token": "[PAD]"}')
    # The cache's main ref advances between parent and worker construction.
    monkeypatch.setattr(model_management, "snapshot_download", Mock(side_effect=[first, second]))
    worker_dirs = []

    def inspect_worker(pool, batches, **kwargs):
        assert isinstance(next(iter(batches)), TokenBatch)
        worker = pool.worker_class.start(lazy_load=True, **kwargs)
        worker_dirs.append(worker.model._model_dir)
        return []

    monkeypatch.setattr(ParallelWorkerPool, "ordered_map", inspect_worker)
    if rerank:
        encoder = TextCrossEncoder(
            "Xenova/ms-marco-MiniLM-L-6-v2",
            cache_dir=str(tmp_path),
            local_files_only=True,
            lazy_load=True,
        )
        list(encoder.rerank_pairs([("hello", "hello")], batch_size=1, parallel=1))
    else:
        embedder = TextEmbedding(
            "BAAI/bge-small-en-v1.5",
            cache_dir=str(tmp_path),
            local_files_only=True,
            lazy_load=True,
        )
        list(embedder.embed(["hello"], batch_size=1, parallel=1))
    assert worker_dirs == [first]


# semi_ordered_map is closed by garbage collection, so an error in its cleanup is only reported as unraisable
@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
def test_closing_partially_consumed_iterator_stops_workers():
    start_method = "forkserver" if "forkserver" in get_all_start_methods() else "spawn"
    pool = ParallelWorkerPool(2, EchoWorker, start_method=start_method)
    # the stream never ends, so the workers never get their stop signals
    results = pool.ordered_map(count())
    assert next(results) == 0
    workers = list(pool.processes)

    # close() used to wait in join() forever, run it in a thread so a regression fails instead of
    # hanging the test session
    closer = threading.Thread(target=results.close, daemon=True)
    closer.start()
    closer.join(timeout=30)
    try:
        assert not closer.is_alive(), "closing the iterator hung"
        assert not any(worker.is_alive() for worker in workers)
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
