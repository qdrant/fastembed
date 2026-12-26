import threading
from itertools import count
from multiprocessing import get_all_start_methods
from queue import Empty
from unittest.mock import Mock

import pytest

from fastembed.parallel_processor import ParallelWorkerPool, Worker


class EchoWorker(Worker):
    @classmethod
    def start(cls, **kwargs):
        return cls()

    def process(self, items):
        yield from items


@pytest.mark.parametrize("last_result", [None, (0, "result")])
def test_output_wait_after_last_worker_exits(monkeypatch, last_result):
    # Bound the wait even if the pool keeps polling after the last worker exits.
    monkeypatch.setattr("fastembed.parallel_processor.processing_timeout", 0)
    pool = ParallelWorkerPool(1, EchoWorker)
    worker = Mock(exitcode=0)
    worker.is_alive.return_value = False
    pool.processes = [worker]
    pool.output_queue = Mock()
    pool.output_queue.get.side_effect = Empty

    if last_result is None:
        pool.output_queue.get_nowait.side_effect = Empty
        with pytest.raises(RuntimeError, match="workers exited"):
            pool._get_output()
    else:
        # The last result can arrive between a timed-out read and the worker check.
        pool.output_queue.get_nowait.return_value = last_result
        assert pool._get_output() == last_result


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
