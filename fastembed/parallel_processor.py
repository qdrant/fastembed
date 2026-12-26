import logging
import os
import time
from collections import defaultdict
from collections.abc import Iterable
from copy import deepcopy
from enum import Enum
from multiprocessing import Queue, get_context
from multiprocessing.context import BaseContext
from multiprocessing.process import BaseProcess
from multiprocessing.sharedctypes import Synchronized as BaseValue
from queue import Empty, Full
from typing import Any

from fastembed.common._tokenizers_compat import get_max_threads, set_max_threads
from fastembed.common.types import Device

# Single item should be processed in less than:
processing_timeout = 10 * 60  # seconds

max_internal_batch_size = 200


class QueueSignals(str, Enum):
    stop = "stop"
    confirm = "confirm"
    error = "error"


class Worker:
    @classmethod
    def start(cls, *args: Any, **kwargs: Any) -> "Worker":
        raise NotImplementedError()

    def process(self, items: Iterable[tuple[int, Any]]) -> Iterable[tuple[int, Any]]:
        raise NotImplementedError()


def _worker(
    worker_class: type[Worker],
    input_queue: Queue,
    output_queue: Queue,
    num_active_workers: BaseValue,
    worker_id: int,
    kwargs: dict[str, Any] | None = None,
    tokenizer_threads: int | None = None,
) -> None:
    """
    A worker that pulls data pints off the input queue, and places the execution result on the output queue.
    When there are no data pints left on the input queue, it decrements
    num_active_workers to signal completion.
    """

    if kwargs is None:
        kwargs = {}

    logging.info(  # noqa: LOG015
        f"Reader worker: {worker_id} PID: {os.getpid()} Device: {kwargs.get('device_id', 'CPU')}"
    )
    try:
        # a new process starts without the limit set in the parent
        set_max_threads(tokenizer_threads)
        worker = worker_class.start(**kwargs)

        # Keep going until you get an item that's None.
        def input_queue_iterable() -> Iterable[Any]:
            while True:
                item = input_queue.get()
                if item == QueueSignals.stop:
                    break
                yield item

        for processed_item in worker.process(input_queue_iterable()):
            output_queue.put(processed_item)
    except Exception as e:  # pylint: disable=broad-except
        logging.exception(e)  # noqa: LOG015, TRY401
        output_queue.put(QueueSignals.error)
    finally:
        # It's important that we close and join the queue here before
        # decrementing num_active_workers. Otherwise our parent may join us
        # before the queue's feeder thread has passed all buffered items to
        # the underlying pipe resulting in a deadlock.
        #
        # See:
        # https://docs.python.org/3.6/library/multiprocessing.html?highlight=process#pipes-and-queues
        # https://docs.python.org/3.6/library/multiprocessing.html?highlight=process#programming-guidelines
        input_queue.close()
        output_queue.close()
        input_queue.join_thread()
        output_queue.join_thread()

        with num_active_workers.get_lock():
            num_active_workers.value -= 1

        logging.info(f"Reader worker {worker_id} finished")  # noqa: LOG015


class ParallelWorkerPool:
    def __init__(
        self,
        num_workers: int,
        worker: type[Worker],
        start_method: str | None = None,
        device_ids: list[int] | None = None,
        cuda: bool | Device = Device.AUTO,
    ):
        self.worker_class = worker
        self.num_workers = num_workers
        self.input_queue: Queue | None = None
        self.output_queue: Queue | None = None
        self.processes: list[BaseProcess] = []
        self.ctx: BaseContext = get_context(start_method)
        if num_workers <= 0:
            raise ValueError(f"num_workers must be greater than zero, got {num_workers}")
        self.queue_size = self.num_workers * max_internal_batch_size
        self.emergency_shutdown = False
        self.device_ids = device_ids
        self.cuda = cuda
        self.num_active_workers: BaseValue | None = None

    def start(self, **kwargs: Any) -> None:
        self.emergency_shutdown = False
        self.input_queue = self.ctx.Queue(self.queue_size)
        # An emergency shutdown unblocks the feeder thread with EPIPE (see semi_ordered_map), let it
        # exit quietly instead of printing a traceback. ProcessPoolExecutor does the same.
        self.input_queue._ignore_epipe = True  # type: ignore[attr-defined]
        self.output_queue = self.ctx.Queue(self.queue_size)

        ctx_value = self.ctx.Value("i", self.num_workers)
        assert isinstance(ctx_value, BaseValue)
        self.num_active_workers = ctx_value

        for worker_id in range(self.num_workers):
            worker_kwargs = deepcopy(kwargs)
            worker_kwargs["cuda"] = self.cuda
            if self.device_ids:
                device_id = self.device_ids[worker_id % len(self.device_ids)]
                worker_kwargs["device_id"] = device_id

            assert hasattr(self.ctx, "Process")
            process = self.ctx.Process(
                target=_worker,
                args=(
                    self.worker_class,
                    self.input_queue,
                    self.output_queue,
                    self.num_active_workers,
                    worker_id,
                    worker_kwargs,
                    get_max_threads(),
                ),
            )
            process.start()
            self.processes.append(process)

    def ordered_map(self, stream: Iterable[Any], *args: Any, **kwargs: Any) -> Iterable[Any]:
        buffer: defaultdict[int, Any] = defaultdict(Any)  # type: ignore
        next_expected = 0

        for idx, item in self.semi_ordered_map(stream, *args, **kwargs):
            buffer[idx] = item
            while next_expected in buffer:
                yield buffer.pop(next_expected)
                next_expected += 1

    def semi_ordered_map(
        self, stream: Iterable[Any], *args: Any, **kwargs: Any
    ) -> Iterable[tuple[int, Any]]:
        completed = False
        try:
            self.start(**kwargs)

            assert self.input_queue is not None, "Input queue was not initialized"
            assert self.output_queue is not None, "Output queue was not initialized"

            pushed = 0
            read = 0
            for idx, item in enumerate(stream):
                self.check_worker_health()
                if pushed - read < self.queue_size:
                    try:
                        out_item = self.output_queue.get_nowait()
                    except Empty:
                        out_item = None
                else:
                    try:
                        out_item = self._get_output()
                    except Empty:
                        self.join_or_terminate()
                        raise

                if out_item is not None:
                    if out_item == QueueSignals.error:
                        self.join_or_terminate()
                        raise RuntimeError("Thread unexpectedly terminated")
                    yield out_item
                    read += 1

                self.input_queue.put((idx, item))
                pushed += 1

            for _ in range(self.num_workers):
                self._put_stop_signal()

            while read < pushed:
                self.check_worker_health()
                out_item = self._get_output()
                if out_item == QueueSignals.error:
                    self.join_or_terminate()
                    raise RuntimeError("Thread unexpectedly terminated")
                yield out_item
                read += 1
            completed = True
        finally:
            if completed:
                self.join()
            else:
                # The generator may be closed before the input stream is exhausted (for
                # example, when a caller only consumes a prefix of the embeddings). In that
                # case workers have not necessarily received their stop signals and a normal
                # join would wait forever for processes blocked on the input queue.
                self.emergency_shutdown = True
                self.join_or_terminate()
                # Nothing reads the input pipe anymore, so the feeder thread can be stuck
                # writing to it, holding every item it hasn't sent. On POSIX, closing our
                # read end fails that write with EPIPE; Windows also needs to cancel the send.
                if self.input_queue is not None:
                    terminate_broken = getattr(self.input_queue, "_terminate_broken", None)
                    if terminate_broken is not None:
                        terminate_broken()
                    else:
                        self.input_queue._reader.close()  # type: ignore[attr-defined]
            # start() can fail before either queue has been allocated. Clean up only
            # initialized queues, without masking the original startup exception.
            for queue in (self.input_queue, self.output_queue):
                if queue is not None:
                    queue.close()
                    if self.emergency_shutdown:
                        queue.cancel_join_thread()
                    else:
                        queue.join_thread()

    def _get_output(self) -> Any:
        """Wait for output, checking worker health without resetting the overall timeout."""
        assert self.output_queue is not None, "Output queue was not initialized"
        deadline = time.monotonic() + processing_timeout
        while True:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                return self.output_queue.get(timeout=min(1.0, remaining))
            except Empty:
                pass
            # outside the except block, so a worker crash isn't reported as raised while handling Empty
            self.check_worker_health()
            if not any(process.is_alive() for process in self.processes):
                # A worker may have flushed its last result between the timed read and exit.
                # Once all workers have exited, no more results can arrive.
                try:
                    return self.output_queue.get_nowait()
                except Empty:
                    raise RuntimeError("All workers exited before returning all results") from None
            if time.monotonic() >= deadline:
                raise Empty

    def _put_stop_signal(self) -> None:
        """Send a stop signal, failing instead of blocking forever if no worker is left to make room."""
        assert self.input_queue is not None, "Input queue was not initialized"
        while True:
            try:
                self.input_queue.put(QueueSignals.stop, timeout=1.0)
                return
            except Full:
                pass
            self.check_worker_health()
            # A worker that fails to start reports an error and exits with code 0, which the health
            # check accepts. While the queue is full no worker can have taken a stop signal yet, so
            # if none is alive, nothing will ever make room.
            if not any(process.is_alive() for process in self.processes):
                raise RuntimeError("Thread unexpectedly terminated")

    def check_worker_health(self) -> None:
        """
        Checks if any worker process has terminated unexpectedly
        """
        for process in self.processes:
            if not process.is_alive() and process.exitcode != 0:
                self.emergency_shutdown = True
                self.join_or_terminate()
                raise RuntimeError(
                    f"Worker PID: {process.pid} terminated unexpectedly with code {process.exitcode}"
                )

    def join_or_terminate(self, timeout: int = 1) -> None:
        """
        Emergency shutdown
        @param timeout:
        @return:
        """
        # One deadline for the whole pool: workers that can't finish (e.g. after an early close)
        # would otherwise each use up the full timeout, one after another.
        deadline = time.monotonic() + timeout
        for process in self.processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
        for process in self.processes:
            if process.is_alive():
                process.terminate()
        for process in self.processes:
            process.join(timeout=timeout)
        self.processes.clear()

    def join(self) -> None:
        for process in self.processes:
            process.join()
        self.processes.clear()

    def __del__(self) -> None:
        """
        Terminate processes if the user hasn't joined. This is necessary as
        leaving stray processes running can corrupt shared state. In brief,
        we've observed shared memory counters being reused (when the memory was
        free from the perspective of the parent process) while the stray
        workers still held a reference to them.
        For a discussion of using destructors in Python in this manner, see
        https://eli.thegreenplace.net/2009/06/12/safely-using-destructors-in-python/.
        """
        for process in self.processes:
            if process.is_alive():
                process.terminate()
