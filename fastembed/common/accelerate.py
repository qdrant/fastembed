"""Large CPU runs on Apple silicon with their constant-weight MatMuls on Accelerate, through numpy.

Accelerate multiplies float32 matrices on the Mac's matrix coprocessor, 2-3x faster than
onnxruntime's CPU kernels. The model is cut at those MatMuls: onnxruntime runs the pieces between
them, numpy the MatMuls, and every session memory-maps the weights from the model file.
"""

import heapq
import mmap
import os
import platform
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

# smaller runs cost more in calls between the pieces than Accelerate saves
ACCELERATE_MIN_TOKENS = 256
# initializers at least this large are read from the model file instead of copied into the session
_MIN_SHARED_BYTES = 1 << 16
_EXTERNAL_FOLDER_KEY = "session.model_external_initializers_file_folder_path"
_FLOAT = 1
# fields of onnx.proto that the skeleton rewrites
_MODEL_GRAPH, _GRAPH_INITIALIZER = 7, 5
_TENSOR_RAW_DATA, _TENSOR_EXTERNAL_DATA, _TENSOR_DATA_LOCATION = 9, 13, 14


def accelerate_supported() -> bool:
    """Whether numpy multiplies matrices with Accelerate and onnx is there to cut the model."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    if os.environ.get("FASTEMBED_ACCELERATE", "1").lower() in ("0", "false"):
        return False
    try:
        import onnx  # noqa: F401

        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]  # type: ignore[index]
    except Exception:  # noqa: BLE001
        return False
    return blas == "accelerate"


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte, value = value & 0x7F, value >> 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _read_varint(buf: Any, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7


def _fields(buf: Any, start: int, end: int) -> Iterator[tuple[int, int, int, int]]:
    """(field number, field start, value start, field end) of a serialized protobuf message."""
    pos = start
    while pos < end:
        tag, value_start = _read_varint(buf, pos)
        wire_type = tag & 7
        if wire_type == 0:
            _, field_end = _read_varint(buf, value_start)
        elif wire_type == 1:
            field_end = value_start + 8
        elif wire_type == 2:
            length, value_start = _read_varint(buf, value_start)
            field_end = value_start + length
        elif wire_type == 5:
            field_end = value_start + 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")
        yield tag >> 3, pos, value_start, field_end
        pos = field_end


def _message_field(number: int, payload: bytes) -> bytes:
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def model_skeleton(model_path: Path) -> bytes:
    """The model with its large embedded initializers turned into references to their bytes in
    the model file, without reading those bytes."""
    # onnxruntime refuses external data outside the model's folder, and a symlink's target
    # (a blob in the Hugging Face cache) counts as outside
    folder, model_path = model_path.parent, model_path.resolve()
    with (
        open(model_path, "rb") as file,
        mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as buf,
    ):

        def external_entry(start: int, end: int) -> bytes:
            # a data file the model already uses is a blob too, named by its hash
            entry = {
                number: bytes(buf[value:stop])
                for number, _, value, stop in _fields(buf, start, end)
            }
            if entry.get(1) != b"location":
                return bytes(buf[start:end])
            target = (folder / entry[2].decode()).resolve()
            if target.parent != model_path.parent:
                raise ValueError(f"{target} is not next to {model_path}")
            return _message_field(1, b"location") + _message_field(2, target.name.encode())

        def tensor(start: int, end: int) -> bytes:
            kept, raw = bytearray(), None
            for number, field_start, value_start, field_end in _fields(buf, start, end):
                if number == _TENSOR_RAW_DATA and field_end - value_start >= _MIN_SHARED_BYTES:
                    raw = (value_start, field_end - value_start)
                elif number == _TENSOR_EXTERNAL_DATA:
                    kept += _message_field(number, external_entry(value_start, field_end))
                else:
                    kept += buf[field_start:field_end]
            if raw is None:
                return bytes(kept)
            for key, value in (
                ("location", model_path.name),
                ("offset", raw[0]),
                ("length", raw[1]),
            ):
                entry = _message_field(1, key.encode()) + _message_field(2, str(value).encode())
                kept += _message_field(_TENSOR_EXTERNAL_DATA, entry)
            kept += _varint(_TENSOR_DATA_LOCATION << 3) + _varint(1)
            return bytes(kept)

        def rebuild(
            start: int, end: int, number: int, inner: Callable[[int, int], bytes]
        ) -> bytes:
            out = bytearray()
            for field, field_start, value_start, field_end in _fields(buf, start, end):
                if field == number:
                    out += _message_field(field, inner(value_start, field_end))
                else:
                    out += buf[field_start:field_end]
            return bytes(out)

        def graph(start: int, end: int) -> bytes:
            return rebuild(start, end, _GRAPH_INITIALIZER, tensor)

        return rebuild(0, len(buf), _MODEL_GRAPH, graph)


def shared_weights_options(session_options: ort.SessionOptions, model_path: Path) -> None:
    """Lets a session made from `model_skeleton` find the model file."""
    session_options.add_session_config_entry(
        _EXTERNAL_FOLDER_KEY, str(model_path.resolve().parent)
    )


_shared_arena_lock = threading.Lock()
_shared_arena_registered = False


def _register_shared_arena() -> None:
    global _shared_arena_registered
    with _shared_arena_lock:
        if not _shared_arena_registered:
            info = ort.OrtMemoryInfo(
                "Cpu", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT
            )
            ort.create_and_register_allocator(info, None)
            _shared_arena_registered = True


class AccelerateRunner:
    """Runs a model as onnxruntime pieces between numpy MatMuls on its constant 2D weights."""

    def __init__(
        self,
        skeleton: bytes,
        model_path: Path,
        session_options: Callable[[], ort.SessionOptions],
    ) -> None:
        import onnx
        from onnx import helper

        model = onnx.load_from_string(skeleton)
        graph = model.graph
        # only text runs are routed here (see `wants`), e.g. image models would never use it
        if "input_ids" not in {value.name for value in graph.input}:
            raise ValueError("the model takes no input_ids")
        initializers = {tensor.name: tensor for tensor in graph.initializer}
        inferred = onnx.shape_inference.infer_shapes(model).graph
        types = {
            value.name: value.type.tensor_type.elem_type
            for value in (*inferred.input, *inferred.value_info, *inferred.output)
        }
        types.update({tensor.name: tensor.data_type for tensor in graph.initializer})
        self._maps: dict[str, mmap.mmap] = {}

        weights: dict[int, np.ndarray] = {}
        for index, node in enumerate(graph.node):
            if node.op_type == "MatMul" and len(node.input) == 2:
                weight = self._weight(initializers.get(node.input[1]), model_path.resolve().parent)
                if weight is not None:
                    weights[index] = weight
        if not weights:
            raise ValueError("no MatMul with a constant float32 2D weight")
        _register_shared_arena()
        self._shrink_options = ort.RunOptions()
        self._shrink_options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")
        steps = self._schedule(list(graph.node), weights)
        # the split pays off from about the same work per call: 256 tokens at width 768
        width = weights[min(weights)].shape[0]
        self._min_tokens = max(1, ACCELERATE_MIN_TOKENS * 768 // width)

        # walk back from the outputs to find what each piece must take and hand on
        self.output_names = [output.name for output in graph.output]
        needed = set(self.output_names)
        self._steps: list[tuple[str, Any]] = []
        for kind, payload in reversed(steps):
            if kind == "gemm":
                needed.discard(payload[1])
                needed.add(payload[0])
                self._steps.append((kind, payload))
                continue
            produced = {name for node in payload for name in node.output}
            consumed = {name for node in payload for name in node.input if name}
            inputs = sorted(consumed - produced - set(initializers))
            outputs = sorted(produced & needed)
            sub = helper.make_graph(
                payload,
                "piece",
                [helper.make_tensor_value_info(n, types.get(n, _FLOAT), None) for n in inputs],
                [helper.make_tensor_value_info(n, types.get(n, _FLOAT), None) for n in outputs],
                [initializers[name] for name in sorted(consumed & set(initializers))],
            )
            piece_model = helper.make_model(
                sub, opset_imports=model.opset_import, ir_version=model.ir_version
            )
            options = session_options()
            shared_weights_options(options, model_path)
            # dozens of thread pools, one per piece, would otherwise spin against each other
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            # one arena for all pieces: an arena per piece would keep each piece's largest run
            options.add_session_config_entry("session.use_env_allocators", "1")
            session = ort.InferenceSession(
                piece_model.SerializeToString(), options, providers=["CPUExecutionProvider"]
            )
            self._steps.append(("ort", (session, inputs, outputs)))
            needed = (needed - produced) | set(inputs)
        self._steps.reverse()
        self.input_names = sorted(needed)

        # values are dropped after their last use, so that a run holds only what's still needed
        last_use: dict[str, int] = {}
        for index, (kind, payload) in enumerate(self._steps):
            for name in [payload[0]] if kind == "gemm" else payload[1]:
                last_use[name] = index
        self._last_piece = max(i for i, (kind, _) in enumerate(self._steps) if kind == "ort")
        self._drop: list[list[str]] = [[] for _ in self._steps]
        for name, index in last_use.items():
            if name not in self.output_names:
                self._drop[index].append(name)

    @staticmethod
    def _schedule(nodes: list[Any], weights: dict[int, np.ndarray]) -> list[tuple[str, Any]]:
        """Steps in dependency order: a piece takes every node it can before the next MatMuls,
        and MatMuls whose inputs are ready run together, e.g. a layer's Q, K and V."""
        producer = {name: index for index, node in enumerate(nodes) for name in node.output}
        consumers: list[list[int]] = [[] for _ in nodes]
        missing = [0] * len(nodes)
        for index, node in enumerate(nodes):
            for dep in {producer[name] for name in node.input if name in producer}:
                consumers[dep].append(index)
                missing[index] += 1
        ready_ops = [i for i in range(len(nodes)) if not missing[i] and i not in weights]
        ready_gemms = [i for i in range(len(nodes)) if not missing[i] and i in weights]
        heapq.heapify(ready_ops)

        def finish(index: int) -> None:
            for consumer in consumers[index]:
                missing[consumer] -= 1
                if not missing[consumer]:
                    if consumer in weights:
                        ready_gemms.append(consumer)
                    else:
                        heapq.heappush(ready_ops, consumer)

        steps: list[tuple[str, Any]] = []
        while ready_ops or ready_gemms:
            if ready_gemms:
                gemms, ready_gemms[:] = sorted(ready_gemms), []
                for i in gemms:
                    steps.append(("gemm", (nodes[i].input[0], nodes[i].output[0], weights[i])))
                    finish(i)
                continue
            piece = []
            while ready_ops:
                piece.append(heapq.heappop(ready_ops))
                finish(piece[-1])
            steps.append(("ort", [nodes[i] for i in piece]))
        return steps

    def _weight(self, tensor: Any, folder: Path) -> np.ndarray | None:
        # float32 only: half-precision files would need float32 weight copies, for no clear gain
        if tensor is None or len(tensor.dims) != 2 or tensor.data_type != _FLOAT:
            return None
        info = {entry.key: entry.value for entry in tensor.external_data}
        if "location" not in info:
            return None
        location = info["location"]
        if location not in self._maps:
            with open(folder / location, "rb") as file:
                self._maps[location] = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        weight = np.frombuffer(
            self._maps[location],
            dtype=np.float32,
            count=int(tensor.dims[0]) * int(tensor.dims[1]),
            offset=int(info.get("offset", 0)),
        ).reshape(tuple(tensor.dims))
        # Accelerate's GEMM returns NaN for misaligned weights
        return weight if weight.ctypes.data % 16 == 0 else weight.copy()

    def wants(self, onnx_input: dict[str, Any]) -> bool:
        input_ids = onnx_input.get("input_ids")
        return (
            input_ids is not None
            and np.ndim(input_ids) == 2
            and np.size(input_ids) >= self._min_tokens
        )

    def run(
        self, output_names: list[str] | None, onnx_input: dict[str, Any], shrink: bool
    ) -> list[Any]:
        """Runs the model; `shrink` releases the pieces' shared arena after the last piece."""
        values = {name: onnx_input[name] for name in self.input_names if name in onnx_input}
        for index, ((kind, payload), drop) in enumerate(zip(self._steps, self._drop)):
            if kind == "gemm":
                x, y, weight = payload
                rows = values[x]
                values[y] = (rows.reshape(-1, weight.shape[0]) @ weight).reshape(
                    *rows.shape[:-1], weight.shape[1]
                )
            else:
                session, inputs, outputs = payload
                options = self._shrink_options if shrink and index == self._last_piece else None
                feed = {n: values[n] for n in inputs}
                values.update(zip(outputs, session.run(outputs, feed, options)))
            for name in drop:
                values.pop(name, None)
        return [values[name] for name in output_names or self.output_names]
