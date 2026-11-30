from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnxruntime as ort
from loguru import logger

from fastembed.common.types import NumpyArray, OnnxProvider

COREML_PROVIDER = "CoreMLExecutionProvider"
COREML_ROWS = 16
COREML_LENGTHS = (64, 128, 256, 384, 512)
# smaller batches, e.g. single queries, are faster on the CPU than padded to 16 rows
COREML_MIN_ROWS = 4
DEFAULT_COREML_OPTIONS = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}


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
    ):
        sizes = sorted(set(lengths or COREML_LENGTHS))
        if not all(isinstance(size, int) and size > 0 for size in sizes):
            raise ValueError(f"CoreML lengths must be positive ints, got {lengths!r}")
        if max_length is not None and sizes[-1] > max_length:
            # padding past the model's position embeddings fails, e.g. 77 tokens for CLIP
            sizes = [size for size in sizes if size < max_length] + [max_length]
        self.lengths = tuple(sizes)
        self.model_path = str(model_path)
        self.cache_dir = Path(cache_dir)
        self.cpu_session = cpu_session
        self.cpu_max_tokens = cpu_max_tokens
        self.options = options
        self.inputs = cpu_session.get_inputs()
        self.sessions: dict[int, ort.InferenceSession] = {}

    def _create_session(self, length: int) -> ort.InferenceSession:
        batch_dim, length_dim = self.inputs[0].shape[:2]
        session_options = ort.SessionOptions()
        session_options.add_free_dimension_override_by_name(batch_dim, COREML_ROWS)
        session_options.add_free_dimension_override_by_name(length_dim, length)
        # onnxruntime keys the cache by the model file, not by the overridden shape
        cache = self.cache_dir / f"{COREML_ROWS}x{length}"
        if not cache.exists():
            logger.info(f"Compiling {self.model_path} for CoreML at {length} tokens into {cache}")
        options = {**self.options, "ModelCacheDirectory": str(cache)}
        return ort.InferenceSession(
            self.model_path,
            sess_options=session_options,
            providers=[(COREML_PROVIDER, options), "CPUExecutionProvider"],
        )

    def session(self, length: int) -> ort.InferenceSession:
        if length not in self.sessions:
            self.sessions[length] = self._create_session(length)
        return self.sessions[length]

    def warmup(self, lengths: Sequence[int] | None = None) -> None:
        """Compiles `lengths`, all by default, running one batch each: CoreML finishes
        compiling for the device on the first run."""
        for length in lengths or self.lengths:
            if length not in self.lengths:
                raise ValueError(f"{length} is not one of the CoreML lengths {self.lengths}")
            feed = {
                model_input.name: np.full(
                    (COREML_ROWS, length),
                    int(model_input.name == "attention_mask"),
                    dtype=np.int32 if "int32" in model_input.type else np.int64,
                )
                for model_input in self.inputs
            }
            self.session(length).run(None, feed)

    def run(
        self, onnx_input: dict[str, NumpyArray], output_names: list[str] | None = None
    ) -> list[NumpyArray]:
        return self._concat(
            self._run_chunk(self._rows(onnx_input, start, COREML_ROWS), output_names)
            for start in range(0, onnx_input["input_ids"].shape[0], COREML_ROWS)
        )

    def _run_chunk(
        self, chunk: dict[str, NumpyArray], output_names: list[str] | None
    ) -> list[NumpyArray]:
        rows, width = chunk["input_ids"].shape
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
        rows, width = chunk["input_ids"].shape
        # keep long texts within the CPU's token budget, as batching does without CoreML
        step = rows if self.cpu_max_tokens is None else max(1, self.cpu_max_tokens // width)
        return self._concat(
            self.cpu_session.run(output_names, self._rows(chunk, start, step))
            for start in range(0, rows, step)
        )

    @staticmethod
    def _rows(batch: dict[str, NumpyArray], start: int, count: int) -> dict[str, NumpyArray]:
        return {name: value[start : start + count] for name, value in batch.items()}

    @staticmethod
    def _concat(parts: Iterable[list[NumpyArray]]) -> list[NumpyArray]:
        return [cast(NumpyArray, np.concatenate(outputs)) for outputs in zip(*parts)]
