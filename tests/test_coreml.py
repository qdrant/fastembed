import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from loguru import logger

from fastembed.common import coreml
from fastembed.common.coreml import COREML_PROVIDER, CoreMLRunner
from fastembed.text.onnx_embedding import OnnxTextEmbedding
from fastembed.text.text_embedding import TextEmbedding
from tests.utils import delete_model_cache


def test_coreml_runs_on_cpu_when_export_download_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    model_name = "BAAI/bge-small-en-v1.5"
    coreml_model = OnnxTextEmbedding._get_model_description(model_name).coreml
    assert coreml_model is not None and coreml_model.sources is not None
    export = coreml_model.sources.hf
    download_model = OnnxTextEmbedding.download_model

    def offline_export(model: Any, cache_dir: str, **kwargs: Any) -> Path:
        if model.sources.hf == export:
            raise ValueError(f"Could not load model {model.model} from any source.")
        return download_model(model, cache_dir, **kwargs)

    monkeypatch.setattr(
        coreml.ort, "get_available_providers", lambda: [COREML_PROVIDER, "CPUExecutionProvider"]
    )
    monkeypatch.setattr(OnnxTextEmbedding, "download_model", staticmethod(offline_export))

    with pytest.warns(UserWarning, match="runs on the CPU"):
        model = TextEmbedding(model_name, providers=[COREML_PROVIDER])

    assert model.model.providers == ["CPUExecutionProvider"]
    assert model.model._coreml_runner is None
    assert model.model.model.get_providers() == ["CPUExecutionProvider"]
    embedding = next(iter(model.embed(["hello world"])))
    assert embedding.shape == (384,)
    assert np.isclose(np.linalg.norm(embedding), 1.0, atol=1e-3)
    if os.getenv("CI"):
        delete_model_cache(model.model._model_dir)


class _FakeInput:
    name = "input_ids"
    type = "tensor(int64)"
    shape = ("batch_size", "sequence_length")


class _FakeCpuSession:
    def get_inputs(self) -> list[_FakeInput]:
        return [_FakeInput()]

    def run(self, output_names: Any, feed: Any) -> Any:
        raise AssertionError("the CPU session isn't used here")


def _record_sessions(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replaces onnxruntime's sessions, returning the CoreML options of each one created."""
    options: list[dict[str, Any]] = []

    def create(path: str, sess_options: Any, providers: list[Any]) -> object:
        options.append(providers[0][1])
        return object()

    monkeypatch.setattr(coreml.ort, "InferenceSession", create)
    return options


def test_coreml_compiles_without_cache_when_it_cant_be_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    options = _record_sessions(monkeypatch)
    blocker = tmp_path / "file"
    blocker.write_text("")  # a file where the cache directory should go, like a read-only cache
    runner = CoreMLRunner(
        model_path=tmp_path / "model.onnx",
        cache_dir=blocker / "model",
        cpu_session=_FakeCpuSession(),  # type: ignore[arg-type]
        options={"MLComputeUnits": "CPUAndGPU"},
    )
    warnings: list[str] = []
    handler = logger.add(warnings.append, level="WARNING")
    try:
        runner.session(64)
        runner.session(128)
    finally:
        logger.remove(handler)

    assert options == [{"MLComputeUnits": "CPUAndGPU"}] * 2
    assert len(warnings) == 1
    assert "Could not write the CoreML cache" in warnings[0]


@pytest.mark.skipif(sys.platform == "win32", reason="CoreML is macOS only, fcntl isn't on Windows")
def test_coreml_compiles_into_its_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    options = _record_sessions(monkeypatch)
    cache_dir = tmp_path / "coreml" / "model"
    runner = CoreMLRunner(
        model_path=tmp_path / "model.onnx",
        cache_dir=cache_dir,
        cpu_session=_FakeCpuSession(),  # type: ignore[arg-type]
        options={"MLComputeUnits": "CPUAndGPU"},
    )

    runner.session(64)

    assert options == [
        {"MLComputeUnits": "CPUAndGPU", "ModelCacheDirectory": str(cache_dir / "16x64")}
    ]
    assert (cache_dir / "16x64.lock").exists()
