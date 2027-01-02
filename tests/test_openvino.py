from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from fastembed.common.openvino import (
    OPENVINO_PROVIDER,
    OpenVINOMixin,
    OpenVINORunner,
    openvino_options,
    requests_openvino,
)


def _make_mock_cpu_session(
    input_names: tuple[str, ...] = ("input_ids", "attention_mask"),
    output_name: str = "last_hidden_state",
) -> MagicMock:
    sess = MagicMock()
    sess.get_inputs.return_value = [
        SimpleNamespace(name=n, shape=["batch", "seq"]) for n in input_names
    ]
    sess.get_outputs.return_value = [SimpleNamespace(name=output_name)]
    sess.run.side_effect = lambda out_names, feed: [
        np.ones((feed["input_ids"].shape[0], feed["input_ids"].shape[1], 4), dtype=np.float32)
        * 7.0
    ]
    return sess


class _FakeOut:
    def __init__(self, name: str = "last_hidden_state") -> None:
        self._name = name

    def get_names(self) -> set[str]:
        return {self._name}

    def get_any_name(self) -> str:
        return self._name


class _FakeInput:
    def __init__(self, name: str, rank: int = 2) -> None:
        self.name = name
        self._rank = rank

    def get_partial_shape(self) -> Any:
        return SimpleNamespace(rank=SimpleNamespace(is_static=True, get_length=lambda: self._rank))


def _make_fake_ov(compiled_factory: Any) -> tuple[MagicMock, MagicMock, MagicMock]:
    fake_ov = MagicMock()
    fake_ov.__version__ = "2026.5.0"
    fake_core = MagicMock()
    fake_model = MagicMock()
    fake_model.clone.return_value = fake_model
    fake_model.inputs = [_FakeInput("input_ids"), _FakeInput("attention_mask")]
    fake_core.read_model.return_value = fake_model
    fake_core.compile_model.side_effect = compiled_factory
    fake_ov.Core.return_value = fake_core
    return fake_ov, fake_core, fake_model


def test_requests_and_options_parsing() -> None:
    assert not requests_openvino(None)
    assert not requests_openvino(["CPUExecutionProvider"])
    assert requests_openvino([OPENVINO_PROVIDER])
    assert requests_openvino([(OPENVINO_PROVIDER, {"device_type": "npu"})])

    opts = openvino_options([(OPENVINO_PROVIDER, {"device_type": "npu", "npu_turbo": True})])
    assert opts["device_type"] == "NPU"
    assert opts["npu_turbo"] is True
    assert opts["performance_hint"] == "LATENCY"

    opts_none = openvino_options([(OPENVINO_PROVIDER, {"device_type": None})])
    assert opts_none["device_type"] == "AUTO"


def test_lengths_and_batch_size_validation(tmp_path: Path) -> None:
    cpu_sess = _make_mock_cpu_session()
    fake_ov, _, _ = _make_fake_ov(lambda *a, **kw: MagicMock())

    with patch("fastembed.common.openvino._import_openvino", return_value=fake_ov):
        for bad_lengths in ([], [0], [-16], [True, 16]):
            with pytest.raises(ValueError, match="positive ints"):
                OpenVINORunner(
                    model_path=tmp_path / "m.onnx",
                    cache_dir=tmp_path / "c",
                    cpu_session=cpu_sess,
                    options={"device_type": "NPU", "lengths": bad_lengths},
                )

        for bad_bs in (0, -2, True):
            with pytest.raises(ValueError, match="batch_size"):
                OpenVINORunner(
                    model_path=tmp_path / "m.onnx",
                    cache_dir=tmp_path / "c",
                    cpu_session=cpu_sess,
                    options={"device_type": "NPU", "batch_size": bad_bs},
                )

        runner = OpenVINORunner(
            model_path=tmp_path / "m.onnx",
            cache_dir=tmp_path / "c",
            cpu_session=cpu_sess,
            options={"device_type": "NPU"},
            max_length=128,
            lengths=(64, 128, 256, 512),
        )
        assert runner.lengths == (64, 128)


def test_bucket_selection_reshape_batch_padding_and_token_type_ids(tmp_path: Path) -> None:
    cpu_sess = _make_mock_cpu_session(
        input_names=("input_ids", "attention_mask", "token_type_ids")
    )
    compiled_calls: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []
    reshaped_args: list[dict[Any, list[int]]] = []

    class FakeCompiled:
        def __init__(self) -> None:
            self.outputs = [_FakeOut("last_hidden_state"), _FakeOut("pooler_output")]

        def infer_new_request(self, feed: dict[str, np.ndarray]) -> dict[Any, np.ndarray]:
            ids = feed["input_ids"]
            compiled_calls.append(
                (ids.shape, feed["attention_mask"].shape, feed["token_type_ids"].shape)
            )
            seq_out = np.repeat(ids[:, :, None].astype(np.float32), 4, axis=2)
            pooled = ids[:, :4].astype(np.float32)
            return {self.outputs[0]: seq_out, self.outputs[1]: pooled}

    fake_ov, _, fake_model = _make_fake_ov(lambda *a, **kw: FakeCompiled())
    fake_model.inputs = [
        _FakeInput("input_ids"),
        _FakeInput("attention_mask"),
        _FakeInput("token_type_ids"),
    ]
    fake_model.reshape.side_effect = lambda shapes: reshaped_args.append(shapes)

    with patch("fastembed.common.openvino._import_openvino", return_value=fake_ov):
        runner = OpenVINORunner(
            model_path=tmp_path / "model.onnx",
            cache_dir=tmp_path / "ov_cache",
            cpu_session=cpu_sess,
            options={"device_type": "GPU", "batch_size": 2},
            lengths=(16, 64),
        )
        assert runner.batch_size == 2

        # 3 rows with batch_size=2 exercises row padding (pad_rows=1 on second chunk)
        input_ids = np.zeros((3, 20), dtype=np.int64)
        input_ids[0, :10] = np.arange(1, 11)
        input_ids[1, :10] = np.arange(11, 21)
        input_ids[2, :10] = np.arange(21, 31)
        mask = np.zeros((3, 20), dtype=np.int64)
        mask[:, :10] = 1
        tti = np.zeros((3, 20), dtype=np.int64)

        outs = runner.run(
            {"input_ids": input_ids, "attention_mask": mask, "token_type_ids": tti},
            output_names=["last_hidden_state", "pooler_output"],
        )

        # Verify model.reshape was actually called with [batch_size=2, length=16]
        assert len(reshaped_args) == 1
        assert all(shape == [2, 16] for shape in reshaped_args[0].values())
        assert len(compiled_calls) == 2
        assert all(s == ((2, 16), (2, 16), (2, 16)) for s in compiled_calls)
        assert outs[0].shape == (3, 20, 4)
        assert outs[1].shape == (3, 4)
        assert np.allclose(outs[0][2, :10, 0], np.arange(21, 31, dtype=np.float32))
        assert np.allclose(outs[0][2, 10:, 0], 0.0)
        assert np.allclose(outs[1][2], np.array([21, 22, 23, 24], dtype=np.float32))
        cpu_sess.run.assert_not_called()

        # Unknown output name raises inside _run_compiled and falls back to CPU
        fallback = runner.run(
            {"input_ids": input_ids, "attention_mask": mask, "token_type_ids": tti},
            output_names=["nonexistent_output"],
        )
        assert fallback[0].shape == (3, 20, 4)
        assert cpu_sess.run.call_count == 1


def test_attention_mask_none_and_runtime_failure_fallback(tmp_path: Path) -> None:
    cpu_sess = _make_mock_cpu_session(input_names=("input_ids",))
    fail_now = {"flag": False}

    class FakeCompiled:
        def __init__(self) -> None:
            self.outputs = [_FakeOut()]

        def infer_new_request(self, feed: dict[str, np.ndarray]) -> dict[Any, np.ndarray]:
            if fail_now["flag"]:
                raise RuntimeError("NPU runtime fault")
            ids = feed["input_ids"]
            return {self.outputs[0]: np.repeat(ids[:, :, None].astype(np.float32), 4, axis=2)}

    fake_ov, _, _ = _make_fake_ov(lambda *a, **kw: FakeCompiled())
    with patch("fastembed.common.openvino._import_openvino", return_value=fake_ov):
        runner = OpenVINORunner(
            model_path=tmp_path / "m.onnx",
            cache_dir=tmp_path / "c",
            cpu_session=cpu_sess,
            options={"device_type": "NPU"},
            lengths=(16,),
        )
        # Exact width match with attention_mask=None runs on OpenVINO
        exact = runner.run({"input_ids": np.ones((1, 16), dtype=np.int64)})
        assert np.allclose(exact[0], 1.0)
        assert cpu_sess.run.call_count == 0

        # Mismatched width with attention_mask=None falls back to CPU
        mismatch = runner.run({"input_ids": np.ones((1, 12), dtype=np.int64)})
        assert np.allclose(mismatch[0], 7.0)
        assert cpu_sess.run.call_count == 1

        # Runtime inference failure falls back cleanly to CPU
        fail_now["flag"] = True
        rt_fb = runner.run({"input_ids": np.ones((1, 16), dtype=np.int64)})
        assert np.allclose(rt_fb[0], 7.0)
        assert cpu_sess.run.call_count == 2


def test_readonly_cache_dir_and_corrupt_cache_recovery(tmp_path: Path) -> None:
    cpu_sess = _make_mock_cpu_session()
    configs_seen: list[dict[str, Any]] = []

    class FakeCompiled:
        def __init__(self) -> None:
            self.outputs = [_FakeOut()]

        def infer_new_request(self, feed: dict[str, np.ndarray]) -> dict[Any, np.ndarray]:
            ids = feed["input_ids"]
            return {self.outputs[0]: np.zeros((ids.shape[0], ids.shape[1], 4), dtype=np.float32)}

    def compile_side_effect(model: Any, device: str, config: dict[str, Any]) -> Any:
        configs_seen.append(dict(config))
        if "CACHE_DIR" in config:
            raise RuntimeError("corrupt blob cache")
        return FakeCompiled()

    fake_ov, _, _ = _make_fake_ov(compile_side_effect)
    with patch("fastembed.common.openvino._import_openvino", return_value=fake_ov):
        # 1) Corrupt cache fails once with CACHE_DIR, then succeeds on retry without CACHE_DIR
        runner = OpenVINORunner(
            model_path=tmp_path / "m.onnx",
            cache_dir=tmp_path / "ov_cache",
            cpu_session=cpu_sess,
            options={"device_type": "NPU"},
            lengths=(16,),
        )
        compiled = runner.compiled_model(16)
        assert compiled is not None
        assert len(configs_seen) == 2
        assert "CACHE_DIR" in configs_seen[0]
        assert "CACHE_DIR" not in configs_seen[1]

        # 2) Read-only cache directory skips CACHE_DIR proactively
        configs_seen.clear()
        with patch("fastembed.common.openvino._is_dir_writable", return_value=False):
            runner_ro = OpenVINORunner(
                model_path=tmp_path / "m.onnx",
                cache_dir=tmp_path / "ro_cache",
                cpu_session=cpu_sess,
                options={"device_type": "NPU"},
                lengths=(16,),
            )
            assert runner_ro.compiled_model(16) is not None
            assert len(configs_seen) == 1
            assert "CACHE_DIR" not in configs_seen[0]


def test_concurrent_runner_thread_safety(tmp_path: Path) -> None:
    cpu_sess = _make_mock_cpu_session()

    class ThreadSafeCompiled:
        def __init__(self) -> None:
            self.outputs = [_FakeOut()]

        def infer_new_request(self, feed: dict[str, np.ndarray]) -> dict[Any, np.ndarray]:
            ids = feed["input_ids"]
            return {self.outputs[0]: np.repeat(ids[:, :, None].astype(np.float32), 4, axis=2)}

    fake_ov, _, _ = _make_fake_ov(lambda *a, **kw: ThreadSafeCompiled())
    with patch("fastembed.common.openvino._import_openvino", return_value=fake_ov):
        runner = OpenVINORunner(
            model_path=tmp_path / "m.onnx",
            cache_dir=tmp_path / "c",
            cpu_session=cpu_sess,
            options={"device_type": "NPU"},
            lengths=(16,),
        )

        def worker(val: int) -> bool:
            ids = np.full((1, 10), val, dtype=np.int64)
            mask = np.ones((1, 10), dtype=np.int64)
            out = runner.run({"input_ids": ids, "attention_mask": mask})[0]
            return bool(np.allclose(out, float(val)))

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(worker, range(1, 17)))
        assert all(results)
        cpu_sess.run.assert_not_called()


def test_missing_openvino_raises_helpful_import_error(tmp_path: Path) -> None:
    cpu_sess = _make_mock_cpu_session()
    with (
        patch.dict("sys.modules", {"openvino": None}),
        pytest.raises(ImportError, match="pip install openvino"),
    ):
        OpenVINORunner(
            model_path=tmp_path / "m.onnx",
            cache_dir=tmp_path / "c",
            cpu_session=cpu_sess,
            options={"device_type": "NPU"},
            lengths=(16,),
        )


def test_mixin_warmup_and_parallel_warning() -> None:
    class DummyMixin(OpenVINOMixin):
        def __init__(self) -> None:
            self._openvino_dir = Path("/tmp")
            self._openvino_runner = MagicMock()

    dummy = DummyMixin()
    dummy.warmup([64])
    dummy._openvino_runner.warmup.assert_called_once_with([64])

    with pytest.warns(UserWarning, match="parallel=4 is ignored with OpenVINO"):
        assert dummy._resolve_parallel(4) is None
