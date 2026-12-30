"""Download and cache-verification tests for ModelManagement.

The offline probe must distinguish a corrupt *model* file (which would make ONNX Runtime
fail with a cryptic protobuf error) from a benign size drift on an auxiliary file. A corrupt
model file must raise so ``download_model`` falls through to a forced re-download; an auxiliary
mismatch must be tolerated so an offline caller is not bricked by best-effort-loadable drift.
Model files may live in a subdirectory (e.g. ``onnx/model.onnx``), so matching is done on the
repo-relative path, not the bare filename.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

import pytest
from huggingface_hub.hf_api import RepoFile

from fastembed.common import model_management
from fastembed.common.model_description import BaseModelDescription, ModelSource
from fastembed.common.model_management import ModelManagement

REVISION = "0123456789abcdef0123456789abcdef01234567"


def _seed_cache(cache: Path, files: dict[str, bytes], metadata: dict[str, Any]) -> Path:
    snapshot = cache / "models--qdrant--fake-onnx"
    for name, blob in files.items():
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / ModelManagement.METADATA_FILE).write_text(json.dumps(metadata))
    return snapshot


def test_offline_probe_raises_when_model_file_is_corrupt(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _seed_cache(
        cache,
        files={"model.onnx": b"x" * 10},
        metadata={"model.onnx": {"size": 999_999, "blob_id": "deadbeef"}},
    )

    with pytest.raises(ValueError, match="corrupt"):
        ModelManagement.download_files_from_huggingface(
            "qdrant/fake-onnx",
            cache_dir=str(cache),
            extra_patterns=["model.onnx"],
            local_files_only=True,
        )


def test_offline_probe_raises_when_subdir_model_file_is_corrupt(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    key = f"snapshots/{REVISION}/onnx/model.onnx"
    _seed_cache(
        cache,
        files={key: b"x" * 10},
        metadata={key: {"size": 999_999, "blob_id": "deadbeef"}},
    )

    with pytest.raises(ValueError, match="corrupt"):
        ModelManagement.download_files_from_huggingface(
            "qdrant/fake-onnx",
            cache_dir=str(cache),
            extra_patterns=["onnx/model.onnx"],
            local_files_only=True,
        )


def test_offline_probe_tolerates_auxiliary_file_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "cache"
    snapshot = _seed_cache(
        cache,
        files={"model.onnx": b"x" * 10, "config.json": b"y" * 20},
        metadata={
            "model.onnx": {"size": 10, "blob_id": "modelblob"},
            "config.json": {"size": 999, "blob_id": "configblob"},
        },
    )

    # The model file matches metadata; only config.json drifted. The probe must NOT raise:
    # it falls through to snapshot_download (mocked here to return the cached path).
    monkeypatch.setattr(model_management, "snapshot_download", lambda **kwargs: str(snapshot))

    result = ModelManagement.download_files_from_huggingface(
        "qdrant/fake-onnx",
        cache_dir=str(cache),
        extra_patterns=["model.onnx"],
        local_files_only=True,
    )
    assert result == str(snapshot)


@pytest.mark.parametrize("missing", ["onnx/model.onnx", "onnx/model.onnx_data", None])
@pytest.mark.parametrize(
    "bad_metadata",
    [
        None,
        "unreadable",
        "{",
        "[]",
        "null",
        '{"onnx/model.onnx": null}',
        '{"onnx/model.onnx": {}}',
    ],
)
def test_offline_probe_prefers_first_complete_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing: str | None,
    bad_metadata: str | None,
) -> None:
    model = BaseModelDescription(
        model="test/fake-onnx",
        sources=ModelSource(hf="Qdrant/fake-onnx"),
        model_file="onnx/model.onnx",
        additional_files=["onnx/model.onnx_data"],
        description="Test fixture",
        license="Apache-2.0",
        size_in_GB=0.0,
    )
    # Use distinct names even on case-insensitive filesystems.
    sources = ["legacy/fake-onnx"]
    if bad_metadata is not None:
        sources.insert(0, "bad/fake-onnx")
        metadata = tmp_path / "models--bad--fake-onnx" / ModelManagement.METADATA_FILE
        if bad_metadata == "unreadable":
            metadata.mkdir(parents=True)  # read_text raises OSError even when running as root
        else:
            # A missing size is only accessed when the requested file exists.
            weight = metadata.parent / model.model_file
            weight.parent.mkdir(parents=True)
            weight.write_bytes(b"data")
            metadata.write_text(bad_metadata)
    monkeypatch.setattr(ModelManagement, "_find_legacy_cased_sources", lambda *_: sources)
    canonical = tmp_path / "models--Qdrant--fake-onnx"
    legacy = tmp_path / "models--legacy--fake-onnx"
    for repo in (canonical, legacy):
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text(REVISION)
        snapshot = repo / "snapshots" / REVISION
        (snapshot / "onnx").mkdir(parents=True)
        for name in [model.model_file, *model.additional_files]:
            if repo == legacy or name != missing:
                (snapshot / name).write_bytes(b"data")

    result = ModelManagement.download_model(model, str(tmp_path), local_files_only=True)
    expected = legacy if missing else canonical
    assert result == (expected / "snapshots" / REVISION).resolve()


@pytest.mark.parametrize("owners", [("QDRANT", "qdrant"), ("qdrant", "QDRANT")])
def test_offline_probe_tries_all_legacy_spellings_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owners: tuple[str, str]
) -> None:
    # Simulate both directory orders, even on case-insensitive filesystems.
    entries = [
        SimpleNamespace(name=f"models--{owner}--fake-onnx", is_dir=lambda: True)
        for owner in owners
    ]
    monkeypatch.setattr(Path, "iterdir", lambda _: iter(entries))
    complete = tmp_path / "complete"
    complete.mkdir()
    (complete / "model.onnx").touch()

    def resolve(repo_id: str, **_: Any) -> str:
        return str(complete if repo_id == "qdrant/fake-onnx" else tmp_path)

    download = Mock(side_effect=resolve)
    monkeypatch.setattr(model_management, "snapshot_download", download)

    result = ModelManagement.download_files_from_huggingface(
        "Qdrant/fake-onnx",
        cache_dir=str(tmp_path),
        extra_patterns=["model.onnx"],
        local_files_only=True,
        require_all_files=True,
    )
    assert result == str(complete)
    assert [c.kwargs["repo_id"] for c in download.call_args_list] == [
        "Qdrant/fake-onnx",
        "QDRANT/fake-onnx",
        "qdrant/fake-onnx",
    ]


@pytest.mark.parametrize("bad_metadata", ["{", "[]"])
def test_offline_probe_reports_corruption_before_later_metadata_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_metadata: str
) -> None:
    _seed_cache(tmp_path, {"model.onnx": b"x"}, {"model.onnx": {"size": 10}})
    monkeypatch.setattr(
        ModelManagement, "_find_legacy_cased_sources", lambda *_: ["legacy/fake-onnx"]
    )
    legacy = tmp_path / "models--legacy--fake-onnx"
    legacy.mkdir()
    (legacy / ModelManagement.METADATA_FILE).write_text(bad_metadata)

    with pytest.raises(model_management.CorruptedCacheError, match="qdrant/fake-onnx"):
        ModelManagement.download_files_from_huggingface(
            "qdrant/fake-onnx", str(tmp_path), ["model.onnx"], local_files_only=True
        )


@pytest.mark.parametrize("size", [True, "1", 1.0, -1])
def test_invalid_cached_size_is_not_evidence_of_corrupt_weights(tmp_path: Path, size: Any) -> None:
    _seed_cache(tmp_path, {"model.onnx": b"x"}, {"model.onnx": {"size": size}})

    with pytest.raises(ValueError) as error:
        ModelManagement.download_files_from_huggingface(
            "qdrant/fake-onnx", str(tmp_path), ["model.onnx"], local_files_only=True
        )
    assert not isinstance(error.value, model_management.CorruptedCacheError)


@pytest.mark.parametrize("bad_entry", [{"size": 4.0}, {}, None])
@pytest.mark.parametrize("bad_entry_first", [False, True])
def test_invalid_entry_does_not_hide_a_truncated_model_file(
    tmp_path: Path, bad_entry: Any, bad_entry_first: bool
) -> None:
    prefix = f"snapshots/{REVISION}/onnx"
    weights = f"{prefix}/model.onnx"
    data = f"{prefix}/data.bin"
    metadata = {weights: {"size": 10}, data: bad_entry}
    if bad_entry_first:
        metadata = dict(reversed(metadata.items()))
    _seed_cache(tmp_path, {weights: b"x", data: b"data"}, metadata)

    with pytest.raises(model_management.CorruptedCacheError):
        ModelManagement.download_files_from_huggingface(
            "qdrant/fake-onnx",
            cache_dir=str(tmp_path),
            extra_patterns=["onnx/model.onnx", "onnx/data.bin"],
            local_files_only=True,
        )


def test_online_download_ignores_older_cached_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "models--qdrant--fake-onnx"
    new_tokenizer = b"new tokenizer, longer than the old one"

    # an older revision is still in the cache
    old_file = repo_dir / "snapshots" / "old" / "tokenizer.json"
    old_file.parent.mkdir(parents=True)
    old_file.write_bytes(b"old tokenizer")

    # the hub has a newer revision, which the download puts next to the old one
    def fake_snapshot_download(**kwargs: Any) -> str:
        new_file = repo_dir / "snapshots" / "new" / "tokenizer.json"
        new_file.parent.mkdir(parents=True)
        new_file.write_bytes(new_tokenizer)
        return str(new_file.parent)

    hub_file = RepoFile(path="tokenizer.json", size=len(new_tokenizer), oid="new")
    monkeypatch.setattr(model_management, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(model_management, "list_repo_tree", lambda *a, **kw: [hub_file])
    monkeypatch.setattr(
        model_management, "model_info", lambda *a, **kw: SimpleNamespace(sha="new")
    )

    result = ModelManagement.download_files_from_huggingface(
        "qdrant/fake-onnx", cache_dir=str(tmp_path), extra_patterns=[]
    )

    assert result == str(repo_dir / "snapshots" / "new")
    # the size check ran on the new file, and only on it (keys use the OS path separator)
    metadata = json.loads((repo_dir / ModelManagement.METADATA_FILE).read_text())
    assert list(metadata) == [str(Path("snapshots/new/tokenizer.json"))]


@pytest.mark.parametrize("retries,delays", [(1, []), (3, [3.0, 9.0])])
@pytest.mark.parametrize("with_url_fallback", [False, True])
def test_download_failure_only_sleeps_between_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retries: int,
    delays: list[float],
    with_url_fallback: bool,
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    source = ModelSource(
        hf="test/missing-model",
        url="https://example.invalid/model.tar.gz" if with_url_fallback else None,
    )
    model = BaseModelDescription(
        model="test/missing-model",
        sources=source,
        model_file="model.onnx",
        description="Test fixture",
        license="Apache-2.0",
        size_in_GB=0.0,
    )
    download = Mock(side_effect=OSError("download unavailable"))
    fallback = Mock(side_effect=OSError("fallback unavailable"))
    sleep = Mock()
    monkeypatch.setattr(ModelManagement, "download_files_from_huggingface", download)
    monkeypatch.setattr(ModelManagement, "retrieve_model_gcs", fallback)
    monkeypatch.setattr(model_management.time, "sleep", sleep)

    with pytest.raises(ValueError, match="Could not load model test/missing-model"):
        ModelManagement.download_model(model, str(tmp_path), retries=retries)

    # One offline cache probe, followed by exactly the requested download attempts.
    assert download.call_count == retries + 1
    assert fallback.call_count == (retries if with_url_fallback else 0)
    assert sleep.call_args_list == [call(delay) for delay in delays]
