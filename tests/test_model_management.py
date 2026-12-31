"""Download and cache-verification tests for ModelManagement.

The offline probe must distinguish a corrupt *model* file (which would make ONNX Runtime
fail with a cryptic protobuf error) from a benign size drift on an auxiliary file. A corrupt
model file must raise so ``download_model`` falls through to a forced re-download; an auxiliary
mismatch must be tolerated so an offline caller is not bricked by best-effort-loadable drift.
Model files may live in a subdirectory (e.g. ``onnx/model.onnx``), so matching is done on the
repo-relative path, not the bare filename.
"""

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

import pytest
from huggingface_hub.hf_api import RepoFile
from huggingface_hub.utils import LocalEntryNotFoundError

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


@pytest.mark.parametrize(
    "bad_metadata",
    [
        "{truncated",
        "[]",
        json.dumps({"snapshots/rev/model.onnx": {}}),
        json.dumps({"snapshots/rev/model.onnx": {"size": "7", "blob_id": "oid1"}}),
    ],
)
def test_corrupt_metadata_file_falls_back_offline_and_recovers_online(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_metadata: str
) -> None:
    repo_dir = tmp_path / "models--qdrant--fake-onnx"
    snapshot = repo_dir / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    model_file = snapshot / "model.onnx"
    model_file.write_bytes(b"weights")
    metadata_file = repo_dir / ModelManagement.METADATA_FILE
    metadata_file.write_text(bad_metadata)

    monkeypatch.setattr(model_management, "snapshot_download", lambda **kwargs: str(snapshot))
    result_offline = ModelManagement.download_files_from_huggingface(
        "qdrant/fake-onnx",
        cache_dir=str(tmp_path),
        extra_patterns=["model.onnx"],
        local_files_only=True,
    )
    assert result_offline == str(snapshot)

    hub_file = RepoFile(path="model.onnx", size=len(b"weights"), oid="oid1")
    monkeypatch.setattr(model_management, "list_repo_tree", lambda *a, **kw: [hub_file])
    monkeypatch.setattr(
        model_management, "model_info", lambda *a, **kw: SimpleNamespace(sha="rev")
    )
    result_online = ModelManagement.download_files_from_huggingface(
        "qdrant/fake-onnx",
        cache_dir=str(tmp_path),
        extra_patterns=["model.onnx"],
        local_files_only=False,
    )
    assert result_online == str(snapshot)
    repaired = json.loads(metadata_file.read_text())
    assert repaired[str(Path("snapshots/rev/model.onnx"))]["size"] == len(b"weights")
    assert list(repo_dir.glob(".files_metadata.*.tmp")) == []


@pytest.mark.parametrize(
    "bad_metadata",
    [
        "{truncated",
        "[]",
        json.dumps({"snapshots/rev/model.onnx": {}}),
        json.dumps({"snapshots/rev/model.onnx": {"size": "7", "blob_id": "oid1"}}),
    ],
)
def test_download_model_repairs_corrupt_metadata_and_files_when_online(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_metadata: str
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    repo_dir = tmp_path / "models--qdrant--fake-onnx"
    snapshot = repo_dir / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    model_file = snapshot / "model.onnx"
    model_file.write_bytes(b"x")
    metadata_file = repo_dir / ModelManagement.METADATA_FILE
    metadata_file.write_text(bad_metadata)

    model = BaseModelDescription(
        model="qdrant/fake-onnx",
        sources=ModelSource(hf="qdrant/fake-onnx"),
        model_file="model.onnx",
        description="Test fixture",
        license="Apache-2.0",
        size_in_GB=0.0,
    )

    def fake_snapshot_download(**kwargs: Any) -> str:
        if not kwargs.get("local_files_only"):
            assert kwargs["force_download"] is True
            model_file.write_bytes(b"weights")
        return str(snapshot)

    hub_file = RepoFile(path="model.onnx", size=len(b"weights"), oid="oid1")
    monkeypatch.setattr(model_management, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(model_management, "list_repo_tree", lambda *a, **kw: [hub_file])
    monkeypatch.setattr(
        model_management, "model_info", lambda *a, **kw: SimpleNamespace(sha="rev")
    )

    result_online = ModelManagement.download_model(
        model, cache_dir=str(tmp_path), local_files_only=False
    )
    assert result_online == snapshot
    assert model_file.read_bytes() == b"weights"
    repaired = json.loads(metadata_file.read_text())
    assert repaired[str(Path("snapshots/rev/model.onnx"))]["size"] == len(b"weights")

    metadata_file.write_text(bad_metadata)
    result_offline = ModelManagement.download_model(
        model, cache_dir=str(tmp_path), local_files_only=True
    )
    assert result_offline == snapshot


def test_deeply_nested_metadata_is_treated_as_unreadable(tmp_path: Path) -> None:
    metadata_file = tmp_path / ModelManagement.METADATA_FILE
    metadata_file.write_text("[" * 200_000)
    assert ModelManagement._load_file_metadata(metadata_file) is None


def test_offline_probe_checks_size_when_blob_id_is_missing(tmp_path: Path) -> None:
    _seed_cache(
        tmp_path,
        files={"model.onnx": b"x" * 10},
        metadata={"model.onnx": {"size": 999_999}},
    )

    with pytest.raises(ValueError, match="corrupt"):
        ModelManagement.download_files_from_huggingface(
            "qdrant/fake-onnx",
            cache_dir=str(tmp_path),
            extra_patterns=["model.onnx"],
            local_files_only=True,
        )


def test_download_model_repairs_files_when_offline_probe_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    repo_dir = tmp_path / "models--qdrant--fake-onnx"
    snapshot = repo_dir / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    model_file = snapshot / "model.onnx"
    model_file.write_bytes(b"x")
    (repo_dir / ModelManagement.METADATA_FILE).write_text("{truncated")

    model = BaseModelDescription(
        model="qdrant/fake-onnx",
        sources=ModelSource(hf="qdrant/fake-onnx"),
        model_file="model.onnx",
        description="Test fixture",
        license="Apache-2.0",
        size_in_GB=0.0,
    )

    def fake_snapshot_download(**kwargs: Any) -> str:
        if kwargs.get("local_files_only"):
            # what the hub raises when refs/main is missing
            raise LocalEntryNotFoundError("no cached revision")
        if kwargs.get("force_download"):
            model_file.write_bytes(b"weights")
        return str(snapshot)

    hub_file = RepoFile(path="model.onnx", size=len(b"weights"), oid="oid1")
    monkeypatch.setattr(model_management, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(model_management, "list_repo_tree", lambda *a, **kw: [hub_file])
    monkeypatch.setattr(
        model_management, "model_info", lambda *a, **kw: SimpleNamespace(sha="rev")
    )
    monkeypatch.setattr(model_management.time, "sleep", lambda _: None)

    assert ModelManagement.download_model(model, cache_dir=str(tmp_path)) == snapshot
    assert model_file.read_bytes() == b"weights"


def test_download_model_keeps_complete_local_dir_despite_unreadable_cache_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    cache_dir = tmp_path / "cache"
    repo_dir = cache_dir / "models--qdrant--fake-onnx"
    repo_dir.mkdir(parents=True)
    (repo_dir / ModelManagement.METADATA_FILE).write_text("{truncated")
    local_dir = tmp_path / "local"
    local_dir.mkdir()
    (local_dir / "model.onnx").write_bytes(b"weights")

    model = BaseModelDescription(
        model="qdrant/fake-onnx",
        sources=ModelSource(hf="qdrant/fake-onnx"),
        model_file="model.onnx",
        description="Test fixture",
        license="Apache-2.0",
        size_in_GB=0.0,
    )

    def fake_snapshot_download(**kwargs: Any) -> str:
        if kwargs.get("local_files_only"):
            return str(local_dir)
        raise OSError("hub unavailable")

    monkeypatch.setattr(model_management, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(
        model_management, "model_info", Mock(side_effect=OSError("hub unavailable"))
    )
    monkeypatch.setattr(model_management.time, "sleep", lambda _: None)

    result = ModelManagement.download_model(
        model, cache_dir=str(cache_dir), local_dir=str(local_dir)
    )
    assert result == local_dir


def test_download_model_forces_again_when_a_retry_finds_a_truncated_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    repo_dir = tmp_path / "models--qdrant--fake-onnx"
    snapshot = repo_dir / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    model_file = snapshot / "model.onnx"
    model_file.write_bytes(b"x")
    (repo_dir / ModelManagement.METADATA_FILE).write_text("{truncated")

    model = BaseModelDescription(
        model="qdrant/fake-onnx",
        sources=ModelSource(hf="qdrant/fake-onnx"),
        model_file="model.onnx",
        description="Test fixture",
        license="Apache-2.0",
        size_in_GB=0.0,
    )
    forced: list[bool] = []

    def fake_snapshot_download(**kwargs: Any) -> str:
        if kwargs.get("local_files_only"):
            return str(snapshot)
        forced.append(bool(kwargs.get("force_download")))
        if len(forced) == 1:
            raise OSError("connection reset")
        if forced[-1]:
            model_file.write_bytes(b"weights")
        return str(snapshot)

    hub_file = RepoFile(path="model.onnx", size=len(b"weights"), oid="oid1")
    monkeypatch.setattr(model_management, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(model_management, "list_repo_tree", lambda *a, **kw: [hub_file])
    monkeypatch.setattr(
        model_management, "model_info", lambda *a, **kw: SimpleNamespace(sha="rev")
    )
    monkeypatch.setattr(model_management.time, "sleep", lambda _: None)

    assert ModelManagement.download_model(model, cache_dir=str(tmp_path)) == snapshot
    assert model_file.read_bytes() == b"weights"
    # the retry after a dropped connection resumes; only a truncated file forces again
    assert forced == [True, False, True]


def test_download_model_falls_back_to_url_when_repo_id_is_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    model = BaseModelDescription(
        model="qdrant/fake-onnx",
        sources=ModelSource(hf="a/b/c", url="https://example.com/fake.tar.gz"),
        model_file="model.onnx",
        description="Test fixture",
        license="Apache-2.0",
        size_in_GB=0.0,
    )
    monkeypatch.setattr(
        ModelManagement, "retrieve_model_gcs", Mock(return_value=tmp_path / "from-url")
    )

    result = ModelManagement.download_model(model, cache_dir=str(tmp_path))
    assert result == tmp_path / "from-url"


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits are not supported on Windows")
def test_save_metadata_preserves_existing_permissions_and_uses_umask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    repo_dir = tmp_path / "models--qdrant--fake-onnx"
    snapshot = repo_dir / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    model_file = snapshot / "model.onnx"
    model_file.write_bytes(b"weights")
    metadata_file = repo_dir / ModelManagement.METADATA_FILE

    hub_file = RepoFile(path="model.onnx", size=len(b"weights"), oid="oid1")
    monkeypatch.setattr(model_management, "snapshot_download", lambda **kwargs: str(snapshot))
    monkeypatch.setattr(model_management, "list_repo_tree", lambda *a, **kw: [hub_file])
    monkeypatch.setattr(
        model_management, "model_info", lambda *a, **kw: SimpleNamespace(sha="rev")
    )

    set_umask = os.umask
    prev_umask = set_umask(0o022)
    # the umask is process-wide, so changing it even briefly affects other threads
    monkeypatch.setattr(os, "umask", Mock(side_effect=AssertionError("umask changed")))
    try:
        ModelManagement.download_files_from_huggingface(
            "qdrant/fake-onnx",
            cache_dir=str(tmp_path),
            extra_patterns=["model.onnx"],
            local_files_only=False,
        )
        assert stat.S_IMODE(metadata_file.stat().st_mode) == 0o644

        os.chmod(metadata_file, 0o640)
        created_modes = []
        real_dump = json.dump

        def dump_and_record_mode(obj: Any, fp: Any) -> None:
            created_modes.append(stat.S_IMODE(os.fstat(fp.fileno()).st_mode))
            real_dump(obj, fp)

        monkeypatch.setattr(model_management.json, "dump", dump_and_record_mode)
        ModelManagement.download_files_from_huggingface(
            "qdrant/fake-onnx",
            cache_dir=str(tmp_path),
            extra_patterns=["model.onnx"],
            force_download=True,
            local_files_only=False,
        )
        assert stat.S_IMODE(metadata_file.stat().st_mode) == 0o640
        # the temp file never has wider permissions than the file it replaces
        assert [mode & ~0o640 for mode in created_modes] == [0]
    finally:
        set_umask(prev_umask)


def test_download_model_relative_cache_dir_matches_legacy_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.chdir(tmp_path)

    rel_cache = Path("rel_cache")
    canonical_dir = rel_cache / "models--qdrant--Fake-Onnx"
    canonical_dir.mkdir(parents=True)
    legacy_repo = rel_cache / "models--qdrant--fake-onnx"
    if legacy_repo.exists():
        pytest.skip("Case-sensitive cache directories require a case-sensitive filesystem")
    (canonical_dir / ModelManagement.METADATA_FILE).write_text("{truncated")

    legacy_snapshot = legacy_repo / "snapshots" / "rev"
    legacy_snapshot.mkdir(parents=True)
    (legacy_snapshot / "model.onnx").write_bytes(b"weights")
    (legacy_repo / ModelManagement.METADATA_FILE).write_text(
        json.dumps(
            {str(Path("snapshots/rev/model.onnx")): {"size": len(b"weights"), "blob_id": "oid1"}}
        )
    )

    model = BaseModelDescription(
        model="qdrant/Fake-Onnx",
        sources=ModelSource(hf="qdrant/Fake-Onnx"),
        model_file="model.onnx",
        description="Test fixture",
        license="Apache-2.0",
        size_in_GB=0.0,
    )

    def fake_snapshot_download(**kwargs: Any) -> str:
        if kwargs.get("repo_id") == "qdrant/Fake-Onnx":
            raise LocalEntryNotFoundError("canonical cache missing")
        return str(legacy_snapshot.resolve())

    def fail_hub(*a: Any, **kw: Any) -> Any:
        raise AssertionError("online Hub call should not run when legacy cache is valid")

    monkeypatch.setattr(model_management, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(model_management, "model_info", fail_hub)
    monkeypatch.setattr(model_management, "list_repo_tree", fail_hub)

    result = ModelManagement.download_model(
        model, cache_dir=str(rel_cache), local_files_only=False
    )
    assert result == legacy_snapshot.resolve()
