from pathlib import Path

import pytest

from fastembed.common import utils


@pytest.fixture
def cgroup_fs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty cgroup v2 and v1 mount and /proc/self/cgroup under `tmp_path`."""
    v2_root = tmp_path / "cgroup"
    v1_root = tmp_path / "cgroup_v1_cpu"
    v2_root.mkdir()
    v1_root.mkdir()
    monkeypatch.setattr(utils, "CGROUP_V2_ROOT", v2_root)
    monkeypatch.setattr(utils, "CGROUP_V1_CPU_ROOT", v1_root)
    monkeypatch.setattr(utils, "PROC_SELF_CGROUP", tmp_path / "proc_self_cgroup")
    return tmp_path


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_no_cgroup_files(cgroup_fs: Path) -> None:
    assert utils._cgroup_cpu_limit() is None


def test_v2_quota_at_mount_root(cgroup_fs: Path) -> None:
    # inside a cgroup namespace (a container) the process's cgroup is the mount root
    write(cgroup_fs / "proc_self_cgroup", "0::/\n")
    write(cgroup_fs / "cgroup" / "cpu.max", "300000 100000\n")
    assert utils._cgroup_cpu_limit() == 3


def test_v2_quota_of_nested_cgroup(cgroup_fs: Path) -> None:
    # systemd CPUQuota=200% on a scope, seen from the host: the mount root has no cpu.max
    scope = "user.slice/user-1000.slice/run-1.scope"
    write(cgroup_fs / "proc_self_cgroup", f"0::/{scope}\n")
    write(cgroup_fs / "cgroup" / scope / "cpu.max", "200000 100000\n")
    write(cgroup_fs / "cgroup" / "user.slice" / "cpu.max", "max 100000\n")
    assert utils._cgroup_cpu_limit() == 2


def test_v2_quota_of_ancestor_is_tighter(cgroup_fs: Path) -> None:
    write(cgroup_fs / "proc_self_cgroup", "0::/batch.slice/job.service\n")
    write(cgroup_fs / "cgroup" / "batch.slice" / "cpu.max", "100000 100000\n")
    write(cgroup_fs / "cgroup" / "batch.slice" / "job.service" / "cpu.max", "400000 100000\n")
    assert utils._cgroup_cpu_limit() == 1


def test_v2_no_quota_anywhere(cgroup_fs: Path) -> None:
    write(cgroup_fs / "proc_self_cgroup", "0::/a/b\n")
    write(cgroup_fs / "cgroup" / "a" / "b" / "cpu.max", "max 100000\n")
    write(cgroup_fs / "cgroup" / "a" / "cpu.max", "max 100000\n")
    assert utils._cgroup_cpu_limit() is None


def test_v1_quota_of_nested_cgroup(cgroup_fs: Path) -> None:
    write(cgroup_fs / "proc_self_cgroup", "5:memory:/x\n4:cpu,cpuacct:/system.slice/app.service\n")
    service = cgroup_fs / "cgroup_v1_cpu" / "system.slice" / "app.service"
    write(service / "cpu.cfs_quota_us", "250000\n")
    write(service / "cpu.cfs_period_us", "100000\n")
    write(cgroup_fs / "cgroup_v1_cpu" / "cpu.cfs_quota_us", "-1\n")
    write(cgroup_fs / "cgroup_v1_cpu" / "cpu.cfs_period_us", "100000\n")
    assert utils._cgroup_cpu_limit() == 2


def test_unreadable_proc_self_cgroup_falls_back_to_mount_root(cgroup_fs: Path) -> None:
    write(cgroup_fs / "cgroup" / "cpu.max", "400000 100000\n")
    assert utils._cgroup_cpu_limit() == 4


def test_cgroup_outside_namespace_reads_mount_root_only(cgroup_fs: Path) -> None:
    write(cgroup_fs / "proc_self_cgroup", "0::/../../other.scope\n")
    write(cgroup_fs / "cgroup" / "cpu.max", "500000 100000\n")
    assert utils._cgroup_cpu_limit() == 5


def test_unparsable_quota_is_skipped(cgroup_fs: Path) -> None:
    write(cgroup_fs / "proc_self_cgroup", "0::/a\n")
    write(cgroup_fs / "cgroup" / "a" / "cpu.max", "garbage\n")
    write(cgroup_fs / "cgroup" / "cpu.max", "200000 100000\n")
    assert utils._cgroup_cpu_limit() == 2
