import subprocess
from types import SimpleNamespace

import pytest

from app.sqlite_runtime import platforms


def _set_confstr(monkeypatch, value):
    monkeypatch.setattr(platforms.os, "confstr", lambda _: value, raising=False)


@pytest.mark.parametrize("windows_major", [10, 11])
@pytest.mark.parametrize("machine", ["x86_64", "AMD64", "x64"])
def test_selects_windows_x64_aliases(windows_major, machine):
    assert platforms.select_sqlite_component(system="Windows", machine=machine, pointer_bits=64, windows_major=windows_major) == "windows-x86_64"


@pytest.mark.parametrize(("machine", "architecture"), [("x86_64", "x86_64"), ("aarch64", "aarch64")])
@pytest.mark.parametrize(
    ("libc", "version"),
    [("glibc", "2.28"), ("glibc", "2.39"), ("musl", "1.2"), ("musl", "1.3")],
)
def test_selects_supported_linux_components(machine, architecture, libc, version):
    assert platforms.select_sqlite_component(system="Linux", machine=machine, pointer_bits=64, libc_name=libc, libc_version=version) == f"linux-{architecture}-{libc}"


@pytest.mark.parametrize(
    ("system", "machine", "pointer_bits", "windows_major", "libc_name", "libc_version"),
    [
        ("Windows", "x86_64", 64, 8, "", ""),
        ("Windows", "ARM64", 64, 11, "", ""),
        ("Windows", "x64", 32, 11, "", ""),
        ("Linux", "x86_64", 64, 0, "glibc", "2.27"),
        ("Linux", "aarch64", 64, 0, "musl", "1.1"),
        ("Linux", "x86_64", 64, 0, "glibc", "unknown"),
        ("Linux", "aarch64", 64, 0, "musl", "unknown"),
        ("Linux", "x86_64", 64, 0, "unknownlibc", "2.40"),
        ("Linux", "riscv64", 64, 0, "glibc", "2.40"),
        ("macOS", "x86_64", 64, 0, "glibc", "2.40"),
    ],
)
def test_skips_unsupported_platforms_and_versions(system, machine, pointer_bits, windows_major, libc_name, libc_version):
    assert (
        platforms.select_sqlite_component(
            system=system,
            machine=machine,
            pointer_bits=pointer_bits,
            windows_major=windows_major,
            libc_name=libc_name,
            libc_version=libc_version,
        )
        is None
    )


@pytest.fixture
def runtime_facts(monkeypatch):
    runtime = SimpleNamespace(
        implementation=SimpleNamespace(name="cpython"),
        version_info=(3, 13, 0),
    )
    monkeypatch.setattr(platforms, "sys", runtime)
    monkeypatch.setattr(platforms.platform, "system", lambda: "Linux")
    monkeypatch.setattr(platforms.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(platforms.struct, "calcsize", lambda _: 8)
    _set_confstr(monkeypatch, "glibc 2.28")
    monkeypatch.setattr(platforms.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="", stderr=""))
    return runtime


@pytest.mark.parametrize(
    ("machine", "libc_info", "expected"),
    [
        ("x86_64", "glibc 2.28", "linux-x86_64-glibc"),
        ("aarch64", "glibc 2.40", "linux-aarch64-glibc"),
    ],
)
def test_detects_glibc_from_os_confstr(monkeypatch, runtime_facts, machine, libc_info, expected):
    monkeypatch.setattr(platforms.platform, "machine", lambda: machine)
    _set_confstr(monkeypatch, libc_info)

    assert platforms.detect_sqlite_component() == expected


@pytest.mark.parametrize(
    ("machine", "output_field", "version", "expected"),
    [
        ("x86_64", "stdout", "1.2", "linux-x86_64-musl"),
        ("x86_64", "stderr", "1.3", "linux-x86_64-musl"),
        ("aarch64", "stdout", "1.3", "linux-aarch64-musl"),
        ("aarch64", "stderr", "1.2", "linux-aarch64-musl"),
    ],
)
def test_detects_musl_from_ldd_output(monkeypatch, runtime_facts, machine, output_field, version, expected):
    output = f"musl libc\nVersion {version}"
    monkeypatch.setattr(platforms.platform, "machine", lambda: machine)
    _set_confstr(monkeypatch, "")
    monkeypatch.setattr(
        platforms.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            stdout=output if output_field == "stdout" else "",
            stderr=output if output_field == "stderr" else "",
        ),
    )

    assert platforms.detect_sqlite_component() == expected


@pytest.mark.parametrize("failure", ["missing", "timeout", "unknown", "missing_version"])
def test_returns_none_when_ldd_cannot_identify_supported_libc(monkeypatch, runtime_facts, failure):
    _set_confstr(monkeypatch, "")

    def ldd_result(*args, **kwargs):
        if failure == "missing":
            raise FileNotFoundError("ldd")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(["ldd", "--version"], 3)
        if failure == "unknown":
            return SimpleNamespace(stdout="GNU libc 2.40", stderr="")
        return SimpleNamespace(stdout="musl libc", stderr="")

    monkeypatch.setattr(platforms.subprocess, "run", ldd_result)

    assert platforms.detect_sqlite_component() is None


@pytest.mark.parametrize(("python_platform", "expected"), [("win-amd64", "windows-x86_64"), ("win-arm64", None)])
def test_windows_component_follows_python_architecture(monkeypatch, runtime_facts, python_platform, expected):
    runtime_facts.getwindowsversion = lambda: SimpleNamespace(major=11)
    monkeypatch.setattr(platforms.platform, "system", lambda: "Windows")
    monkeypatch.setattr(platforms.platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(platforms.sysconfig, "get_platform", lambda: python_platform)

    assert platforms.detect_sqlite_component() == expected
