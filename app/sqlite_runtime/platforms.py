import os
import platform
import re
import struct
import subprocess
import sys
import sysconfig

from app.core.constants import SQLITE_MIN_GLIBC_VERSION, SQLITE_MIN_MUSL_VERSION


def _parse_version(version: str) -> tuple[int, int] | None:
    match = re.search(r"(\d+)\.(\d+)", version)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def select_sqlite_component(*, system: str, machine: str, pointer_bits: int, windows_major: int = 0, libc_name: str = "", libc_version: str = "") -> str | None:
    if pointer_bits != 64:
        return None

    normalized_system = system.casefold()
    normalized_machine = machine.casefold()
    if normalized_system == "windows" and windows_major >= 10 and normalized_machine in ("x86_64", "amd64", "x64"):
        return "windows-x86_64"
    if normalized_system != "linux":
        return None

    if normalized_machine in ("x86_64", "amd64"):
        architecture = "x86_64"
    elif normalized_machine in ("aarch64", "arm64"):
        architecture = "aarch64"
    else:
        return None

    normalized_libc = libc_name.strip().casefold()
    if normalized_libc == "glibc":
        minimum_version = SQLITE_MIN_GLIBC_VERSION
    elif normalized_libc == "musl":
        minimum_version = SQLITE_MIN_MUSL_VERSION
    else:
        return None

    parsed_version = _parse_version(libc_version)
    if parsed_version is None or parsed_version < minimum_version:
        return None
    return f"linux-{architecture}-{normalized_libc}"


def _linux_libc() -> tuple[str, str]:
    try:
        libc_info = os.confstr("CS_GNU_LIBC_VERSION")
    except (AttributeError, OSError, ValueError):
        libc_info = ""

    glibc_match = re.search(r"\bglibc\s+(\d+(?:\.\d+)+)", libc_info or "", re.IGNORECASE)
    if glibc_match is not None:
        return "glibc", glibc_match.group(1)

    environment = os.environ.copy()
    environment["LC_ALL"] = "C"
    try:
        result = subprocess.run(
            ["ldd", "--version"],
            capture_output=True,
            text=True,
            timeout=3,
            env=environment,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return "", ""

    output = f"{result.stdout or ''}\n{result.stderr or ''}"
    if re.search(r"\bmusl\b", output, re.IGNORECASE) is None:
        return "", ""
    musl_match = re.search(r"\bVersion\s+(\d+(?:\.\d+)+)\b", output, re.IGNORECASE)
    if musl_match is None:
        return "", ""
    return "musl", musl_match.group(1)


def _windows_python_machine() -> str:
    python_platform = sysconfig.get_platform().casefold()
    if python_platform == "win-amd64":
        return "AMD64"
    if python_platform == "win-arm64":
        return "ARM64"
    return ""


def detect_sqlite_component() -> str | None:
    if sys.implementation.name != "cpython" or sys.version_info < (3, 13):
        return None

    system = platform.system()
    machine = platform.machine()
    pointer_bits = struct.calcsize("P") * 8
    windows_major = 0
    libc_name = ""
    libc_version = ""

    if system.casefold() == "windows":
        machine = _windows_python_machine()
        windows_major = sys.getwindowsversion().major
    elif system.casefold() == "linux":
        libc_name, libc_version = _linux_libc()
    else:
        return None

    return select_sqlite_component(system=system, machine=machine, pointer_bits=pointer_bits, windows_major=windows_major, libc_name=libc_name, libc_version=libc_version)
