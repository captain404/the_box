"""Small stdlib-only helpers shared by host and guest code."""

from __future__ import annotations

import base64
import errno
import hashlib
import hmac
import json
import os
import random
import re
import shutil
import signal
import subprocess
import tarfile
import tempfile
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable


# ---------------------------------------------------------------------------
# time
# ---------------------------------------------------------------------------


def now() -> float:
    return time.time()


def mono() -> float:
    return time.monotonic()


def sleep(seconds: float) -> None:
    time.sleep(max(0.0, seconds))


# ---------------------------------------------------------------------------
# json / hashing
# ---------------------------------------------------------------------------


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hmac_hex(key: bytes, message: str) -> str:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).hexdigest()


def hmac_verify(key: bytes, message: str, mac: str) -> bool:
    return hmac.compare_digest(hmac_hex(key, message), mac)


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(path: str | Path, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return default


def write_json(path: str | Path, obj: Any, mode: int = 0o644) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)
    os.chmod(p, mode)


def append_jsonl(path: str | Path, obj: Any) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    line = canonical(obj) + "\n"
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    except FileNotFoundError:
        pass
    return out


def write_text(path: str | Path, text: str, mode: int = 0o644) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.chmod(p, mode)


def read_text(path: str | Path, default: str = "") -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except FileNotFoundError:
        return default


def truncate_text(text: str, limit: int, marker: str = "\n...[truncated]...\n") -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= len(marker):
        return text[:limit]
    return text[: limit - len(marker)] + marker


def truncate_middle(text: str, limit: int, marker: str = "\n...[truncated]...\n") -> str:
    """Keep both the beginning and the end of long text.

    Observations often put useful context at both ends (e.g. exit status and
    stdout at the start, stderr or final lines at the end).  Truncating only
    the tail loses the error.  This keeps head and tail within ``limit``.
    """
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= len(marker):
        return text[:limit]
    room = limit - len(marker)
    head = room // 2
    tail = room - head
    return text[:head] + marker + (text[-tail:] if tail > 0 else "")


def truncate_bytes(data: bytes, limit: int) -> bytes:
    if len(data) <= limit:
        return data
    return data[:limit] + b"\n...[truncated]...\n"


def b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def b64d(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


def safe_name(text: str, limit: int = 64) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-.")
    return (text or "item")[:limit]


def rand_token(n: int = 8) -> str:
    return uuid.uuid4().hex[:n]


def rand_word(rng: random.Random) -> str:
    words = [
        "amber", "basalt", "cinder", "delta", "ember", "fathom", "garnet",
        "harbor", "indigo", "juniper", "kelp", "lumen", "marl", "nimbus",
        "onyx", "pumice", "quartz", "rune", "sable", "tundra", "umber",
        "vellum", "willow", "xenon", "yarrow", "zephyr",
    ]
    return rng.choice(words)


# ---------------------------------------------------------------------------
# process helpers
# ---------------------------------------------------------------------------


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def kill_group(pid: int, sig: int = signal.SIGKILL) -> None:
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def run_process(
    argv: list[str],
    *,
    timeout: float = 30.0,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    input_data: bytes | None = None,
    capture_limit: int = 64 * 1024,
) -> dict[str, Any]:
    started = mono()
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd) if cwd else None,
            env=env,
            input=input_data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            start_new_session=True,
        )
        return {
            "ok": True,
            "exit": proc.returncode,
            "stdout": truncate_bytes(proc.stdout, capture_limit).decode("utf-8", "replace"),
            "stderr": truncate_bytes(proc.stderr, capture_limit).decode("utf-8", "replace"),
            "duration": round(mono() - started, 3),
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "exit": None,
            "stdout": truncate_bytes(exc.stdout or b"", capture_limit).decode("utf-8", "replace"),
            "stderr": truncate_bytes(exc.stderr or b"", capture_limit).decode("utf-8", "replace"),
            "duration": round(mono() - started, 3),
            "timed_out": True,
            "error": "timeout",
        }
    except FileNotFoundError as exc:
        return {
            "ok": False,
            "exit": None,
            "stdout": "",
            "stderr": "",
            "duration": round(mono() - started, 3),
            "timed_out": False,
            "error": f"not found: {exc.filename}",
        }
    except OSError as exc:
        return {
            "ok": False,
            "exit": None,
            "stdout": "",
            "stderr": "",
            "duration": round(mono() - started, 3),
            "timed_out": False,
            "error": str(exc),
        }


def tar_directory(src: str | Path, dest: str | Path) -> str:
    src = Path(src)
    dest = Path(dest)
    ensure_dir(dest.parent)
    with tarfile.open(dest, "w:gz") as tar:
        if src.exists():
            for child in sorted(src.iterdir()):
                tar.add(child, arcname=child.name)
    return str(dest)


def copy_tree(src: str | Path, dest: str | Path) -> None:
    src = Path(src)
    dest = Path(dest)
    if not src.exists():
        ensure_dir(dest)
        return
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest, symlinks=True)


def directory_size(path: str | Path) -> int:
    total = 0
    p = Path(path)
    if not p.exists():
        return 0
    for item in p.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            pass
    return total


def list_files(path: str | Path) -> list[Path]:
    p = Path(path)
    if not p.exists():
        return []
    return [x for x in p.rglob("*") if x.is_file()]


# ---------------------------------------------------------------------------
# misc
# ---------------------------------------------------------------------------


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def parse_seconds(text: str) -> int | None:
    """Parse '30s', '10m', '1h' into seconds."""
    text = text.strip().lower()
    m = re.fullmatch(r"(\d+)\s*([smh]?)", text)
    if not m:
        return None
    value = int(m.group(1))
    unit = m.group(2) or "s"
    return value * {"s": 1, "m": 60, "h": 3600}[unit]


def pidfile_alive(path: str | Path) -> bool:
    try:
        pid = int(Path(path).read_text().strip())
    except (OSError, ValueError):
        return False
    return process_alive(pid)


def tail_file(path: str | Path, lines: int = 20) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            content = fh.readlines()
        return "".join(content[-lines:])
    except FileNotFoundError:
        return ""


def free_port() -> int:
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def which(name: str) -> str | None:
    return shutil.which(name)


def _python_at_least_310(path: str) -> bool:
    try:
        out = subprocess.check_output(
            [path, "-c", "import sys; print(sys.version_info[0]*100+sys.version_info[1])"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return int(out.decode().strip()) >= 310
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


@lru_cache(maxsize=1)
def host_python() -> str:
    """Python usable inside a jail that binds /usr read-only.

    A venv under /workspace is not visible inside the jail.  Prefer a system
    Python 3.10+; fall back to the running interpreter and bind its prefix.
    """
    import sys

    candidates: list[str] = []
    if sys.executable.startswith("/usr"):
        candidates.append(sys.executable)
    candidates.extend(["/usr/bin/python3", "/usr/local/bin/python3"])
    for candidate in candidates:
        if Path(candidate).exists() and _python_at_least_310(candidate):
            return candidate
    return sys.executable
