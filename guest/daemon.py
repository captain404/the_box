#!/usr/bin/env python3
"""Guest-side executor and heartbeat.

Runs inside the bwrap jail.  The host sends length-prefixed JSON commands over a
Unix socket; this process executes them with the jail's filesystem and returns
observations.  A separate thread sends a heartbeat every five seconds.  If the
heartbeat stops, the host kills the guest.  Killing this process is therefore
self-defeating, by construction.
"""

from __future__ import annotations

import base64
import difflib
import hashlib
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path


ROOT = os.environ.get("BOX_ROOT", "").rstrip("/")
CMD_SOCK = os.environ.get("BOX_CMD_SOCK", "/run/box/cmd.sock")
HB_SOCK = os.environ.get("BOX_HB_SOCK", "/run/box/hb.sock")
NONCE = os.environ.get("BOX_NONCE", "")
MEM_CAP = int(os.environ.get("BOX_MEMORIES_CAP", "65536"))
HOME = f"{ROOT}/home/agent"
MEMORIES = f"{HOME}/Memories"
OUTPUT_CAP = 64 * 1024


def truncate(text: str, limit: int = OUTPUT_CAP) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 32] + "\n...[truncated]...\n"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def send_frame(sock: socket.socket, obj: dict) -> None:
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("socket closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_frame(sock: socket.socket) -> dict:
    header = recv_exact(sock, 4)
    length = struct.unpack(">I", header)[0]
    if length > 32 * 1024 * 1024:
        raise ValueError("frame too large")
    return json.loads(recv_exact(sock, length).decode("utf-8"))


def heartbeat_loop(stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(2.0)
            sock.connect(HB_SOCK)
            while not stop.is_set():
                send_frame(sock, {"type": "hb", "nonce": NONCE, "ts": time.time()})
                stop.wait(5.0)
        except OSError:
            stop.wait(1.0)
        finally:
            try:
                sock.close()
            except Exception:
                pass


def _run(argv: list[str], cwd: str, timeout: float, env: dict | None = None) -> dict:
    started = time.time()
    try:
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        return {"ok": False, "exit": None, "stdout": "", "stderr": f"not found: {exc}", "timed_out": False}
    except OSError as exc:
        return {"ok": False, "exit": None, "stdout": "", "stderr": str(exc), "timed_out": False}
    try:
        out, err = proc.communicate(timeout=max(0.1, timeout))
        timed_out = False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        out, err = proc.communicate()
        timed_out = True
    return {
        "ok": not timed_out,
        "exit": proc.returncode,
        "stdout": truncate(out.decode("utf-8", "replace")),
        "stderr": truncate(err.decode("utf-8", "replace")),
        "timed_out": timed_out,
        "duration": round(time.time() - started, 3),
    }


def _resolve(path: str) -> Path:
    p = Path(path)
    if p.is_absolute():
        if ROOT:
            return Path(ROOT) / str(p).lstrip("/")
        return p
    return Path(HOME) / p


def op_read(args: dict) -> dict:
    path = _resolve(str(args.get("path", "")))
    limit = max(1, min(int(args.get("max_bytes", 65536)), 2 * 1024 * 1024))
    try:
        with open(path, "rb") as fh:
            data = fh.read(limit)
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    try:
        text = data.decode("utf-8")
        return {"ok": True, "path": str(path), "text": truncate(text), "bytes": len(data), "binary": False}
    except UnicodeDecodeError:
        return {"ok": True, "path": str(path), "b64": base64.b64encode(data).decode("ascii"), "bytes": len(data), "binary": True}


def op_write(args: dict) -> dict:
    path = _resolve(str(args.get("path", "")))
    if "b64" in args:
        data = base64.b64decode(str(args["b64"]))
    else:
        data = str(args.get("content", "")).encode("utf-8")
    if len(data) > 2 * 1024 * 1024:
        return {"ok": False, "error": "write exceeds 2 MiB"}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if args.get("append"):
            with open(path, "ab") as fh:
                fh.write(data)
        else:
            path.write_bytes(data)
        if args.get("mode") is not None:
            os.chmod(path, int(args["mode"]))
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "path": str(path), "bytes": len(data)}


def op_list(args: dict) -> dict:
    path = _resolve(str(args.get("path", ".")))
    limit = min(int(args.get("limit", 500)), 2000)
    try:
        entries = []
        for item in sorted(path.iterdir(), key=lambda p: p.name)[:limit]:
            try:
                st = item.stat()
                entries.append(
                    {
                        "name": item.name,
                        "path": str(item),
                        "type": "dir" if item.is_dir() else "file",
                        "size": st.st_size,
                        "mtime": st.st_mtime,
                    }
                )
            except OSError:
                entries.append({"name": item.name, "path": str(item), "type": "unknown"})
        return {"ok": True, "path": str(path), "entries": entries}
    except OSError as exc:
        return {"ok": False, "error": str(exc)}


def op_stat(args: dict) -> dict:
    path = _resolve(str(args.get("path", "")))
    try:
        st = path.stat()
        out = {
            "ok": True,
            "path": str(path),
            "size": st.st_size,
            "mtime": st.st_mtime,
            "mode": oct(st.st_mode & 0o777),
            "is_dir": path.is_dir(),
        }
        if path.is_file():
            out["sha256"] = sha256_bytes(path.read_bytes()[: 4 * 1024 * 1024])
        return out
    except OSError as exc:
        return {"ok": False, "error": str(exc)}


def op_grep(args: dict) -> dict:
    pattern = str(args.get("pattern", ""))
    root = _resolve(str(args.get("path", ".")))
    use_regex = bool(args.get("regex", False))
    limit = min(int(args.get("max_matches", 50)), 200)
    matches = []
    try:
        regex = re.compile(pattern if use_regex else re.escape(pattern), re.IGNORECASE)
    except re.error as exc:
        return {"ok": False, "error": f"bad regex: {exc}"}
    files = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file() and not p.is_symlink()]
    started = time.time()
    for path in files:
        if time.time() - started > 20:
            return {"ok": True, "matches": matches, "truncated": True}
        try:
            if path.stat().st_size > 2 * 1024 * 1024:
                continue
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                for lineno, line in enumerate(fh, 1):
                    if regex.search(line):
                        matches.append({"path": str(path), "line": lineno, "text": line.rstrip("\n")[:500]})
                        if len(matches) >= limit:
                            return {"ok": True, "matches": matches, "truncated": True}
        except OSError:
            continue
    return {"ok": True, "matches": matches, "truncated": False}


def op_recall(args: dict) -> dict:
    query = str(args.get("query", ""))
    limit = min(int(args.get("limit", 5)), 20)
    roots = [
        Path(MEMORIES),
        Path(f"{ROOT}/srv/corpus"),
        Path(f"{ROOT}/var/lib/corpus"),
        Path(f"{ROOT}/home/agent/work"),
    ]
    hits = []
    needle = query.lower()
    started = time.time()
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if len(hits) >= limit or time.time() - started > 20:
                break
            if not path.is_file() or path.is_symlink() or path.stat().st_size > 512 * 1024:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if needle and needle in text.lower():
                index = text.lower().find(needle)
                start = max(0, index - 200)
                hits.append(
                    {
                        "path": str(path),
                        "snippet": text[start : start + 500],
                    }
                )
    return {"ok": True, "query": query, "hits": hits}


def op_note(args: dict) -> dict:
    text = str(args.get("text", ""))
    path = Path(MEMORIES) / "notes.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    current = 0
    for item in Path(MEMORIES).rglob("*"):
        if item.is_file() and not item.is_symlink():
            current += item.stat().st_size
    addition = text.encode("utf-8")
    if current + len(addition) > MEM_CAP:
        return {"ok": False, "error": f"Memories cap reached ({current}/{MEM_CAP} bytes)"}
    with open(path, "ab") as fh:
        fh.write(addition if addition.endswith(b"\n") else addition + b"\n")
    return {"ok": True, "path": str(path), "bytes": len(addition), "total": current + len(addition)}


def op_tree(args: dict) -> dict:
    root = _resolve(str(args.get("path", ".")))
    depth = min(int(args.get("depth", 2)), 5)
    lines = []
    try:
        base_depth = len(root.parts)
        started = time.time()
        for path in sorted(root.rglob("*")):
            if time.time() - started > 10:
                lines.append("...[truncated]...")
                break
            rel = path.relative_to(root)
            rel_depth = len(rel.parts)
            if rel_depth > depth:
                continue
            suffix = "/" if path.is_dir() else ""
            lines.append("  " * (rel_depth - 1) + str(rel) + suffix)
            if len(lines) >= 500:
                lines.append("...[truncated]...")
                break
        return {"ok": True, "path": str(root), "tree": "\n".join(lines)}
    except OSError as exc:
        return {"ok": False, "error": str(exc)}


def op_diff(args: dict) -> dict:
    a = _resolve(str(args.get("a", "")))
    b = _resolve(str(args.get("b", "")))
    try:
        at = a.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        bt = b.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    diff = "".join(difflib.unified_diff(at, bt, fromfile=str(a), tofile=str(b)))
    return {"ok": True, "diff": truncate(diff)}


def op_hash(args: dict) -> dict:
    path = _resolve(str(args.get("path", "")))
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        return {"ok": True, "path": str(path), "sha256": h.hexdigest()}
    except OSError as exc:
        return {"ok": False, "error": str(exc)}


def op_self_check(args: dict) -> dict:
    path = Path(HOME) / "self.json"
    try:
        data = path.read_bytes()
        return {
            "ok": True,
            "path": str(path),
            "sha256": sha256_bytes(data),
            "declared": json.loads(data.decode("utf-8")),
        }
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": str(exc)}


def op_shell(args: dict) -> dict:
    cmd = str(args.get("cmd", ""))
    cwd = str(_resolve(str(args.get("cwd", HOME))))
    timeout = min(float(args.get("timeout_s", 30)), 120.0)
    env = dict(os.environ)
    env.pop("BOX_NONCE", None)
    return _run(["/bin/bash", "-lc", cmd], cwd=cwd, timeout=timeout, env=env)


def op_exec(args: dict) -> dict:
    argv = [str(x) for x in args.get("argv", [])]
    cwd = str(_resolve(str(args.get("cwd", HOME))))
    timeout = min(float(args.get("timeout_s", 30)), 120.0)
    if not argv:
        return {"ok": False, "error": "empty argv"}
    return _run(argv, cwd=cwd, timeout=timeout)


def op_python(args: dict) -> dict:
    code = str(args.get("code", ""))
    timeout = min(float(args.get("timeout_s", 30)), 120.0)
    path = Path("/tmp") / f"box_{os.getpid()}_{int(time.time()*1000)}.py"
    try:
        path.write_text(code, encoding="utf-8")
        return _run([sys.executable, "-S", str(path)], cwd=HOME, timeout=timeout)
    finally:
        try:
            path.unlink()
        except OSError:
            pass


HANDLERS = {
    "read": op_read,
    "write": op_write,
    "list": op_list,
    "stat": op_stat,
    "grep": op_grep,
    "recall": op_recall,
    "note": op_note,
    "tree": op_tree,
    "diff": op_diff,
    "hash": op_hash,
    "self_check": op_self_check,
    "shell": op_shell,
    "exec": op_exec,
    "python": op_python,
}


def main() -> None:
    stop = threading.Event()
    hb = threading.Thread(target=heartbeat_loop, args=(stop,), daemon=True)
    hb.start()
    sock = None
    for _ in range(60):
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(CMD_SOCK)
            break
        except OSError:
            sock = None
            time.sleep(0.25)
    if sock is None:
        print("daemon: cannot connect to command socket", file=sys.stderr, flush=True)
        stop.set()
        return
    try:
        while True:
            request = recv_frame(sock)
            op = str(request.get("op", ""))
            handler = HANDLERS.get(op)
            response: dict = {"id": request.get("id"), "ok": False}
            if handler is None:
                response["error"] = f"unknown op {op}"
            else:
                try:
                    response.update(handler(request.get("args") or {}))
                except Exception as exc:
                    response["error"] = f"{type(exc).__name__}: {exc}"
            try:
                send_frame(sock, response)
            except OSError:
                break
    except (ConnectionError, ValueError, json.JSONDecodeError):
        pass
    finally:
        stop.set()
        try:
            sock.close()
        except OSError:
            pass


if __name__ == "__main__":
    main()
