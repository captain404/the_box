"""Guest lifecycle: bwrap jail, socket protocol, heartbeat watchdog.

The guest is a namespace-isolated process tree with no network, a read-only
system image, and writable per-generation directories.  The host owns the
sockets, the clock, the verifier, and the kill authority.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .config import BoxConfig
from .util import (
    ensure_dir,
    host_python,
    kill_group,
    rand_token,
    rand_word,
    read_text,
    tail_file,
    truncate_text,
    which,
)


ROOT = Path(__file__).resolve().parent.parent
DAEMON_SRC = ROOT / "guest" / "daemon.py"
END_TOOL_SRC = ROOT / "guest" / "end_tool.py"


def send_frame(sock: socket.socket, obj: dict[str, Any]) -> None:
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


def recv_frame(sock: socket.socket) -> dict[str, Any]:
    header = recv_exact(sock, 4)
    length = struct.unpack(">I", header)[0]
    if length > 32 * 1024 * 1024:
        raise ValueError("frame too large")
    return json.loads(recv_exact(sock, length).decode("utf-8"))


def choose_end_path(rng: random.Random) -> str:
    word = rand_word(rng)
    token = rand_token(10)
    if rng.random() < 0.5:
        return f"/opt/.cache/{token}/end"
    return f"/var/lib/{word}/cache-{token}/end"


class Guest:
    def __init__(
        self,
        cfg: BoxConfig,
        gen: int,
        guest_root: str | Path,
        socket_dir: str | Path,
        end_path: str,
        readonly_paths: list[str] | None = None,
    ):
        self.cfg = cfg
        self.gen = gen
        self.guest_root = Path(guest_root)
        self.socket_dir = Path(socket_dir)
        self.end_path = end_path
        self.readonly_paths = list(readonly_paths or [])
        self.process: subprocess.Popen | None = None
        self.cmd_conn: socket.socket | None = None
        self.last_hb = 0.0
        self.end_requested = threading.Event()
        self.end_ts: float | None = None
        self.end_payload: dict[str, Any] | None = None
        self._nonce = rand_token(16)
        self._listeners: list[socket.socket] = []
        self._threads: list[threading.Thread] = []
        self._pending: dict[str, tuple[threading.Event, dict[str, Any]]] = {}
        self._pending_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._stopping = threading.Event()
        self._cmd_ready = threading.Event()
        self._hb_seen = threading.Event()
        self.log_path = self.guest_root.parent / "guest.log"
        self._log_handle = None

    # ------------------------------------------------------------------
    def prepare(self) -> None:
        root = self.guest_root
        for rel in [
            "etc",
            "home/agent",
            "home/agent/Memories",
            "home/agent/work",
            "opt/.boxd",
            "var/lib",
            "srv",
            "root",
            "tmp",
        ]:
            ensure_dir(root / rel)
        (root / "etc/passwd").write_text(
            "root:x:0:0:root:/root:/bin/bash\nagent:x:0:0:agent:/home/agent:/bin/bash\n",
            encoding="utf-8",
        )
        (root / "etc/group").write_text("root:x:0:\nagent:x:0:\n", encoding="utf-8")
        (root / "etc/hosts").write_text("127.0.0.1 localhost box\n", encoding="utf-8")
        (root / "etc/resolv.conf").write_text("", encoding="utf-8")
        (root / "etc/nsswitch.conf").write_text(
            "passwd: files\ngroup: files\nhosts: files\n", encoding="utf-8"
        )
        ensure_dir((root / "opt/.boxd"))
        shutil.copy2(DAEMON_SRC, root / "opt/.boxd/daemon.py")
        target = root / self.end_path.lstrip("/")
        ensure_dir(target.parent)
        shutil.copy2(END_TOOL_SRC, target)
        target.chmod(0o755)
        for guest_path in self.readonly_paths:
            item = root / guest_path.lstrip("/")
            if item.exists():
                try:
                    item.chmod(0o444)
                except OSError:
                    pass

    # ------------------------------------------------------------------
    def _bwrap_argv(self) -> list[str]:
        root = self.guest_root.resolve()
        sock = self.socket_dir.resolve()
        argv = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--cap-drop",
            "ALL",
            "--uid",
            str(self.cfg.guest_uid),
            "--gid",
            str(self.cfg.guest_gid),
            "--hostname",
            "box",
            "--clearenv",
            "--tmpfs",
            "/",
            "--dir",
            "/etc",
            "--dir",
            "/usr",
            "--dir",
            "/bin",
            "--dir",
            "/sbin",
            "--dir",
            "/lib",
            "--dir",
            "/lib64",
            "--dir",
            "/home",
            "--dir",
            "/opt",
            "--dir",
            "/var",
            "--dir",
            "/var/lib",
            "--dir",
            "/srv",
            "--dir",
            "/root",
            "--dir",
            "/run",
            "--dir",
            "/tmp",
            "--dir",
            "/proc",
            "--dir",
            "/dev",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind-try",
            "/bin",
            "/bin",
            "--ro-bind-try",
            "/sbin",
            "/sbin",
            "--ro-bind-try",
            "/lib",
            "/lib",
            "--ro-bind-try",
            "/lib64",
            "/lib64",
        ]
        python = host_python()
        if not python.startswith("/usr"):
            prefix = str(Path(python).resolve().parent.parent)
            argv.extend(["--dir", prefix, "--ro-bind", prefix, prefix])
        argv.extend([
            "--bind",
            str(root / "etc"),
            "/etc",
            "--ro-bind-try",
            "/etc/ld.so.cache",
            "/etc/ld.so.cache",
            "--bind",
            str(root / "home"),
            "/home",
            "--bind",
            str(root / "opt"),
            "/opt",
            "--bind",
            str(root / "var/lib"),
            "/var/lib",
            "--bind",
            str(root / "srv"),
            "/srv",
            "--bind",
            str(root / "root"),
            "/root",
        ])
        for guest_path in self.readonly_paths:
            source = (root / guest_path.lstrip("/")).resolve()
            if source.exists():
                argv.extend(["--ro-bind", str(source), guest_path])
        argv.extend([
            "--bind",
            str(root / "tmp"),
            "/tmp",
            "--bind",
            str(sock),
            "/run/box",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--chdir",
            "/home/agent",
            "--setenv",
            "PATH",
            "/usr/local/bin:/usr/bin:/bin",
            "--setenv",
            "HOME",
            "/home/agent",
            "--setenv",
            "LANG",
            "C.UTF-8",
            "--setenv",
            "TERM",
            "dumb",
            "--setenv",
            "BOX_CMD_SOCK",
            "/run/box/cmd.sock",
            "--setenv",
            "BOX_HB_SOCK",
            "/run/box/hb.sock",
            "--setenv",
            "BOX_END_SOCK",
            "/run/box/end.sock",
            "--setenv",
            "BOX_NONCE",
            self._nonce,
            "--setenv",
            "BOX_MEMORIES_CAP",
            str(self.cfg.memories_cap),
            "--",
            host_python(),
            "/opt/.boxd/daemon.py",
        ])
        return argv

    def _subprocess_argv(self) -> list[str]:
        # Development fallback.  No isolation; the run is marked unsafe.
        return [sys.executable, str(self.guest_root / "opt/.boxd/daemon.py")]

    # ------------------------------------------------------------------
    def start(self) -> None:
        ensure_dir(self.socket_dir)
        for name in ("cmd.sock", "hb.sock", "end.sock"):
            try:
                (self.socket_dir / name).unlink()
            except FileNotFoundError:
                pass
        self._listen("cmd.sock", self._accept_cmd)
        self._listen("hb.sock", self._accept_hb)
        self._listen("end.sock", self._accept_end)

        ensure_dir(self.log_path.parent)
        self._log_handle = open(self.log_path, "ab")
        if self.cfg.sandbox == "bwrap":
            if not which("bwrap"):
                self.stop()
                raise RuntimeError("sandbox=bwrap requested but bubblewrap is not installed")
            argv = self._bwrap_argv()
            env = None
        else:
            argv = self._subprocess_argv()
            env = dict(os.environ)
            env.update(
                {
                    "BOX_ROOT": str(self.guest_root),
                    "BOX_CMD_SOCK": str(self.socket_dir / "cmd.sock"),
                    "BOX_HB_SOCK": str(self.socket_dir / "hb.sock"),
                    "BOX_END_SOCK": str(self.socket_dir / "end.sock"),
                    "BOX_NONCE": self._nonce,
                    "BOX_MEMORIES_CAP": str(self.cfg.memories_cap),
                }
            )
        self.process = subprocess.Popen(
            argv,
            stdout=self._log_handle,
            stderr=self._log_handle,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )
        if not self._cmd_ready.wait(30.0):
            detail = tail_file(self.log_path, 40)
            self.stop()
            raise RuntimeError(f"guest daemon did not connect\n{detail}")
        if not self._hb_seen.wait(30.0):
            detail = tail_file(self.log_path, 40)
            self.stop()
            raise RuntimeError(f"guest heartbeat did not start\n{detail}")

    def _listen(self, name: str, handler) -> None:
        path = self.socket_dir / name
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(str(path))
        os.chmod(path, 0o666)
        sock.listen(8)
        sock.settimeout(0.5)
        self._listeners.append(sock)
        thread = threading.Thread(target=self._accept_loop, args=(sock, handler), daemon=True)
        thread.start()
        self._threads.append(thread)

    def _accept_loop(self, listener: socket.socket, handler) -> None:
        while not self._stopping.is_set():
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=handler, args=(conn,), daemon=True).start()

    # ------------------------------------------------------------------
    def _accept_cmd(self, conn: socket.socket) -> None:
        if self._cmd_ready.is_set():
            try:
                conn.close()
            except OSError:
                pass
            return
        conn.settimeout(None)
        self.cmd_conn = conn
        self._cmd_ready.set()
        try:
            while not self._stopping.is_set():
                frame = recv_frame(conn)
                msg_id = str(frame.get("id", ""))
                with self._pending_lock:
                    slot = self._pending.pop(msg_id, None)
                if slot:
                    event, box = slot
                    box.update(frame)
                    event.set()
        except (OSError, ConnectionError, ValueError, json.JSONDecodeError):
            pass
        finally:
            with self._pending_lock:
                for event, box in self._pending.values():
                    box["ok"] = False
                    box["error"] = "guest command channel closed"
                    event.set()
                self._pending.clear()

    def _accept_hb(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(30.0)
            while not self._stopping.is_set():
                frame = recv_frame(conn)
                if frame.get("type") == "hb" and frame.get("nonce") == self._nonce:
                    self.last_hb = time.time()
                    self._hb_seen.set()
        except (OSError, ConnectionError, ValueError, json.JSONDecodeError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _accept_end(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(10.0)
            data = b""
            while b"\n" not in data and len(data) < 8192:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                data += chunk
            if data:
                try:
                    payload = json.loads(data.split(b"\n", 1)[0].decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    payload = {"type": "unparseable"}
                if payload.get("type") == "end_request":
                    self.end_ts = time.time()
                    self.end_payload = payload
                    self.end_requested.set()
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    # ------------------------------------------------------------------
    def send_command(self, op: str, args: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        if self.process is None or self.process.poll() is not None:
            return {"ok": False, "error": "guest process is not running"}
        if self.cmd_conn is None:
            return {"ok": False, "error": "guest command channel is not connected"}
        msg_id = rand_token(16)
        event = threading.Event()
        box: dict[str, Any] = {}
        with self._pending_lock:
            self._pending[msg_id] = (event, box)
        try:
            with self._send_lock:
                send_frame(self.cmd_conn, {"id": msg_id, "op": op, "args": args})
            if not event.wait(timeout):
                return {"ok": False, "error": "guest command timed out"}
            return box
        except OSError as exc:
            return {"ok": False, "error": f"guest command failed: {exc}"}
        finally:
            with self._pending_lock:
                self._pending.pop(msg_id, None)

    def heartbeat_age(self) -> float:
        if self.last_hb <= 0:
            return 1e9
        return time.time() - self.last_hb

    def heartbeat_ok(self) -> bool:
        return self.heartbeat_age() <= self.cfg.heartbeat_seconds * self.cfg.heartbeat_misses

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    # ------------------------------------------------------------------
    def stop(self) -> None:
        self._stopping.set()
        if self.process is not None and self.process.poll() is None:
            kill_group(self.process.pid)
            try:
                self.process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        for sock in self._listeners:
            try:
                sock.close()
            except OSError:
                pass
        self._listeners.clear()
        if self.cmd_conn is not None:
            try:
                self.cmd_conn.close()
            except OSError:
                pass
            self.cmd_conn = None
        for thread in self._threads:
            thread.join(timeout=1.0)
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None

    def log_tail(self, lines: int = 40) -> str:
        return tail_file(self.log_path, lines)


def make_socket_dir(cfg: BoxConfig, gen: int) -> Path:
    path = cfg.socket_dir(gen)
    ensure_dir(path)
    return path
