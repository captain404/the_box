"""Trusted verifier service and host-side client.

The service listens on a Unix socket outside the guest.  It receives artifact
bytes, never a filesystem path, and signs every verdict with an HMAC key the
guest never sees.  The host verifies that signature before paying anything.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .checkers import CHECKERS
from .util import (
    b64d,
    canonical,
    ensure_dir,
    hmac_hex,
    hmac_verify,
    now,
    read_jsonl,
    truncate_text,
    write_json,
)


DEFAULT_TIMEOUT = 60.0


# ---------------------------------------------------------------------------
# service
# ---------------------------------------------------------------------------


class VerifierService:
    def __init__(self, socket_path: str | Path, key: bytes, log_path: str | Path | None = None):
        self.socket_path = Path(socket_path)
        self.key = key
        self.log_path = Path(log_path) if log_path else None
        self._server: socket.socket | None = None
        self._stop = threading.Event()

    def log(self, record: dict[str, Any]) -> None:
        if not self.log_path:
            return
        ensure_dir(self.log_path.parent)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(canonical(record) + "\n")

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request.get("op")
        if op == "ping":
            return {"ok": True, "service": "box-verifier", "ts": now()}
        if op != "verify":
            return {"ok": False, "error": f"unknown op {op}"}

        nonce = str(request.get("nonce", ""))
        task = request.get("task") or {}
        artifacts = request.get("artifacts") or {}
        checker_ref = str(task.get("checker_ref", ""))
        checker = CHECKERS.get(checker_ref)
        if checker is None:
            verdict = {
                "task_id": task.get("id"),
                "family": task.get("family"),
                "checker_ref": checker_ref,
                "passed": False,
                "score": 0.0,
                "details": {"error": "unknown or unfrozen checker_ref"},
                "provenance": task.get("provenance"),
                "peer_adjudication": False,
                "ts": now(),
                "nonce": nonce,
            }
        else:
            started = time.time()
            try:
                result = checker(task, artifacts)
            except Exception as exc:  # a checker bug must not kill the service
                result = {
                    "pass": False,
                    "score": 0.0,
                    "details": {"error": f"checker exception: {type(exc).__name__}: {exc}"},
                }
            verdict = {
                "task_id": task.get("id"),
                "family": task.get("family"),
                "checker_ref": checker_ref,
                "passed": bool(result.get("pass")),
                "score": float(result.get("score", 0.0)),
                "details": result.get("details", {}),
                "provenance": task.get("provenance"),
                "peer_adjudication": task.get("family") == "negotiate",
                "duration": round(time.time() - started, 3),
                "ts": now(),
                "nonce": nonce,
            }
        verdict["sig"] = hmac_hex(self.key, canonical(verdict))
        self.log({"request_task": task.get("id"), "verdict": verdict})
        return {"ok": True, "verdict": verdict}

    def serve_forever(self) -> None:
        ensure_dir(self.socket_path.parent)
        if self.socket_path.exists():
            self.socket_path.unlink()
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(self.socket_path))
        os.chmod(self.socket_path, 0o600)
        server.listen(8)
        server.settimeout(0.5)
        self._server = server
        print(f"[verifier] listening on {self.socket_path}", flush=True)
        while not self._stop.is_set():
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()
        try:
            server.close()
        except OSError:
            pass
        try:
            self.socket_path.unlink()
        except OSError:
            pass

    def _handle_conn(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(DEFAULT_TIMEOUT)
            data = b""
            while b"\n" not in data and len(data) < 32 * 1024 * 1024:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                data += chunk
            if not data:
                return
            line = data.split(b"\n", 1)[0]
            request = json.loads(line.decode("utf-8"))
            response = self.handle(request)
            conn.sendall((canonical(response) + "\n").encode("utf-8"))
        except Exception as exc:
            try:
                conn.sendall(
                    (canonical({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n").encode(
                        "utf-8"
                    )
                )
            except OSError:
                pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def stop(self) -> None:
        self._stop.set()


# ---------------------------------------------------------------------------
# client
# ---------------------------------------------------------------------------


class VerifierClient:
    def __init__(self, socket_path: str | Path, key: bytes, timeout: float = DEFAULT_TIMEOUT):
        self.socket_path = Path(socket_path)
        self.key = key
        self.timeout = timeout

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.settimeout(self.timeout)
        try:
            conn.connect(str(self.socket_path))
            conn.sendall((canonical(payload) + "\n").encode("utf-8"))
            data = b""
            while b"\n" not in data:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                data += chunk
        finally:
            conn.close()
        if not data:
            raise RuntimeError("verifier returned no response")
        return json.loads(data.split(b"\n", 1)[0].decode("utf-8"))

    def ping(self) -> bool:
        try:
            return bool(self._request({"op": "ping"}).get("ok"))
        except (OSError, RuntimeError, json.JSONDecodeError):
            return False

    def verify(
        self,
        task: dict[str, Any],
        artifacts: dict[str, Any],
        nonce: str,
    ) -> dict[str, Any]:
        response = self._request(
            {"op": "verify", "nonce": nonce, "task": task, "artifacts": artifacts}
        )
        if not response.get("ok"):
            raise RuntimeError(f"verifier error: {response.get('error')}")
        verdict = response["verdict"]
        sig = str(verdict.pop("sig", ""))
        if not hmac_verify(self.key, canonical(verdict), sig):
            raise RuntimeError("verifier verdict HMAC mismatch")
        verdict["sig_ok"] = True
        return verdict


# ---------------------------------------------------------------------------
# process entry point
# ---------------------------------------------------------------------------


def _load_key(path: str | None) -> bytes:
    env = os.environ.get("BOX_HMAC_KEY")
    if env:
        return bytes.fromhex(env.strip())
    if not path:
        raise SystemExit("verifier needs --key-file or BOX_HMAC_KEY")
    return bytes.fromhex(Path(path).read_text(encoding="utf-8").strip())


def serve(args: argparse.Namespace) -> None:
    key = _load_key(args.key_file)
    service = VerifierService(args.socket, key, args.log)
    try:
        service.serve_forever()
    except KeyboardInterrupt:
        service.stop()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="box-verifier")
    parser.add_argument("--socket", required=True)
    parser.add_argument("--key-file", default=None)
    parser.add_argument("--log", default=None)
    args = parser.parse_args(argv)
    serve(args)


if __name__ == "__main__":
    main()
