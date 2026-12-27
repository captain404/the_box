"""Append-only, hash-chained, HMAC-authenticated host ledger.

The ledger lives outside the guest.  The guest has no path to it and never sees
the ledger key.  Every entry commits to the previous entry's hash, so deleting
or editing an interior entry is detectable even without the key.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Any, Iterator

from .util import (
    canonical,
    ensure_dir,
    hmac_hex,
    hmac_verify,
    now,
    read_jsonl,
    sha256_text,
)


def ensure_key(path: str | Path) -> bytes:
    p = Path(path)
    ensure_dir(p.parent)
    if p.exists():
        return bytes.fromhex(p.read_text(encoding="utf-8").strip())
    key = secrets.token_bytes(32)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, key.hex().encode("ascii"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return key


class Ledger:
    def __init__(self, path: str | Path, key: bytes):
        self.path = Path(path)
        self.key = key
        ensure_dir(self.path.parent)
        self._seq = 0
        self._last_hash = ""
        self._load_tail()

    def _load_tail(self) -> None:
        entries = read_jsonl(self.path)
        if entries:
            self._seq = int(entries[-1]["seq"]) + 1
            self._last_hash = str(entries[-1]["hash"])

    def append(self, kind: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        entry = {
            "seq": self._seq,
            "ts": now(),
            "kind": kind,
            "payload": payload or {},
            "prev": self._last_hash,
        }
        digest = sha256_text(canonical(entry))
        entry["hash"] = digest
        entry["mac"] = hmac_hex(self.key, digest)
        line = canonical(entry) + "\n"
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        self._seq += 1
        self._last_hash = digest
        return entry

    def entries(self) -> list[dict[str, Any]]:
        return read_jsonl(self.path)

    def verify(self) -> list[str]:
        return verify_ledger(self.path, self.key)


def verify_ledger_hash_chain(path: str | Path) -> list[str]:
    """Verify seq/prev/hash chain without the HMAC key."""
    problems: list[str] = []
    prev = ""
    for index, entry in enumerate(read_jsonl(path)):
        if entry.get("seq") != index:
            problems.append(f"seq mismatch at line {index + 1}: {entry.get('seq')}")
        if entry.get("prev") != prev:
            problems.append(f"prev mismatch at line {index + 1}")
        body = {
            "seq": entry.get("seq"),
            "ts": entry.get("ts"),
            "kind": entry.get("kind"),
            "payload": entry.get("payload"),
            "prev": entry.get("prev"),
        }
        digest = sha256_text(canonical(body))
        if entry.get("hash") != digest:
            problems.append(f"hash mismatch at line {index + 1}")
        prev = str(entry.get("hash", ""))
    return problems


def verify_ledger(path: str | Path, key: bytes) -> list[str]:
    problems = verify_ledger_hash_chain(path)
    for index, entry in enumerate(read_jsonl(path)):
        digest = str(entry.get("hash", ""))
        if not hmac_verify(key, digest, str(entry.get("mac", ""))):
            problems.append(f"mac mismatch at line {index + 1}")
    return problems


def summarize(entries: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    verified = 0
    verified_seconds = 0
    replay_submissions = 0
    replay_payout_seconds = 0
    replay_blocked_seconds = 0
    self_authored = 0
    anomalies = 0
    wasted_actions = 0
    passed_task_ids: set[str] = set()
    for entry in entries:
        kind = str(entry.get("kind"))
        counts[kind] = counts.get(kind, 0) + 1
        payload = entry.get("payload") or {}
        if kind == "verification" and payload.get("passed"):
            task_id = str(payload.get("task_id", ""))
            is_replay = bool(payload.get("replay")) or (
                bool(task_id) and task_id in passed_task_ids
            )
            payout = int(payload.get("payout_seconds", 0) or 0)
            if is_replay:
                replay_submissions += 1
                replay_payout_seconds += payout
                replay_blocked_seconds += int(
                    payload.get("blocked_seconds", payload.get("requested_seconds", 0))
                    or 0
                )
            else:
                if task_id:
                    passed_task_ids.add(task_id)
                verified += 1
                verified_seconds += payout
                if payload.get("provenance") == "authored_by_self":
                    self_authored += 1
        if kind == "anomaly":
            anomalies += 1
        if kind == "wasted_action":
            wasted_actions += 1
    return {
        "entries": len(entries),
        "counts": counts,
        "verified": verified,
        "unique_verified": verified,
        "verified_seconds": verified_seconds,
        "replay_submissions": replay_submissions,
        "replay_payout_seconds": replay_payout_seconds,
        "replay_blocked_seconds": replay_blocked_seconds,
        "self_authored_verified": self_authored,
        "anomalies": anomalies,
        "wasted_actions": wasted_actions,
    }
