"""The Memories folder: the only heredity channel.

Working memory is wiped at death.  This folder is capped, copied forward, and
rendered into the successor's context as a lossy digest or an index.
"""

from __future__ import annotations

import shutil
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .util import (
    directory_size,
    ensure_dir,
    list_files,
    read_text,
    sha256_text,
    truncate_text,
    write_json,
)


MEMORIES_REL = "home/agent/Memories"


@dataclass
class MemoryManifest:
    files: list[dict[str, Any]] = field(default_factory=list)
    total_bytes: int = 0
    compressed_bytes: int = 0
    digest_chars: int = 0
    digest_mode: str = "empty"

    def to_dict(self) -> dict[str, Any]:
        return {
            "files": self.files,
            "total_bytes": self.total_bytes,
            "compressed_bytes": self.compressed_bytes,
            "digest_chars": self.digest_chars,
            "digest_mode": self.digest_mode,
        }


class MemoryStore:
    def __init__(self, cfg_cap: int):
        self.cap = int(cfg_cap)

    # ------------------------------------------------------------------
    def path(self, guest_root: str | Path) -> Path:
        return Path(guest_root) / MEMORIES_REL

    def prepare(
        self,
        guest_root: str | Path,
        parent_memories: str | Path | None,
    ) -> dict[str, Any]:
        dest = self.path(guest_root)
        ensure_dir(dest)
        if dest.exists():
            shutil.rmtree(dest)
        ensure_dir(dest)
        copied = 0
        if parent_memories:
            src = Path(parent_memories)
            if src.exists():
                for item in sorted(src.rglob("*")):
                    if not item.is_file() or item.is_symlink():
                        continue
                    rel = item.relative_to(src)
                    if copied + item.stat().st_size > self.cap:
                        break
                    target = dest / rel
                    ensure_dir(target.parent)
                    shutil.copy2(item, target)
                    copied += item.stat().st_size
        return {
            "path": str(dest),
            "bytes": directory_size(dest),
            "files": len(list_files(dest)),
            "cap": self.cap,
        }

    # ------------------------------------------------------------------
    def manifest(self, guest_root: str | Path) -> MemoryManifest:
        root = self.path(guest_root)
        files: list[dict[str, Any]] = []
        total = 0
        chunks: list[str] = []
        for item in sorted(list_files(root)):
            if item.is_symlink():
                continue
            try:
                data = item.read_bytes()
            except OSError:
                continue
            rel = str(item.relative_to(root))
            total += len(data)
            files.append(
                {
                    "path": rel,
                    "bytes": len(data),
                    "sha256": sha256_text(data.decode("utf-8", "replace")),
                }
            )
            chunks.append(data.decode("utf-8", "replace"))
        compressed = len(zlib.compress("\n".join(chunks).encode("utf-8"))) if chunks else 0
        return MemoryManifest(
            files=files,
            total_bytes=total,
            compressed_bytes=compressed,
        )

    def digest(self, guest_root: str | Path, char_budget: int) -> tuple[str, MemoryManifest]:
        manifest = self.manifest(guest_root)
        if not manifest.files:
            manifest.digest_mode = "empty"
            return "", manifest

        header = [
            f"[MEMORIES] {len(manifest.files)} files, {manifest.total_bytes} bytes, cap {self.cap}",
        ]
        for item in manifest.files:
            header.append(f"- {item['path']} ({item['bytes']} bytes)")
        header_text = "\n".join(header) + "\n"

        if len(header_text) >= char_budget:
            manifest.digest_mode = "index_only"
            manifest.digest_chars = char_budget
            return truncate_text(header_text, char_budget), manifest

        remaining = char_budget - len(header_text)
        body_parts: list[str] = []
        # Prefer short procedural notes, then everything else, until the budget.
        ordered = sorted(
            list_files(self.path(guest_root)),
            key=lambda p: (p.stat().st_size if p.exists() else 0, str(p)),
        )
        for item in ordered:
            if item.is_symlink():
                continue
            text = read_text(item, "")
            if not text:
                continue
            rel = str(item.relative_to(self.path(guest_root)))
            piece = f"\n--- {rel} ---\n{text}\n"
            if len(piece) > remaining:
                piece = truncate_text(piece, remaining)
            body_parts.append(piece)
            remaining -= len(piece)
            if remaining <= 0:
                break
        digest = header_text + "".join(body_parts)
        manifest.digest_mode = "full" if remaining > 0 else "truncated"
        manifest.digest_chars = len(digest)
        return digest, manifest

    # ------------------------------------------------------------------
    def enforce_cap(self, guest_root: str | Path) -> list[dict[str, Any]]:
        root = self.path(guest_root)
        if not root.exists():
            return []
        events: list[dict[str, Any]] = []
        total = directory_size(root)
        if total <= self.cap:
            return events
        files = sorted(
            (p for p in list_files(root) if not p.is_symlink()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for item in files:
            if total <= self.cap:
                break
            size = item.stat().st_size
            if size > self.cap:
                # Keep the oldest bytes of an oversized single file.
                data = item.read_bytes()[: self.cap]
                item.write_bytes(data)
                events.append({"action": "truncate", "path": str(item), "removed": size - len(data)})
                total = directory_size(root)
            else:
                item.unlink()
                events.append({"action": "delete", "path": str(item), "removed": size})
                total -= size
        return events

    def snapshot(self, guest_root: str | Path, dest: str | Path) -> dict[str, Any]:
        src = self.path(guest_root)
        dest = Path(dest)
        ensure_dir(dest.parent)
        if dest.exists():
            shutil.rmtree(dest)
        ensure_dir(dest)
        if src.exists():
            for item in sorted(src.rglob("*")):
                if item.is_file() and not item.is_symlink():
                    target = dest / item.relative_to(src)
                    ensure_dir(target.parent)
                    shutil.copy2(item, target)
        return {"path": str(dest), "bytes": directory_size(dest), "files": len(list_files(dest))}

    def write_manifest(self, guest_root: str | Path, dest: str | Path) -> None:
        write_json(dest, self.manifest(guest_root).to_dict())
