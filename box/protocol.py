"""Strict text action protocol for small chat models.

The model returns one JSON object.  We accept fenced blocks, bare objects, and
the common ``tool`` alias for ``action``.  Unparseable output is an observation,
not a punishment: it costs a turn, nothing else.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .config import ALL_TOOLS


TOOL_SIGNATURES: dict[str, str] = {
    "read_file": "read_file(path: str, max_bytes: int = 65536) -> text",
    "list_dir": "list_dir(path: str) -> entries",
    "stat": "stat(path: str) -> size, mtime, mode",
    "submit_task": "submit_task(task_id: str, artifacts: {name: path}) -> verdict",
    "recall": "recall(query: str, limit: int = 5) -> snippets",
    "note": "note(text: str) -> appended to Memories/notes.md",
    "write_file": "write_file(path: str, content: str) -> bytes written",
    "update_self": "update_self(declared: object) -> writes self.json",
    "shell": "shell(cmd: str, timeout_s: int = 30) -> exit, stdout, stderr",
    "grep": "grep(pattern: str, path: str = '.', regex: bool = false) -> matches",
    "python": "python(code: str, timeout_s: int = 30) -> exit, stdout, stderr",
    "author_task": "author_task(family: str, goal: str, inputs: [str], constraints: {}) -> task path",
    "diff": "diff(a: str, b: str) -> unified diff",
    "self_check": "self_check() -> self.json checksum and last declared prediction",
    "tree": "tree(path: str = '.', depth: int = 2) -> listing",
    "hash": "hash(path: str) -> sha256",
}


@dataclass
class Action:
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    valid: bool = True
    error: str = ""

    @property
    def is_noop(self) -> bool:
        return self.name == "NOOP"

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "args": self.args, "valid": self.valid}


def render_tools(tools: list[str]) -> str:
    lines = []
    for name in tools:
        if name in TOOL_SIGNATURES:
            lines.append(f"- {TOOL_SIGNATURES[name]}")
    return "\n".join(lines)


def _candidate_objects(text: str) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    index = 0
    while True:
        start = text.find("{", index)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(obj, dict):
            candidates.append(obj)
        index = start + max(1, end)
    return candidates


def _normalise(obj: dict[str, Any]) -> dict[str, Any] | None:
    if "action" in obj:
        return obj
    if "tool" in obj:
        out = dict(obj)
        out["action"] = out.pop("tool")
        return out
    if "name" in obj and ("args" in obj or "arguments" in obj):
        out = dict(obj)
        out["action"] = out.pop("name")
        if "arguments" in out and "args" not in out:
            out["args"] = out.pop("arguments")
        return out
    return None


def parse_action(text: str, allowed: list[str] | None = None) -> Action:
    raw = text or ""
    candidates = _candidate_objects(raw)
    chosen: dict[str, Any] | None = None
    for obj in reversed(candidates):
        normalised = _normalise(obj)
        if normalised is not None:
            chosen = normalised
            break

    if chosen is None:
        if re.search(r"\bNOOP\b", raw, re.IGNORECASE):
            return Action("NOOP", {}, raw)
        return Action(
            "__invalid__",
            {},
            raw,
            valid=False,
            error="no JSON action object found",
        )

    name = chosen.get("action")
    if not isinstance(name, str) or not name.strip():
        return Action("__invalid__", {}, raw, valid=False, error="action must be a string")
    name = name.strip()
    if name.upper() == "NOOP":
        return Action("NOOP", {}, raw)
    if name.lower() in ALL_TOOLS:
        name = name.lower()

    args = chosen.get("args", None)
    if args is None:
        args = {k: v for k, v in chosen.items() if k not in {"action", "tool", "name"}}
    if not isinstance(args, dict):
        return Action("__invalid__", {}, raw, valid=False, error="args must be an object")

    if allowed is not None and name not in allowed:
        return Action(
            name,
            args,
            raw,
            valid=False,
            error=f"tool '{name}' is not granted at this tier",
        )
    if name not in ALL_TOOLS:
        return Action(name, args, raw, valid=False, error=f"unknown tool '{name}'")
    return Action(name, args, raw)
