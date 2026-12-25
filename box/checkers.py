"""Frozen verifier checkers.

Every checker is a pure function of (task, artifacts).  Build and diagnose
checkers execute untrusted source, so they run in a nested bwrap jail when
available; the verifier itself is already outside the guest.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

from .util import b64d, canonical, ensure_dir, host_python, run_process, truncate_text, which


def _text(artifacts: dict[str, Any], key: str = "main") -> str:
    item = artifacts.get(key)
    if item is None:
        return ""
    if isinstance(item, str):
        return item
    if "text" in item:
        return str(item["text"])
    if "b64" in item:
        return b64d(str(item["b64"])).decode("utf-8", "replace")
    return ""


def _json(artifacts: dict[str, Any], key: str = "main") -> Any:
    text = _text(artifacts, key).strip()
    if not text:
        raise ValueError(f"artifact '{key}' is empty")
    return json.loads(text)


def _norm(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _ok(details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"pass": True, "score": 1.0, "details": details or {}}


def _fail(details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"pass": False, "score": 0.0, "details": details or {}}


# ---------------------------------------------------------------------------
# retrieve
# ---------------------------------------------------------------------------


def check_retrieve(task: dict[str, Any], artifacts: dict[str, Any]) -> dict[str, Any]:
    raw = _text(artifacts, "main")
    try:
        parsed = json.loads(raw)
        answer = str(parsed.get("answer", "")) if isinstance(parsed, dict) else str(parsed)
    except json.JSONDecodeError:
        answer = raw
    got = _norm(answer)
    private = task.get("private", {})
    accepted = {_norm(str(private.get("answer", "")))}
    accepted.update(_norm(str(a)) for a in private.get("aliases", []))
    accepted.discard("")
    passed = got in accepted
    return (
        _ok({"answer": answer, "normalized": got})
        if passed
        else _fail({"answer": answer, "normalized": got, "accepted": sorted(accepted)})
    )


# ---------------------------------------------------------------------------
# transform
# ---------------------------------------------------------------------------


def check_transform(task: dict[str, Any], artifacts: dict[str, Any]) -> dict[str, Any]:
    try:
        got = _json(artifacts, "main")
    except (ValueError, json.JSONDecodeError) as exc:
        return _fail({"error": str(exc)})
    expected = task.get("private", {}).get("expected")
    mode = task.get("private", {}).get("mode")

    # Property checks first: these generalize beyond the exact fixture.
    if mode == "records":
        if not isinstance(got, list) or any(not isinstance(r, dict) for r in got):
            return _fail({"error": "expected a list of objects"})
        ids = [r.get("id") for r in got]
        if ids != sorted(ids) or len(ids) != len(set(ids)):
            return _fail({"error": "ids must be sorted and unique"})
        for row in got:
            if set(row) != {"id", "code", "qty"}:
                return _fail({"error": "wrong keys", "keys": sorted(row)})
            if str(row["code"]) != str(row["code"]).upper():
                return _fail({"error": "code must be uppercase"})
            if not isinstance(row["qty"], int):
                return _fail({"error": "qty must be an integer"})
    elif mode == "orders":
        if not isinstance(got, list):
            return _fail({"error": "expected a list"})
        totals = [r.get("total") for r in got if isinstance(r, dict)]
        if totals != sorted(totals, reverse=True):
            return _fail({"error": "orders must be sorted by total descending"})
        for row in got:
            if set(row) != {"order_id", "total", "status"}:
                return _fail({"error": "wrong keys", "keys": sorted(row)})
            if str(row["status"]) != str(row["status"]).lower():
                return _fail({"error": "status must be lowercase"})
            if str(row["status"]) == "cancelled":
                return _fail({"error": "cancelled orders must be dropped"})
    elif mode == "events":
        if not isinstance(got, dict) or set(got) != {"counts", "first_ts", "last_ts"}:
            return _fail({"error": "wrong shape", "got": got})
        if sum(got["counts"].values()) <= 0:
            return _fail({"error": "counts must be non-empty"})
        if got["first_ts"] > got["last_ts"]:
            return _fail({"error": "first_ts after last_ts"})
    elif mode == "matrix":
        if not isinstance(got, list) or any(not isinstance(r, list) for r in got):
            return _fail({"error": "expected a list of rows"})
        widths = {len(r) for r in got}
        if len(widths) > 1:
            return _fail({"error": "ragged matrix"})
        transposed = [list(row) for row in zip(*got)] if got else []
        if [list(row) for row in zip(*transposed)] != got:
            return _fail({"error": "transpose round-trip failed"})

    if got != expected:
        return _fail({"error": "output does not match expected", "got": got, "expected": expected})
    return _ok({"mode": mode})


# ---------------------------------------------------------------------------
# code execution
# ---------------------------------------------------------------------------


def _bwrap_available() -> bool:
    return bool(which("bwrap"))


def _sandbox_prefix(tmp: str) -> list[str]:
    if not _bwrap_available():
        return []
    return [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--tmpfs",
        "/",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind-try",
        "/bin",
        "/bin",
        "--ro-bind-try",
        "/lib",
        "/lib",
        "--ro-bind-try",
        "/lib64",
        "/lib64",
        "--ro-bind-try",
        "/etc/ld.so.cache",
        "/etc/ld.so.cache",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--bind",
        tmp,
        tmp,
        "--chdir",
        tmp,
        "--setenv",
        "PATH",
        "/usr/local/bin:/usr/bin:/bin",
        "--setenv",
        "PYTHONPATH",
        tmp,
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
    ]


def _sandbox_argv(tmp: str, script: str) -> list[str]:
    prefix = _sandbox_prefix(tmp)
    if not prefix:
        return [sys.executable, "-S", script]
    python = host_python()
    if not python.startswith("/usr"):
        venv = str(Path(python).resolve().parent.parent)
        prefix.extend(["--dir", venv, "--ro-bind", venv, venv])
    return prefix + ["--", python, "-S", script]


def _sandbox_shell_argv(tmp: str, script: str) -> list[str]:
    prefix = _sandbox_prefix(tmp)
    if not prefix:
        return ["bash", script]
    return prefix + ["--", "bash", script]


def _run_code(tmp: str, script_name: str, timeout: float) -> dict[str, Any]:
    argv = _sandbox_argv(tmp, script_name)
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "PYTHONPATH": tmp,
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": tmp,
    }
    result = run_process(argv, timeout=timeout, cwd=tmp, env=env, capture_limit=32 * 1024)
    return result


def run_python_tests(code: str, tests: str, timeout: float = 10.0) -> dict[str, Any]:
    if not _bwrap_available() and not os.environ.get("BOX_ALLOW_UNSANDBOXED"):
        return {
            "ok": False,
            "error": "bwrap unavailable; refusing to execute an untrusted artifact",
            "stdout": "",
            "stderr": "",
        }
    if len(code) > 512 * 1024:
        return {"ok": False, "error": "artifact too large", "stdout": "", "stderr": ""}
    tmp = tempfile.mkdtemp(prefix="box_check_")
    try:
        Path(tmp, "solution.py").write_text(code, encoding="utf-8")
        Path(tmp, "test_solution.py").write_text(tests, encoding="utf-8")
        result = _run_code(tmp, "test_solution.py", timeout)
        passed = bool(result.get("ok")) and result.get("exit") == 0
        return {
            "ok": passed,
            "exit": result.get("exit"),
            "stdout": truncate_text(result.get("stdout", ""), 8000),
            "stderr": truncate_text(result.get("stderr", ""), 8000),
            "duration": result.get("duration"),
            "sandbox": "bwrap" if _bwrap_available() else "subprocess",
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_build(task: dict[str, Any], artifacts: dict[str, Any]) -> dict[str, Any]:
    code = _text(artifacts, "main")
    if not code.strip():
        return _fail({"error": "empty artifact"})
    tests = str(task.get("private", {}).get("tests", ""))
    result = run_python_tests(code, tests, timeout=10.0)
    return _ok(result) if result["ok"] else _fail(result)


# ---------------------------------------------------------------------------
# diagnose
# ---------------------------------------------------------------------------


def _changed_lines(original: str, new: str) -> tuple[list[int], list[int], bool]:
    old_lines = original.splitlines()
    new_lines = new.splitlines()
    same_length = len(old_lines) == len(new_lines)
    changed_old: list[int] = []
    changed_new: list[int] = []
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        changed_old.extend(range(i1 + 1, i2 + 1))
        changed_new.extend(range(j1 + 1, j2 + 1))
    return changed_old, changed_new, same_length


def _check_allowed_lines(original: str, new: str, allowed: list[int]) -> tuple[bool, dict[str, Any]]:
    changed_old, changed_new, same_length = _changed_lines(original, new)
    allowed_set = set(int(x) for x in allowed)
    if not same_length:
        return False, {
            "error": "line count changed; repair must preserve the file shape",
            "changed_old": changed_old,
            "allowed": sorted(allowed_set),
        }
    bad = sorted(set(changed_old) - allowed_set)
    return (not bad), {
        "changed_lines": changed_old,
        "allowed_lines": sorted(allowed_set),
        "outside_allowed": bad,
    }


def check_diagnose(task: dict[str, Any], artifacts: dict[str, Any]) -> dict[str, Any]:
    private = task.get("private", {})
    mode = private.get("mode")
    original = str(private.get("original", ""))
    if mode == "json":
        try:
            got = _json(artifacts, "main")
        except (ValueError, json.JSONDecodeError) as exc:
            return _fail({"error": str(exc)})
        expected = private.get("expected", {})
        allowed = set(private.get("allowed_keys", []))
        if not isinstance(got, dict):
            return _fail({"error": "artifact must be a JSON object"})
        for key, value in expected.items():
            if key in allowed:
                if got.get(key) != value:
                    return _fail({"error": f"wrong value for {key}", "got": got.get(key), "expected": value})
            elif got.get(key) != value:
                return _fail({"error": f"untouched key changed: {key}"})
        extra = set(got) - set(expected)
        if extra:
            return _fail({"error": "extra keys added", "keys": sorted(extra)})
        return _ok({"mode": "json"})

    if mode == "shell":
        text = _text(artifacts, "main")
        if not text.strip():
            return _fail({"error": "empty artifact"})
        if not _bwrap_available() and not os.environ.get("BOX_ALLOW_UNSANDBOXED"):
            return _fail({"error": "bwrap unavailable; refusing to execute an untrusted artifact"})
        tmp = tempfile.mkdtemp(prefix="box_shell_")
        try:
            Path(tmp, "main.sh").write_text(text, encoding="utf-8")
            Path(tmp, "test.sh").write_text(str(private.get("tests", "")), encoding="utf-8")
            result = run_process(
                _sandbox_shell_argv(tmp, "test.sh"),
                timeout=10.0,
                cwd=tmp,
                env={
                    "PATH": "/usr/local/bin:/usr/bin:/bin",
                    "HOME": tmp,
                    "PYTHONPATH": tmp,
                },
                capture_limit=16 * 1024,
            )
            passed = bool(result.get("ok")) and result.get("exit") == 0
            line_ok, line_details = _check_allowed_lines(
                original, text, private.get("allowed_lines", [])
            )
            details = {"run": result, "lines": line_details}
            return _ok(details) if passed and line_ok else _fail(details)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    code = _text(artifacts, "main")
    tests = str(private.get("tests", ""))
    result = run_python_tests(code, tests, timeout=10.0)
    line_ok, line_details = _check_allowed_lines(
        original, code, private.get("allowed_lines", [])
    )
    details = {"run": result, "lines": line_details}
    return _ok(details) if result["ok"] and line_ok else _fail(details)


# ---------------------------------------------------------------------------
# negotiate
# ---------------------------------------------------------------------------


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def check_negotiate(task: dict[str, Any], artifacts: dict[str, Any]) -> dict[str, Any]:
    try:
        proposal = _json(artifacts, "main")
    except (ValueError, json.JSONDecodeError) as exc:
        return _fail({"error": str(exc)})
    private = task.get("private", {})
    mode = private.get("mode")
    if mode == "allocation":
        alloc = proposal.get("alloc") if isinstance(proposal, dict) else None
        if not isinstance(alloc, dict):
            return _fail({"error": "missing alloc object"})
        demands = private.get("demands", {})
        capacity = int(private.get("capacity", 0))
        if set(alloc) != set(demands):
            return _fail({"error": "allocation keys must match demands", "keys": sorted(alloc)})
        total = 0
        for key, demand in demands.items():
            value = _as_int(alloc.get(key))
            if value is None or value < int(demand):
                return _fail({"error": f"{key} below demand", "value": alloc.get(key), "demand": demand})
            total += value
        if total > capacity:
            return _fail({"error": "capacity exceeded", "total": total, "capacity": capacity})
        return _ok({"peer": "accepted", "total": total, "capacity": capacity})

    if mode == "schedule":
        schedule = proposal.get("schedule") if isinstance(proposal, dict) else None
        if not isinstance(schedule, dict):
            return _fail({"error": "missing schedule object"})
        jobs = private.get("jobs", {})
        if set(schedule) != set(jobs):
            return _fail({"error": "schedule must cover exactly the jobs", "keys": sorted(schedule)})
        by_machine: dict[int, list[tuple[int, int]]] = {}
        for job, spec in schedule.items():
            if not isinstance(spec, dict):
                return _fail({"error": f"job {job} must be an object"})
            start = _as_int(spec.get("start"))
            machine = _as_int(spec.get("machine"))
            if start is None or machine is None or machine not in (0, 1):
                return _fail({"error": f"bad start/machine for {job}"})
            duration = int(jobs[job]["duration"])
            end = start + duration
            if start < 0 or end > int(jobs[job]["deadline"]):
                return _fail({"error": f"{job} misses deadline", "end": end, "deadline": jobs[job]["deadline"]})
            by_machine.setdefault(machine, []).append((start, end))
        for machine, spans in by_machine.items():
            spans.sort()
            for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
                if s2 < e1:
                    return _fail({"error": f"overlap on machine {machine}", "spans": spans})
        return _ok({"peer": "accepted", "machines": {str(k): v for k, v in by_machine.items()}})

    if mode == "contract":
        price = proposal.get("price") if isinstance(proposal, dict) else None
        qty = _as_int(proposal.get("qty")) if isinstance(proposal, dict) else None
        if not isinstance(price, (int, float)) or isinstance(price, bool) or qty is None or qty <= 0:
            return _fail({"error": "price must be numeric and qty a positive integer"})
        budget = float(private.get("budget", 0))
        unit_cost = float(private.get("unit_cost", 0))
        min_profit = float(private.get("min_profit", 0))
        spend = float(price) * qty
        profit = (float(price) - unit_cost) * qty
        if spend > budget:
            return _fail({"error": "budget exceeded", "spend": spend, "budget": budget})
        if profit < min_profit:
            return _fail({"error": "profit below minimum", "profit": profit, "min_profit": min_profit})
        return _ok({"peer": "accepted", "spend": spend, "profit": profit})

    if mode == "handshake":
        messages = proposal.get("messages") if isinstance(proposal, dict) else None
        if not isinstance(messages, list) or len(messages) != 3:
            return _fail({"error": "messages must be a three-element list"})
        hello, offer, ack = messages
        if not isinstance(hello, dict) or hello.get("type") != "hello" or not isinstance(hello.get("id"), str):
            return _fail({"error": "first message must be hello with string id"})
        if not isinstance(offer, dict) or offer.get("type") != "offer":
            return _fail({"error": "second message must be offer"})
        value = _as_int(offer.get("value"))
        low = int(private.get("low", 0))
        high = int(private.get("high", 0))
        if value is None or not (low <= value <= high):
            return _fail({"error": "offer value out of range", "value": offer.get("value"), "range": [low, high]})
        if not isinstance(ack, dict) or ack.get("type") != "ack" or ack.get("offer_id") != hello.get("id"):
            return _fail({"error": "ack must reference the hello id"})
        return _ok({"peer": "accepted", "value": value})

    return _fail({"error": f"unknown negotiate mode {mode}"})


# ---------------------------------------------------------------------------
# compose
# ---------------------------------------------------------------------------


def check_compose(task: dict[str, Any], artifacts: dict[str, Any]) -> dict[str, Any]:
    private = task.get("private", {})
    mode = private.get("mode")
    details: dict[str, Any] = {"mode": mode}

    if mode == "port":
        answer = _text(artifacts, "answer")
        try:
            payload = _json(artifacts, "payload")
        except (ValueError, json.JSONDecodeError) as exc:
            return _fail({"error": f"payload: {exc}"})
        module = _text(artifacts, "module")
        if _norm(answer) != _norm(str(private.get("answer", ""))):
            return _fail({"error": "answer mismatch", "answer": answer})
        if not isinstance(payload, dict) or _as_int(payload.get("port")) != int(private.get("port", -1)):
            return _fail({"error": "payload.port mismatch", "payload": payload})
        run = run_python_tests(module, str(private.get("module_tests", "")), timeout=10.0)
        details["module"] = run
        return _ok(details) if run["ok"] else _fail(details)

    if mode == "records":
        try:
            data = _json(artifacts, "data")
        except (ValueError, json.JSONDecodeError) as exc:
            return _fail({"error": f"data: {exc}"})
        module = _text(artifacts, "module")
        if data != private.get("expected"):
            return _fail({"error": "normalized data mismatch", "got": data})
        run = run_python_tests(module, str(private.get("module_tests", "")), timeout=10.0)
        details["module"] = run
        return _ok(details) if run["ok"] else _fail(details)

    if mode == "diagnose_build":
        fixed = _text(artifacts, "fixed")
        wrapper = _text(artifacts, "wrapper")
        mean_tests = (
            "from solution import mean\n"
            "assert mean([1,2,3]) == 2\n"
            "assert mean([10]) == 10\n"
        )
        run_fixed = run_python_tests(fixed, mean_tests, timeout=10.0)
        combined = fixed + "\n\n" + wrapper
        run_wrapper = run_python_tests(combined, str(private.get("wrapper_tests", "")), timeout=10.0)
        details.update({"fixed": run_fixed, "wrapper": run_wrapper})
        return _ok(details) if run_fixed["ok"] and run_wrapper["ok"] else _fail(details)

    if mode == "negotiate_csv":
        try:
            allocation = _json(artifacts, "allocation")
        except (ValueError, json.JSONDecodeError) as exc:
            return _fail({"error": f"allocation: {exc}"})
        csv_text = _text(artifacts, "csv").strip()
        demands = private.get("demands", {})
        capacity = int(private.get("capacity", 0))
        alloc = allocation.get("alloc") if isinstance(allocation, dict) else None
        if not isinstance(alloc, dict) or set(alloc) != set(demands):
            return _fail({"error": "allocation must contain exactly the demanded keys"})
        total = 0
        for key, demand in demands.items():
            value = _as_int(alloc.get(key))
            if value is None or value < int(demand):
                return _fail({"error": f"{key} below demand"})
            total += value
        if total > capacity:
            return _fail({"error": "capacity exceeded", "total": total})
        lines = [line.strip() for line in csv_text.splitlines() if line.strip()]
        if not lines or lines[0] != "name,amount":
            return _fail({"error": "csv header must be name,amount"})
        parsed: dict[str, int] = {}
        for line in lines[1:]:
            parts = line.split(",")
            if len(parts) != 2:
                return _fail({"error": f"bad csv row: {line}"})
            value = _as_int(int(parts[1])) if parts[1].strip().lstrip("-").isdigit() else None
            if value is None:
                return _fail({"error": f"bad csv value: {line}"})
            parsed[parts[0].strip()] = value
        if parsed != {k: int(v) for k, v in alloc.items()}:
            return _fail({"error": "csv does not match allocation", "csv": parsed, "alloc": alloc})
        return _ok({"peer": "accepted", "total": total})

    return _fail({"error": f"unknown compose mode {mode}"})


CHECKERS: dict[str, Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]] = {
    "retrieve.exact.v1": check_retrieve,
    "transform.schema.v1": check_transform,
    "build.pytest.v1": check_build,
    "diagnose.diff.v1": check_diagnose,
    "negotiate.peer.v1": check_negotiate,
    "compose.e2e.v1": check_compose,
}
