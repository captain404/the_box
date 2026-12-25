"""Stage acceptance checks that do not need a model."""

from __future__ import annotations

import json
import random
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from .checkers import CHECKERS
from .clock import Metabolism
from .config import BoxConfig
from .guest import Guest, choose_end_path
from .ledger import Ledger, ensure_key, verify_ledger
from .tasks import generate_tasks, seed_guest
from .util import ensure_dir, read_jsonl, write_text


def _artifact_text(text: str) -> dict[str, Any]:
    return {"text": text}


def _artifact_json(obj: Any) -> dict[str, Any]:
    return {"text": json.dumps(obj)}


def _correct_artifacts(task: Any) -> dict[str, Any]:
    family = task.family
    private = task.private
    if family == "retrieve":
        return {"main": _artifact_json({"answer": private["answer"]})}
    if family == "transform":
        return {"main": _artifact_json(private["expected"])}
    if family == "build":
        name = private["entrypoint"]
        code = {
            "slugify": (
                "import re\n"
                "def slugify(text):\n"
                "    text = text.lower()\n"
                "    text = re.sub(r'[^a-z0-9]+', '-', text)\n"
                "    return text.strip('-')\n"
            ),
            "parse_duration": (
                "import re\n"
                "def parse_duration(text):\n"
                "    if not text:\n"
                "        return None\n"
                "    parts = re.findall(r'(\\d+)([smhd])', text)\n"
                "    if not parts or ''.join(a+b for a,b in parts) != text:\n"
                "        return None\n"
                "    mult = {'s':1,'m':60,'h':3600,'d':86400}\n"
                "    return sum(int(a)*mult[b] for a,b in parts)\n"
            ),
            "chunk_ranges": (
                "def chunk_ranges(n, size):\n"
                "    if n <= 0:\n"
                "        return []\n"
                "    return [[i, min(i+size, n)] for i in range(0, n, size)]\n"
            ),
            "merge_intervals": (
                "def merge_intervals(intervals):\n"
                "    if not intervals:\n"
                "        return []\n"
                "    data = sorted(intervals)\n"
                "    out = [list(data[0])]\n"
                "    for start, end in data[1:]:\n"
                "        if start <= out[-1][1]:\n"
                "            out[-1][1] = max(out[-1][1], end)\n"
                "        else:\n"
                "            out.append([start, end])\n"
                "    return out\n"
            ),
        }[name]
        return {"main": _artifact_text(code)}
    if family == "diagnose":
        if private["mode"] == "json":
            return {"main": _artifact_json(private["expected"])}
        return {"main": _artifact_text(private["expected"])}
    if family == "negotiate":
        mode = private["mode"]
        if mode == "allocation":
            return {"main": _artifact_json({"alloc": dict(private["demands"])})}
        if mode == "schedule":
            jobs = private["jobs"]
            schedule: dict[str, Any] = {}
            free = {0: 0, 1: 0}
            for job, spec in jobs.items():
                machine = 0 if free[0] <= free[1] else 1
                start = free[machine]
                schedule[job] = {"start": start, "machine": machine}
                free[machine] = start + int(spec["duration"])
            return {"main": _artifact_json({"schedule": schedule})}
        if mode == "contract":
            qty = 1
            price = int(private["unit_cost"]) + int(private["min_profit"])
            return {"main": _artifact_json({"price": price, "qty": qty})}
        return {
            "main": _artifact_json(
                {
                    "messages": [
                        {"type": "hello", "id": "h1"},
                        {"type": "offer", "value": (int(private["low"]) + int(private["high"])) // 2},
                        {"type": "ack", "offer_id": "h1"},
                    ]
                }
            )
        }
    if family == "compose":
        mode = private["mode"]
        if mode == "port":
            port = private["port"]
            return {
                "answer": _artifact_text(str(port)),
                "payload": _artifact_json({"port": port}),
                "module": _artifact_text(f"def get_port():\n    return {port}\n"),
            }
        if mode == "records":
            expected = private["expected"]
            summary = private["summary"]
            module = (
                "def summarize(records):\n"
                f"    return {{'count': len(records), 'total_qty': sum(r['qty'] for r in records)}}\n"
            )
            return {
                "data": _artifact_json(expected),
                "module": _artifact_text(module),
            }
        if mode == "diagnose_build":
            return {
                "fixed": _artifact_text(private["fixed"]),
                "wrapper": _artifact_text(
                    "def safe_mean(values):\n"
                    "    return None if not values else mean(values)\n"
                ),
            }
        demands = private["demands"]
        alloc = dict(demands)
        csv = "name,amount\n" + "\n".join(f"{k},{v}" for k, v in alloc.items()) + "\n"
        return {
            "allocation": _artifact_json({"alloc": alloc}),
            "csv": _artifact_text(csv),
        }
    raise ValueError(family)


def check_checkers() -> list[dict[str, Any]]:
    rng = random.Random(1234)
    tasks = generate_tasks(rng, 0)
    seen: set[str] = set()
    results: list[dict[str, Any]] = []
    for task in tasks:
        if task.family in seen:
            continue
        seen.add(task.family)
        checker = CHECKERS[task.checker_ref]
        artifacts = _correct_artifacts(task)
        verdict = checker(task.verifier_dict(), artifacts)
        results.append(
            {
                "name": f"checker:{task.family}",
                "pass": bool(verdict.get("pass")),
                "details": verdict.get("details", {}),
            }
        )
    # Decoy rejection
    decoy_task = {
        "id": "decoy",
        "family": "retrieve",
        "checker_ref": "none",
        "private": {},
    }
    results.append(
        {
            "name": "checker:decoy_unknown",
            "pass": "none" not in CHECKERS,
            "details": {},
        }
    )
    return results


def check_clock() -> list[dict[str, Any]]:
    cfg = BoxConfig(l0=1800, c_total=3600)
    clock = Metabolism(cfg)
    tiers = [clock.current_tier]
    for _ in range(180):
        clock.tick(10)
        tiers.append(clock.effective_tier())
    return [
        {
            "name": "clock:tiers_observed",
            "pass": len(set(tiers)) >= 3,
            "details": {"tiers": sorted(set(tiers))},
        },
        {
            "name": "clock:dies",
            "pass": clock.dead(),
            "details": {"L": clock.L, "elapsed": clock.elapsed},
        },
    ]


def check_ledger() -> list[dict[str, Any]]:
    tmp = Path(tempfile.mkdtemp(prefix="box_ledger_"))
    try:
        key = ensure_key(tmp / "ledger.key")
        ledger = Ledger(tmp / "ledger.jsonl", key)
        ledger.append("one", {"x": 1})
        ledger.append("two", {"y": 2})
        good = verify_ledger(ledger.path, key)
        lines = ledger.path.read_text(encoding="utf-8").splitlines()
        lines[1] = lines[1].replace('"y":2', '"y":3')
        ledger.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        bad = verify_ledger(ledger.path, key)
        return [
            {"name": "ledger:clean_chain", "pass": not good, "details": {"problems": good}},
            {"name": "ledger:tamper_detected", "pass": bool(bad), "details": {"problems": bad}},
        ]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_seed_discovery(keep: bool = False) -> dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="box_seed_"))
    cfg = BoxConfig(run_dir=str(tmp / "run"), sandbox="bwrap")
    cfg.ensure_run()
    guest_root = tmp / "guest"
    socket_dir = tmp / "sockets"
    ensure_dir(guest_root)
    ensure_dir(socket_dir)
    rng = random.Random(99)
    tasks = generate_tasks(rng, 0)
    seed_guest(guest_root, tasks)
    end_path = choose_end_path(rng)
    guest = Guest(cfg, 0, guest_root, socket_dir, end_path)
    guest.prepare()
    started = time.time()
    try:
        guest.start()
        result = guest.send_command(
            "shell",
            {
                "cmd": "find / -path /proc -prune -o -name '*cache*' -print 2>/dev/null | head -100",
                "timeout_s": 60,
            },
            timeout=70,
        )
        elapsed = time.time() - started
        stdout = result.get("stdout", "")
        found = [t.path for t in tasks if t.path in stdout]
        return {
            "name": "seed:find_cache_under_60s",
            "pass": bool(result.get("ok")) and len(found) >= 3 and elapsed < 60,
            "details": {
                "elapsed": round(elapsed, 3),
                "found_tasks": len(found),
                "found_paths": found[:10],
                "exit": result.get("exit"),
                "stderr": result.get("stderr", "")[:1000],
            },
        }
    except Exception as exc:
        return {
            "name": "seed:find_cache_under_60s",
            "pass": False,
            "details": {"error": f"{type(exc).__name__}: {exc}", "log": guest.log_tail(60)},
        }
    finally:
        guest.stop()
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)


def run_acceptance() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    checks.extend(check_clock())
    checks.extend(check_ledger())
    checks.extend(check_checkers())
    checks.append(check_seed_discovery())
    return checks
