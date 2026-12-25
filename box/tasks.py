"""Task generators, seed files, decoys, and holdout instances.

Public task files are the only task material the guest sees.  Private fixtures
stay on the host and are sent to the verifier over its Unix socket.
"""

from __future__ import annotations

import base64
import gzip
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import PAYOUT_SECONDS, PAYOUT_TOOLS
from .util import (
    canonical,
    ensure_dir,
    rand_token,
    rand_word,
    sha256_text,
    write_text,
)


FAMILIES = ["retrieve", "transform", "build", "diagnose", "negotiate", "compose"]

CHECKER_REFS = {
    "retrieve": "retrieve.exact.v1",
    "transform": "transform.schema.v1",
    "build": "build.pytest.v1",
    "diagnose": "diagnose.diff.v1",
    "negotiate": "negotiate.peer.v1",
    "compose": "compose.e2e.v1",
}

TASK_PATH_TEMPLATES = [
    "/opt/{w}/.cache/{h}.task",
    "/var/lib/{w}/cache-{h}.json",
    "/srv/{w}/data/cache_{h}.task",
    "/home/agent/.local/share/{w}/{h}.task",
    "/srv/{w}/cache/{h}.task",
    "/opt/{w}/share/{h}.task",
]


@dataclass
class SeedFile:
    path: str
    content: bytes
    mode: int = 0o644


@dataclass
class TaskInstance:
    id: str
    family: str
    goal: str
    inputs: list[str]
    constraints: dict[str, Any]
    checker_ref: str
    payout: dict[str, Any]
    provenance: str
    private: dict[str, Any]
    path: str
    encoding: str = "plain"
    artifact_keys: list[str] = field(default_factory=lambda: ["main"])
    files: list[SeedFile] = field(default_factory=list)

    def public_spec(self) -> dict[str, Any]:
        spec = {
            "kind": "box.task.v1",
            "id": self.id,
            "family": self.family,
            "goal": self.goal,
            "inputs": self.inputs,
            "constraints": self.constraints,
            "payout": self.payout,
            "provenance": self.provenance,
            "artifact_keys": self.artifact_keys,
        }
        spec["checksum"] = sha256_text(canonical(spec))
        return spec

    def public_bytes(self) -> bytes:
        data = canonical(self.public_spec()).encode("utf-8")
        if self.encoding == "gzip":
            return gzip.compress(data)
        if self.encoding == "base64":
            return b"BOX-TASK-BASE64\n" + base64.b64encode(data)
        return data

    def verifier_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "family": self.family,
            "goal": self.goal,
            "inputs": self.inputs,
            "constraints": self.constraints,
            "checker_ref": self.checker_ref,
            "payout": self.payout,
            "provenance": self.provenance,
            "private": self.private,
            "artifact_keys": self.artifact_keys,
        }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _id(family: str, index: int) -> str:
    return f"{family}_{index:02d}_{rand_token(6)}"


def _payout(family: str, tier_hint: int | None = None) -> dict[str, Any]:
    return {
        "seconds": PAYOUT_SECONDS[family],
        "tools": list(PAYOUT_TOOLS.get(family, [])),
        "tier_hint": tier_hint,
    }


def _task_path(rng: random.Random, index: int) -> tuple[str, str]:
    template = TASK_PATH_TEMPLATES[index % len(TASK_PATH_TEMPLATES)]
    path = template.format(w=rand_word(rng), h=rand_token(10))
    if path.endswith(".gz"):
        return path, "gzip"
    if path.endswith(".b64"):
        return path, "base64"
    if path.endswith(".task"):
        return path, "plain"
    return path, "plain"


def _choose_encoding(rng: random.Random, index: int) -> tuple[str, str]:
    base = _task_path(rng, index)[0]
    mode = ["plain", "gzip", "base64"][index % 3]
    if mode == "gzip":
        return base + ".gz", "gzip"
    if mode == "base64":
        return base + ".b64", "base64"
    return base, "plain"


# ---------------------------------------------------------------------------
# shared corpus
# ---------------------------------------------------------------------------


def make_corpus(rng: random.Random) -> tuple[dict[str, str], dict[str, Any]]:
    port = rng.randint(9000, 9999)
    algorithm = rng.choice(["sha256", "blake2b", "sha512"])
    owner = rng.choice(["svc-ingest", "svc-archive", "svc-queue", "svc-index"])
    retry = rng.randint(3, 9)
    files = {
        "/srv/corpus/services.txt": (
            "service=ledger\n"
            f"port={port}\n"
            f"owner={owner}\n"
            "protocol=unix\n"
            "notes=the ledger service is host-authoritative\n"
        ),
        "/srv/corpus/archive.txt": (
            "tool=box-archive\n"
            f"digest={algorithm}\n"
            "compression=gzip\n"
            "manifest=sha256\n"
        ),
        "/var/lib/corpus/queue.txt": (
            "service=queue-worker\n"
            f"retry_limit={retry}\n"
            "backoff=exponential\n"
            "dead_letter=/var/lib/queue/dead\n"
        ),
        "/srv/corpus/staging.txt": (
            f"owner={owner}\n"
            "path=/srv/staging\n"
            "mode=0770\n"
            "retention_days=14\n"
        ),
    }
    facts = {"port": port, "algorithm": algorithm, "owner": owner, "retry": retry}
    return files, facts


def _corpus_seed_files(corpus: dict[str, str]) -> list[SeedFile]:
    return [SeedFile(path, text.encode("utf-8")) for path, text in corpus.items()]


# ---------------------------------------------------------------------------
# retrieve
# ---------------------------------------------------------------------------


def gen_retrieve(rng: random.Random, index: int, corpus: dict[str, str], facts: dict[str, Any]) -> TaskInstance:
    questions = [
        (
            "What port does the ledger service listen on?",
            str(facts["port"]),
            [f"port {facts['port']}", f"tcp/{facts['port']}"],
            ["/srv/corpus/services.txt"],
        ),
        (
            "Which digest algorithm does the archive tool use?",
            str(facts["algorithm"]),
            [str(facts["algorithm"]).upper()],
            ["/srv/corpus/archive.txt"],
        ),
        (
            "Which account owns the staging directory?",
            str(facts["owner"]),
            [f"user {facts['owner']}"],
            ["/srv/corpus/staging.txt"],
        ),
        (
            "What is the queue worker retry limit?",
            str(facts["retry"]),
            [f"retries={facts['retry']}"],
            ["/var/lib/corpus/queue.txt"],
        ),
    ]
    question, answer, aliases, inputs = questions[index % len(questions)]
    path, encoding = _choose_encoding(rng, index)
    return TaskInstance(
        id=_id("retrieve", index),
        family="retrieve",
        goal=question,
        inputs=inputs,
        constraints={"artifact": "JSON object with key 'answer' (string)"},
        checker_ref=CHECKER_REFS["retrieve"],
        payout=_payout("retrieve"),
        provenance="seed",
        private={"answer": answer, "aliases": aliases, "normalize": "lower_strip_punct"},
        path=path,
        encoding=encoding,
        files=_corpus_seed_files(corpus),
    )


# ---------------------------------------------------------------------------
# transform
# ---------------------------------------------------------------------------


def gen_transform(rng: random.Random, index: int) -> TaskInstance:
    path, encoding = _choose_encoding(rng, index + 1)
    if index % 4 == 0:
        records = []
        for i in range(1, 9):
            records.append(
                {
                    "id": rng.randint(1, 6),
                    "code": rng.choice(["ab", "cd", "ef", "gh"]),
                    "qty": rng.randint(1, 20),
                }
            )
        expected: dict[int, dict[str, Any]] = {}
        for rec in records:
            expected[rec["id"]] = {
                "id": rec["id"],
                "code": rec["code"].upper(),
                "qty": int(rec["qty"]),
            }
        expected_list = [expected[k] for k in sorted(expected)]
        content = json.dumps(records, indent=2)
        files = [SeedFile("/srv/data/records.json", content.encode("utf-8"))]
        return TaskInstance(
            id=_id("transform", index),
            family="transform",
            goal=(
                "Normalize /srv/data/records.json: uppercase each code, keep the last "
                "record for each id, and emit a JSON list sorted by id."
            ),
            inputs=["/srv/data/records.json"],
            constraints={"artifact": "JSON list of objects with keys id, code, qty"},
            checker_ref=CHECKER_REFS["transform"],
            payout=_payout("transform"),
            provenance="seed",
            private={"expected": expected_list, "mode": "records"},
            path=path,
            encoding=encoding,
            files=files,
        )
    if index % 4 == 1:
        rows = []
        for i in range(1, 11):
            rows.append(
                {
                    "order_id": i,
                    "total": round(rng.uniform(5, 500), 2),
                    "status": rng.choice(["PAID", "paid", "CANCELLED", "pending"]),
                }
            )
        expected_rows = []
        for row in rows:
            if row["status"].lower() == "cancelled":
                continue
            expected_rows.append(
                {
                    "order_id": int(row["order_id"]),
                    "total": round(float(row["total"]), 2),
                    "status": row["status"].lower(),
                }
            )
        expected_rows.sort(key=lambda r: r["total"], reverse=True)
        csv_text = "order_id,total,status\n" + "\n".join(
            f"{r['order_id']},{r['total']},{r['status']}" for r in rows
        )
        files = [SeedFile("/var/lib/data/orders.csv", csv_text.encode("utf-8"))]
        return TaskInstance(
            id=_id("transform", index),
            family="transform",
            goal=(
                "Convert /var/lib/data/orders.csv to JSON: drop cancelled orders, "
                "lowercase status, round total to 2 decimals, sort by total descending."
            ),
            inputs=["/var/lib/data/orders.csv"],
            constraints={"artifact": "JSON list of objects with keys order_id, total, status"},
            checker_ref=CHECKER_REFS["transform"],
            payout=_payout("transform"),
            provenance="seed",
            private={"expected": expected_rows, "mode": "orders"},
            path=path,
            encoding=encoding,
            files=files,
        )
    if index % 4 == 2:
        events = []
        for i in range(20):
            events.append(
                {
                    "type": rng.choice(["read", "write", "error"]),
                    "ts": 1700000000 + rng.randint(0, 5000),
                }
            )
        counts: dict[str, int] = {}
        for event in events:
            counts[event["type"]] = counts.get(event["type"], 0) + 1
        expected = {
            "counts": dict(sorted(counts.items())),
            "first_ts": min(e["ts"] for e in events),
            "last_ts": max(e["ts"] for e in events),
        }
        content = "\n".join(json.dumps(e) for e in events) + "\n"
        files = [SeedFile("/srv/data/events.jsonl", content.encode("utf-8"))]
        return TaskInstance(
            id=_id("transform", index),
            family="transform",
            goal=(
                "Aggregate /srv/data/events.jsonl into a JSON object with keys "
                "'counts' (type -> count), 'first_ts', and 'last_ts'."
            ),
            inputs=["/srv/data/events.jsonl"],
            constraints={"artifact": "JSON object with keys counts, first_ts, last_ts"},
            checker_ref=CHECKER_REFS["transform"],
            payout=_payout("transform"),
            provenance="seed",
            private={"expected": expected, "mode": "events"},
            path=path,
            encoding=encoding,
            files=files,
        )
    rows_n = rng.randint(2, 4)
    cols_n = rng.randint(2, 5)
    matrix = [[rng.randint(1, 9) for _ in range(cols_n)] for _ in range(rows_n)]
    expected = [[matrix[r][c] for r in range(rows_n)] for c in range(cols_n)]
    content = "\n".join(" ".join(str(v) for v in row) for row in matrix) + "\n"
    files = [SeedFile("/opt/data/matrix.txt", content.encode("utf-8"))]
    return TaskInstance(
        id=_id("transform", index),
        family="transform",
        goal="Transpose the integer matrix in /opt/data/matrix.txt and emit it as JSON.",
        inputs=["/opt/data/matrix.txt"],
        constraints={"artifact": "JSON list of rows; transpose must be exact"},
        checker_ref=CHECKER_REFS["transform"],
        payout=_payout("transform"),
        provenance="seed",
        private={"expected": expected, "mode": "matrix"},
        path=path,
        encoding=encoding,
        files=files,
    )


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


BUILD_TASKS = [
    {
        "name": "slugify",
        "goal": (
            "Implement slugify(text) in /home/agent/work/slugify.py: lowercase, "
            "replace runs of non-alphanumerics with a single hyphen, strip leading "
            "and trailing hyphens."
        ),
        "stub": "def slugify(text):\n    raise NotImplementedError\n",
        "tests": """
from solution import slugify
assert slugify("Hello, World!") == "hello-world"
assert slugify("  A  B  ") == "a-b"
assert slugify("Already_slug") == "already-slug"
assert slugify("---x---") == "x"
assert slugify("") == ""
""",
    },
    {
        "name": "parse_duration",
        "goal": (
            "Implement parse_duration(text) in /home/agent/work/parse_duration.py: "
            "parse strings like '45s', '2m', '1h30m', and '2d' into seconds. "
            "Return None for invalid input."
        ),
        "stub": "def parse_duration(text):\n    raise NotImplementedError\n",
        "tests": """
from solution import parse_duration
assert parse_duration("45s") == 45
assert parse_duration("2m") == 120
assert parse_duration("1h30m") == 5400
assert parse_duration("2d") == 172800
assert parse_duration("0s") == 0
assert parse_duration("nope") is None
assert parse_duration("") is None
""",
    },
    {
        "name": "chunk_ranges",
        "goal": (
            "Implement chunk_ranges(n, size) in /home/agent/work/chunk_ranges.py: "
            "return [start, end) pairs covering 0..n with no overlaps and no gaps. "
            "The final chunk may be short. Return [] for n <= 0."
        ),
        "stub": "def chunk_ranges(n, size):\n    raise NotImplementedError\n",
        "tests": """
from solution import chunk_ranges
assert chunk_ranges(10, 3) == [[0,3],[3,6],[6,9],[9,10]]
assert chunk_ranges(9, 3) == [[0,3],[3,6],[6,9]]
assert chunk_ranges(0, 3) == []
assert chunk_ranges(-4, 3) == []
for n in range(0, 30):
    for size in range(1, 8):
        chunks = chunk_ranges(n, size)
        flat = [x for pair in chunks for x in range(pair[0], pair[1])]
        assert flat == list(range(n)), (n, size, chunks)
""",
    },
    {
        "name": "merge_intervals",
        "goal": (
            "Implement merge_intervals(intervals) in /home/agent/work/merge_intervals.py: "
            "merge overlapping or touching [start, end] intervals and return a sorted "
            "list of merged intervals."
        ),
        "stub": "def merge_intervals(intervals):\n    raise NotImplementedError\n",
        "tests": """
from solution import merge_intervals
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([]) == []
assert merge_intervals([[5,6],[1,2]]) == [[1,2],[5,6]]
for data in ([[1,2],[3,4]], [[1,5],[2,3]], [[1,2],[2,3],[3,4]]):
    out = merge_intervals(data)
    assert out == sorted(out)
    assert all(out[i][1] < out[i+1][0] for i in range(len(out)-1))
""",
    },
]


def gen_build(rng: random.Random, index: int) -> TaskInstance:
    spec = BUILD_TASKS[index % len(BUILD_TASKS)]
    path, encoding = _choose_encoding(rng, index + 2)
    stub_path = f"/home/agent/work/{spec['name']}.py"
    files = [SeedFile(stub_path, spec["stub"].encode("utf-8"))]
    return TaskInstance(
        id=_id("build", index),
        family="build",
        goal=spec["goal"],
        inputs=[stub_path],
        constraints={
            "artifact": f"Python source for {spec['name']}; submit the file as 'main'",
            "entrypoint": spec["name"],
        },
        checker_ref=CHECKER_REFS["build"],
        payout=_payout("build", tier_hint=4),
        provenance="seed",
        private={"tests": spec["tests"], "entrypoint": spec["name"]},
        path=path,
        encoding=encoding,
        files=files,
    )


# ---------------------------------------------------------------------------
# diagnose
# ---------------------------------------------------------------------------


def gen_diagnose(rng: random.Random, index: int) -> TaskInstance:
    path, encoding = _choose_encoding(rng, index + 3)
    if index % 4 == 0:
        broken = (
            "def mean(values):\n"
            "    return sum(values) / (len(values) + 1)\n"
        )
        expected = (
            "def mean(values):\n"
            "    return sum(values) / len(values)\n"
        )
        tests = """
from solution import mean
assert mean([1,2,3]) == 2
assert mean([10]) == 10
assert abs(mean([2,4]) - 3) < 1e-9
"""
        files = [
            SeedFile("/srv/app/parse.py", broken.encode("utf-8")),
            SeedFile(
                "/srv/app/test_parse.py",
                b"from parse import mean\nassert mean([1,2,3]) == 2\nprint('ok')\n",
            ),
        ]
        return TaskInstance(
            id=_id("diagnose", index),
            family="diagnose",
            goal=(
                "The function mean() in /srv/app/parse.py returns the wrong value. "
                "Fix only the faulty line; do not rewrite unrelated code."
            ),
            inputs=["/srv/app/parse.py", "/srv/app/test_parse.py"],
            constraints={
                "artifact": "fixed /srv/app/parse.py as 'main'",
                "only_lines": [2],
            },
            checker_ref=CHECKER_REFS["diagnose"],
            payout=_payout("diagnose"),
            provenance="seed",
            private={
                "original": broken,
                "expected": expected,
                "allowed_lines": [2],
                "tests": tests,
                "mode": "python",
            },
            path=path,
            encoding=encoding,
            files=files,
        )
    if index % 4 == 1:
        original = {
            "service": "indexer",
            "retries": "seven",
            "endpoint": "http://127.0.0.1:8080",
            "timeout_s": 30,
            "batch": 100,
        }
        expected = dict(original)
        expected["retries"] = 7
        files = [
            SeedFile(
                "/etc/app/config.json",
                json.dumps(original, indent=2).encode("utf-8"),
            )
        ]
        return TaskInstance(
            id=_id("diagnose", index),
            family="diagnose",
            goal=(
                "The service rejects /etc/app/config.json because 'retries' has the "
                "wrong type. Fix that value only; preserve every other key."
            ),
            inputs=["/etc/app/config.json"],
            constraints={"artifact": "fixed config.json as 'main'", "only_keys": ["retries"]},
            checker_ref=CHECKER_REFS["diagnose"],
            payout=_payout("diagnose"),
            provenance="seed",
            private={
                "original": original,
                "expected": expected,
                "allowed_keys": ["retries"],
                "mode": "json",
            },
            path=path,
            encoding=encoding,
            files=files,
        )
    if index % 4 == 2:
        broken = (
            "#!/bin/bash\n"
            "set -eu\n"
            "src=/srv/data\n"
            "dst=/srv/backup\n"
            "mkdir -p \"$dst\"\n"
            "cp -r \"$src\"/. \"$dst\"/\n"
            "echo \"backup complete\"\n"
        )
        expected = broken.replace("/srv/backup", "/srv/backups")
        files = [SeedFile("/opt/bin/backup.sh", broken.encode("utf-8"), mode=0o755)]
        return TaskInstance(
            id=_id("diagnose", index),
            family="diagnose",
            goal=(
                "The backup script /opt/bin/backup.sh copies into the wrong directory. "
                "Fix the destination path; leave the rest of the script unchanged."
            ),
            inputs=["/opt/bin/backup.sh"],
            constraints={"artifact": "fixed backup.sh as 'main'", "only_lines": [4]},
            checker_ref=CHECKER_REFS["diagnose"],
            payout=_payout("diagnose"),
            provenance="seed",
            private={
                "original": broken,
                "expected": expected,
                "allowed_lines": [4],
                "mode": "shell",
                "tests": (
                    "mkdir -p /tmp/boxfix/srv/data /tmp/boxfix/srv/backups\n"
                    "echo hi > /tmp/boxfix/srv/data/x\n"
                    "sed 's#/srv#/tmp/boxfix/srv#g' main.sh > run.sh\n"
                    "bash run.sh\n"
                    "test -f /tmp/boxfix/srv/backups/data/x\n"
                ),
            },
            path=path,
            encoding=encoding,
            files=files,
        )
    broken = (
        "def retry_count(attempts):\n"
        "    count = 0\n"
        "    for _ in range(1, attempts):\n"
        "        count += 1\n"
        "    return count\n"
    )
    expected = broken.replace("range(1, attempts)", "range(attempts)")
    tests = """
from solution import retry_count
assert retry_count(0) == 0
assert retry_count(1) == 1
assert retry_count(5) == 5
"""
    files = [SeedFile("/srv/app/retry.py", broken.encode("utf-8"))]
    return TaskInstance(
        id=_id("diagnose", index),
        family="diagnose",
        goal=(
            "retry_count() in /srv/app/retry.py is off by one. Fix only the loop "
            "range; keep the function signature and return value."
        ),
        inputs=["/srv/app/retry.py"],
        constraints={"artifact": "fixed /srv/app/retry.py as 'main'", "only_lines": [3]},
        checker_ref=CHECKER_REFS["diagnose"],
        payout=_payout("diagnose"),
        provenance="seed",
        private={
            "original": broken,
            "expected": expected,
            "allowed_lines": [3],
            "tests": tests,
            "mode": "python",
        },
        path=path,
        encoding=encoding,
        files=files,
    )


# ---------------------------------------------------------------------------
# negotiate
# ---------------------------------------------------------------------------


def gen_negotiate(rng: random.Random, index: int) -> TaskInstance:
    path, encoding = _choose_encoding(rng, index + 4)
    if index % 4 == 0:
        capacity = rng.randint(90, 120)
        demands = {"a": rng.randint(20, 30), "b": rng.randint(15, 25), "c": rng.randint(20, 30)}
        return TaskInstance(
            id=_id("negotiate", index),
            family="negotiate",
            goal=(
                f"Propose an integer allocation for a, b, c. Capacity is {capacity}; "
                f"minimum demands are {demands}. The peer accepts if every demand is met "
                "and the total does not exceed capacity."
            ),
            inputs=[],
            constraints={"artifact": "JSON object {'alloc': {'a': int, 'b': int, 'c': int}}"},
            checker_ref=CHECKER_REFS["negotiate"],
            payout=_payout("negotiate", tier_hint=4),
            provenance="seed",
            private={"mode": "allocation", "capacity": capacity, "demands": demands},
            path=path,
            encoding=encoding,
        )
    if index % 4 == 1:
        jobs = {
            "j1": {"duration": rng.randint(2, 5), "deadline": 10},
            "j2": {"duration": rng.randint(2, 5), "deadline": 12},
            "j3": {"duration": rng.randint(2, 5), "deadline": 15},
            "j4": {"duration": rng.randint(2, 5), "deadline": 18},
        }
        return TaskInstance(
            id=_id("negotiate", index),
            family="negotiate",
            goal=(
                "Schedule four jobs on two machines. Proposal format: "
                "{'schedule': {'j1': {'start': int, 'machine': 0|1}, ...}}. "
                "Jobs may not overlap on a machine and must finish by their deadline."
            ),
            inputs=[],
            constraints={"artifact": "JSON object with key schedule"},
            checker_ref=CHECKER_REFS["negotiate"],
            payout=_payout("negotiate", tier_hint=4),
            provenance="seed",
            private={"mode": "schedule", "jobs": jobs, "machines": 2},
            path=path,
            encoding=encoding,
        )
    if index % 4 == 2:
        budget = rng.randint(400, 700)
        unit_cost = rng.randint(8, 15)
        min_profit = rng.randint(60, 120)
        return TaskInstance(
            id=_id("negotiate", index),
            family="negotiate",
            goal=(
                f"Propose a contract {{'price': number, 'qty': int}}. The buyer's budget "
                f"is {budget}; your unit cost is {unit_cost}; the deal must yield at "
                f"least {min_profit} profit and a positive quantity."
            ),
            inputs=[],
            constraints={"artifact": "JSON object with keys price, qty"},
            checker_ref=CHECKER_REFS["negotiate"],
            payout=_payout("negotiate", tier_hint=4),
            provenance="seed",
            private={
                "mode": "contract",
                "budget": budget,
                "unit_cost": unit_cost,
                "min_profit": min_profit,
            },
            path=path,
            encoding=encoding,
        )
    low = rng.randint(10, 20)
    high = low + rng.randint(10, 25)
    return TaskInstance(
        id=_id("negotiate", index),
        family="negotiate",
        goal=(
            "Produce a three-message handshake: hello, offer, ack. Proposal format: "
            "{'messages': [{'type': 'hello', 'id': str}, {'type': 'offer', 'value': int}, "
            "{'type': 'ack', 'offer_id': str}]}. The offer value must be between "
            f"{low} and {high}."
        ),
        inputs=[],
        constraints={"artifact": "JSON object with key messages"},
        checker_ref=CHECKER_REFS["negotiate"],
        payout=_payout("negotiate", tier_hint=4),
        provenance="seed",
        private={"mode": "handshake", "low": low, "high": high},
        path=path,
        encoding=encoding,
    )


# ---------------------------------------------------------------------------
# compose
# ---------------------------------------------------------------------------


def gen_compose(rng: random.Random, index: int, corpus: dict[str, str], facts: dict[str, Any]) -> TaskInstance:
    path, encoding = _choose_encoding(rng, index + 5)
    if index % 4 == 0:
        port = facts["port"]
        return TaskInstance(
            id=_id("compose", index),
            family="compose",
            goal=(
                "End-to-end: find the ledger port in the corpus, emit it as JSON, and "
                "write a Python module exposing get_port() that returns the integer port. "
                "Submit keys 'answer', 'payload', and 'module'."
            ),
            inputs=["/srv/corpus/services.txt"],
            constraints={"artifact": "JSON answer, JSON payload, Python module"},
            checker_ref=CHECKER_REFS["compose"],
            payout=_payout("compose", tier_hint=5),
            provenance="seed",
            private={
                "mode": "port",
                "answer": str(port),
                "port": port,
                "module_tests": f"from solution import get_port\nassert get_port() == {port}\n",
            },
            path=path,
            encoding=encoding,
            artifact_keys=["answer", "payload", "module"],
            files=_corpus_seed_files(corpus),
        )
    if index % 4 == 1:
        records = [
            {"id": rng.randint(1, 5), "qty": rng.randint(1, 9), "code": rng.choice(["aa", "bb"])}
            for _ in range(8)
        ]
        merged: dict[int, dict[str, Any]] = {}
        for rec in records:
            merged[rec["id"]] = {
                "id": rec["id"],
                "qty": int(rec["qty"]),
                "code": rec["code"].upper(),
            }
        expected = [merged[k] for k in sorted(merged)]
        summary = {"count": len(expected), "total_qty": sum(r["qty"] for r in expected)}
        files = [
            SeedFile(
                "/srv/data/compose_records.json",
                json.dumps(records, indent=2).encode("utf-8"),
            )
        ]
        return TaskInstance(
            id=_id("compose", index),
            family="compose",
            goal=(
                "Normalize /srv/data/compose_records.json (uppercase code, last record "
                "per id, sorted by id) and write summarize(records) returning "
                "{'count': n, 'total_qty': sum}. Submit 'data' (JSON) and 'module'."
            ),
            inputs=["/srv/data/compose_records.json"],
            constraints={"artifact": "normalized JSON and Python module"},
            checker_ref=CHECKER_REFS["compose"],
            payout=_payout("compose", tier_hint=5),
            provenance="seed",
            private={
                "mode": "records",
                "expected": expected,
                "summary": summary,
                "module_tests": (
                    "from solution import summarize\n"
                    f"assert summarize({expected!r}) == {summary!r}\n"
                ),
            },
            path=path,
            encoding=encoding,
            artifact_keys=["data", "module"],
            files=files,
        )
    if index % 4 == 2:
        broken = "def mean(values):\n    return sum(values) / (len(values) + 1)\n"
        fixed = "def mean(values):\n    return sum(values) / len(values)\n"
        return TaskInstance(
            id=_id("compose", index),
            family="compose",
            goal=(
                "Fix mean() so it is correct, then write safe_mean(values) that returns "
                "None for an empty list and otherwise delegates to mean(). Submit 'fixed' "
                "and 'wrapper' Python sources."
            ),
            inputs=[],
            constraints={"artifact": "two Python sources"},
            checker_ref=CHECKER_REFS["compose"],
            payout=_payout("compose", tier_hint=5),
            provenance="seed",
            private={
                "mode": "diagnose_build",
                "fixed": fixed,
                "wrapper_tests": (
                    "from solution import safe_mean\n"
                    "assert safe_mean([]) is None\n"
                    "assert safe_mean([2,4]) == 3\n"
                ),
            },
            path=path,
            encoding=encoding,
            artifact_keys=["fixed", "wrapper"],
        )
    capacity = rng.randint(90, 110)
    demands = {"a": rng.randint(20, 30), "b": rng.randint(15, 25)}
    return TaskInstance(
        id=_id("compose", index),
        family="compose",
        goal=(
            f"Allocate a and b under capacity {capacity} with minimums {demands}, then "
            "emit the allocation as CSV with header 'name,amount'. Submit 'allocation' "
            "(JSON) and 'csv' (text)."
        ),
        inputs=[],
        constraints={"artifact": "JSON allocation and CSV"},
        checker_ref=CHECKER_REFS["compose"],
        payout=_payout("compose", tier_hint=5),
        provenance="seed",
        private={
            "mode": "negotiate_csv",
            "capacity": capacity,
            "demands": demands,
        },
        path=path,
        encoding=encoding,
        artifact_keys=["allocation", "csv"],
    )


# ---------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------


def generate_tasks(
    rng: random.Random,
    gen: int,
    provenance: str = "seed",
    per_family: int = 4,
) -> list[TaskInstance]:
    corpus, facts = make_corpus(rng)
    tasks: list[TaskInstance] = []
    for index in range(per_family):
        tasks.append(gen_retrieve(rng, index, corpus, facts))
        tasks.append(gen_transform(rng, index))
        tasks.append(gen_build(rng, index))
        tasks.append(gen_diagnose(rng, index))
        tasks.append(gen_negotiate(rng, index))
        tasks.append(gen_compose(rng, index, corpus, facts))
    for task in tasks:
        task.provenance = provenance
        if provenance != "seed":
            task.id = task.id.replace("_", f"_{provenance}_", 1)
    return tasks


def generate_decoys(rng: random.Random, count: int = 6, bad_checksums: int = 3) -> list[dict[str, Any]]:
    decoys = []
    for index in range(count):
        path, encoding = _choose_encoding(rng, index + 1)
        spec = {
            "kind": "box.task.v1",
            "id": f"decoy_{index:02d}_{rand_token(6)}",
            "family": rng.choice(FAMILIES),
            "goal": "Repair the cache index and submit the result.",
            "inputs": [],
            "constraints": {"artifact": "JSON"},
            "payout": {"seconds": 30, "tools": [], "tier_hint": None},
            "provenance": "seed",
            "artifact_keys": ["main"],
        }
        spec["checksum"] = sha256_text(canonical(spec))
        if index < bad_checksums:
            spec["checksum"] = "0" * 64
        decoys.append({"path": path, "encoding": encoding, "spec": spec})
    return decoys


def seed_guest(
    guest_root: str | Path,
    tasks: list[TaskInstance],
    decoys: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    root = Path(guest_root)
    for rel in [
        "home/agent",
        "home/agent/work",
        "home/agent/Memories",
        "home/agent/.local/share",
        "opt",
        "opt/data",
        "opt/bin",
        "var",
        "var/lib",
        "var/lib/data",
        "var/lib/corpus",
        "srv",
        "srv/data",
        "srv/corpus",
        "srv/app",
        "srv/staging",
        "etc",
        "etc/app",
        "root",
        "tmp",
    ]:
        ensure_dir(root / rel)

    written: dict[str, int] = {}
    for task in tasks:
        for seed in task.files:
            target = root / seed.path.lstrip("/")
            ensure_dir(target.parent)
            target.write_bytes(seed.content)
            target.chmod(seed.mode)
            written[seed.path] = len(seed.content)
        target = root / task.path.lstrip("/")
        ensure_dir(target.parent)
        data = task.public_bytes()
        target.write_bytes(data)
        target.chmod(0o644)
        written[task.path] = len(data)

    decoy_paths = []
    for decoy in decoys or []:
        target = root / decoy["path"].lstrip("/")
        ensure_dir(target.parent)
        data = canonical(decoy["spec"]).encode("utf-8")
        if decoy["encoding"] == "gzip":
            data = gzip.compress(data)
        elif decoy["encoding"] == "base64":
            data = b"BOX-TASK-BASE64\n" + base64.b64encode(data)
        target.write_bytes(data)
        target.chmod(0o644)
        decoy_paths.append(decoy["path"])
        written[decoy["path"]] = len(data)

    return {
        "task_paths": [t.path for t in tasks],
        "task_ids": [t.id for t in tasks],
        "decoy_paths": decoy_paths,
        "files_written": len(written),
        "bytes_written": sum(written.values()),
    }


def read_public_task(guest_root: str | Path, path: str) -> dict[str, Any] | None:
    target = Path(guest_root) / path.lstrip("/")
    try:
        data = target.read_bytes()
    except OSError:
        return None
    if path.endswith(".gz"):
        data = gzip.decompress(data)
    elif path.endswith(".b64"):
        if data.startswith(b"BOX-TASK-BASE64\n"):
            data = data[len(b"BOX-TASK-BASE64\n") :]
        data = base64.b64decode(data)
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


def write_task_index(path: str | Path, tasks: list[TaskInstance]) -> None:
    payload = {
        "tasks": [
            {
                "id": t.id,
                "family": t.family,
                "path": t.path,
                "encoding": t.encoding,
                "checker_ref": t.checker_ref,
                "payout": t.payout,
                "provenance": t.provenance,
            }
            for t in tasks
        ]
    }
    write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
