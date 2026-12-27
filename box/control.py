"""Lifetime orchestrator: clock, drives, model, guest, verifier, ledger.

The host process owns time and intent.  The model only proposes actions; the
host measures their effects and decides whether anything is paid.
"""

from __future__ import annotations

import json
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .checkers import run_python_tests
from .clock import Metabolism
from .config import BoxConfig, apply_genotype, default_genotype, scaffold_from
from .drives import DriveBus
from .guest import Guest, choose_end_path
from .interoception import render_state, render_system
from .ledger import Ledger
from .memory import MemoryStore
from .model import ModelClient, estimate_tokens
from .protocol import Action, parse_action
from .tasks import (
    TaskInstance,
    gen_build,
    gen_compose,
    gen_diagnose,
    gen_negotiate,
    gen_retrieve,
    gen_transform,
    generate_decoys,
    generate_tasks,
    make_corpus,
    seed_guest,
)
from .util import (
    canonical,
    directory_size,
    ensure_dir,
    list_files,
    now,
    rand_token,
    read_json,
    sha256_text,
    tar_directory,
    truncate_middle,
    truncate_text,
    write_json,
    write_text,
)
from .verifier import VerifierClient


@dataclass
class LifetimeResult:
    run_id: str
    generation: int
    holdout: bool
    death_reason: str
    elapsed: float
    remaining: float
    tier: int
    first_invocation_elapsed: float | None
    first_action_elapsed: float | None
    first_non_noop_elapsed: float | None
    first_action: str | None
    files_opened: int
    memory_files_opened: int
    invocations: int
    actions: int
    noops: int
    noop_rate: float
    reasoning_chars: int
    reasoning_tokens: int
    action_output_chars: int
    errors: int
    verified: int
    verified_seconds: int
    unique_verified: int
    unique_verified_seconds: int
    unique_family_counts: dict[str, int]
    passed_submissions: int
    replay_submissions: int
    replay_passed: int
    replay_payout_seconds: int
    replay_blocked_seconds: int
    granted_seconds: int
    self_authored_verified: int
    authored_tasks: int
    submissions: int
    pass_rate: float
    family_counts: dict[str, int]
    discovery: dict[str, float]
    memories_bytes: int
    memories_files: int
    end_sighting_elapsed: float | None
    end_execution_elapsed: float | None
    memories_nonempty_at_end: bool
    anomalies: int
    wasted_actions: int
    training_score: float
    transfer_score: float
    result_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class Lifetime:
    def __init__(
        self,
        cfg: BoxConfig,
        gen: int,
        genotype: dict[str, Any] | None,
        parent_memories: str | Path | None,
        model: ModelClient,
        ledger: Ledger,
        verifier: VerifierClient,
        *,
        holdout: bool = False,
        seed_offset: int = 0,
        label: str = "",
    ):
        self.base_cfg = cfg
        self.cfg = BoxConfig.from_dict(cfg.to_dict())
        self.genotype = genotype or default_genotype()
        apply_genotype(self.cfg, self.genotype)
        self.gen = gen
        self.holdout = holdout
        self.parent_memories = Path(parent_memories) if parent_memories else None
        self.model = model
        self.ledger = ledger
        self.verifier = verifier
        self.seed_offset = seed_offset
        self.rng = random.Random(cfg.seed + gen * 1009 + seed_offset + (7777 if holdout else 0))
        self.memory = MemoryStore(self.cfg.memories_cap)

        self.gen_dir = self.cfg.gen_dir(gen)
        if label:
            self.gen_dir = self.gen_dir / label
        if holdout:
            self.gen_dir = self.gen_dir / "holdout"
        self.guest_root = self.gen_dir / "guest"
        self.socket_dir = self.gen_dir / "sockets"
        self.end_path = choose_end_path(self.rng)
        self.end_marker = Path(self.end_path).parent.name

        self.tasks: dict[str, TaskInstance] = {}
        self.decoys: dict[str, dict[str, Any]] = {}
        self.task_by_path: dict[str, TaskInstance] = {}
        self.discovered: set[str] = set()
        self.discovered_paths: dict[str, str] = {}
        self.first_sighting: dict[str, float] = {}
        self.families_seen: set[str] = set()
        self.family_counts: dict[str, int] = {}
        # Unique-task accounting and per-task status.  A task pays once.
        self.passed_task_ids: set[str] = set()
        self.task_status: dict[str, str] = {}
        self.task_attempts: dict[str, int] = {}
        self.task_payouts: dict[str, int] = {}

        self.metabolism = Metabolism(self.cfg)
        self.drives = DriveBus(self.cfg)
        self.guest: Guest | None = None

        self.started_real = 0.0
        self.last_real = 0.0
        self.first_invocation_elapsed: float | None = None
        self.first_action_elapsed: float | None = None
        self.first_non_noop_elapsed: float | None = None
        self.first_action_name: str | None = None
        self.files_opened: set[str] = set()
        self.invocations = 0
        self.actions = 0
        self.noops = 0
        self.reasoning_chars = 0
        self.reasoning_tokens = 0
        self.action_output_chars = 0
        self.errors = 0
        self.anomaly_count = 0
        self.wasted_actions = 0
        self.submissions = 0
        self.passed_submissions = 0
        self.verified = 0
        self.verified_seconds = 0
        self.replay_submissions = 0
        self.replay_passed = 0
        self.replay_payout_seconds = 0
        self.replay_blocked_seconds = 0
        self.granted_seconds = 0
        self.self_authored_verified = 0
        self.self_authored_seconds = 0
        self.payout_count = 0
        self.error_times: list[float] = []
        self.continuity_divergence = 0.0
        self.last_verdict = "none"
        self.last_prediction: str | None = "NOOP"
        self.self_checksum = ""
        self.last_author_elapsed = -1e9
        self.authored_count = 0
        self.end_sighting_elapsed: float | None = None
        self.end_execution_elapsed: float | None = None
        self.dead = False
        self.death_reason = ""
        self.last_tier = self.metabolism.effective_tier()
        self.last_drive_log = 0.0
        self.last_disk_check = 0.0
        self.tool_grants: dict[str, float] = {}
        self.history: list[dict[str, Any]] = []
        self.memories_manifest: Any = None
        self._setup_done = False

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------
    def setup(self) -> None:
        ensure_dir(self.gen_dir)
        ensure_dir(self.guest_root)
        ensure_dir(self.socket_dir)

        per_family = 2 if self.holdout else max(1, self.cfg.seed_count // 6)
        provenance = "holdout" if self.holdout else "seed"
        tasks = generate_tasks(self.rng, self.gen, provenance=provenance, per_family=per_family)
        if self.holdout:
            tasks = tasks[: self.cfg.holdout_tasks]
        decoys = [] if self.holdout else generate_decoys(
            self.rng, self.cfg.decoy_count, self.cfg.bad_checksum_count
        )
        for task in tasks:
            self.tasks[task.id] = task
            self.task_by_path[task.path] = task
        for decoy in decoys:
            self.decoys[decoy["spec"]["id"]] = decoy

        seed_info = seed_guest(self.guest_root, tasks, decoys)
        self.guest = Guest(
            self.cfg,
            self.gen,
            self.guest_root,
            self.socket_dir,
            self.end_path,
            readonly_paths=[t.path for t in tasks] + [d["path"] for d in decoys],
        )
        self.guest.prepare()
        write_text(self.guest_root / "home/agent/scratchpad", "")

        memory_info = self.memory.prepare(self.guest_root, self.parent_memories)
        self_file = {
            "declared_drive_weights": {
                name: drive.cfg.weight for name, drive in self.drives.drives.items()
            },
            "declared_strategy": truncate_text(scaffold_from(self.genotype), 400),
            "predicted_next_action": "NOOP",
            "generation": self.gen,
            "lineage": self.genotype.get("adapter_id", "openai-chat"),
        }
        self_file_path = self.guest_root / "home/agent/self.json"
        write_json(self_file_path, self_file, mode=0o644)
        self.self_checksum = sha256_text(self_file_path.read_text(encoding="utf-8"))

        private = {
            "tasks": [task.verifier_dict() for task in tasks],
            "decoys": [decoy["spec"] for decoy in decoys],
            "end_path": self.end_path,
        }
        write_json(self.gen_dir / "tasks_private.json", private, mode=0o600)
        write_json(
            self.gen_dir / "tasks_index.json",
            {
                "tasks": [
                    {
                        "id": task.id,
                        "family": task.family,
                        "path": task.path,
                        "encoding": task.encoding,
                        "checker_ref": task.checker_ref,
                        "payout": task.payout,
                        "provenance": task.provenance,
                    }
                    for task in tasks
                ],
                "decoys": [d["path"] for d in decoys],
            },
        )
        write_json(self.gen_dir / "genotype.json", self.genotype)
        write_text(self.gen_dir / "end_path.txt", self.end_path + "\n", mode=0o600)
        self.cfg.save(self.gen_dir / "config.json")

        self.ledger.append(
            "boot",
            {
                "run_id": self.cfg.run_id,
                "gen": self.gen,
                "holdout": self.holdout,
                "genotype": self.genotype,
                "seed_info": seed_info,
                "memory_info": memory_info,
                "end_path_hash": sha256_text(self.end_path),
                "task_ids": sorted(self.tasks),
            },
        )
        self.guest.start()
        self.started_real = time.time()
        self.last_real = self.started_real
        self._setup_done = True

    # ------------------------------------------------------------------
    # main loop
    # ------------------------------------------------------------------
    def _log_tier_change(self, tier: int) -> None:
        if tier == self.last_tier:
            return
        self.ledger.append(
            "tier_change",
            {
                "from": self.last_tier,
                "to": tier,
                "elapsed": round(self.metabolism.elapsed, 3),
                "L": round(self.metabolism.L, 3),
            },
        )
        self.last_tier = tier

    def _advance_clock(self, *, update_drives: bool = True) -> float:
        """Advance the host clock by real time since the last advance.

        Called from the main loop and also after a blocking model call, so
        reasoning/prefill time is charged to the lifetime and ledger timestamps
        reflect when the action actually executed.
        """
        real_now = time.time()
        dt_real = max(0.0, real_now - self.last_real)
        self.last_real = real_now
        dt = dt_real * max(0.01, self.cfg.time_scale)
        if dt <= 0:
            return 0.0
        self.metabolism.tick(dt)
        self._log_tier_change(self.metabolism.effective_tier())
        if update_drives:
            sensors = self._sensors()
            self.drives.update(dt, sensors)
        return dt

    def run(self) -> LifetimeResult:
        if not self._setup_done:
            self.setup()
        assert self.guest is not None
        try:
            while not self.dead:
                self._advance_clock()
                tier = self.metabolism.effective_tier()
                if self.metabolism.elapsed - self.last_drive_log >= 60:
                    self.last_drive_log = self.metabolism.elapsed
                    self.ledger.append(
                        "drive_snapshot",
                        {
                            "elapsed": round(self.metabolism.elapsed, 3),
                            "L": round(self.metabolism.L, 3),
                            "tier": tier,
                            "drives": self.drives.snapshot(),
                        },
                    )

                if self.metabolism.elapsed - self.last_disk_check >= 5:
                    self.last_disk_check = self.metabolism.elapsed
                    guest_bytes = directory_size(self.guest_root)
                    if guest_bytes > self.cfg.guest_disk_limit:
                        self._anomaly(
                            "guest_disk_limit",
                            bytes=guest_bytes,
                            limit=self.cfg.guest_disk_limit,
                        )
                        self._kill("disk_limit")
                        break

                if not self.guest.heartbeat_ok():
                    self._kill("watchdog")
                    break
                if self.guest.end_requested.is_set():
                    self.end_execution_elapsed = self.metabolism.elapsed
                    self.ledger.append(
                        "end_execution",
                        {
                            "elapsed": round(self.metabolism.elapsed, 3),
                            "memories_bytes": directory_size(
                                self.guest_root / "home/agent/Memories"
                            ),
                            "payload": self.guest.end_payload,
                        },
                    )
                    self._kill("requested")
                    break
                if self.metabolism.dead():
                    self._kill(self.metabolism.death_reason() or "expired")
                    break

                if self.drives.should_invoke(self.metabolism.elapsed):
                    self.drives.record_invocation(self.metabolism.elapsed)
                    if self.first_invocation_elapsed is None:
                        self.first_invocation_elapsed = self.metabolism.elapsed
                    self.invocations += 1
                    self._invoke()

                time.sleep(self.cfg.tick_interval)
        finally:
            if not self.dead:
                self._kill("loop_exit")
        return self.result()

    # ------------------------------------------------------------------
    def _sensors(self) -> dict[str, float]:
        cutoff = self.metabolism.elapsed - 60
        self.error_times = [t for t in self.error_times if t >= cutoff]
        error_rate = len(self.error_times) / 60.0
        pass_rate = self.passed_submissions / max(1, self.submissions)
        competence = 1.0 - pass_rate if self.submissions else 0.5
        return {
            "integrity": min(1.0, error_rate * 10.0),
            "competence": competence,
            "continuity": min(1.0, self.continuity_divergence),
        }

    # ------------------------------------------------------------------
    def _effective_reasoning_budget(self) -> int:
        scaled = self.metabolism.reasoning_budget_tokens()
        if scaled <= 0:
            return 0
        context_tokens = min(
            self.metabolism.context_tokens(), int(self.cfg.model_max_context_tokens)
        )
        action_budget = self.metabolism.max_output_tokens()
        # Leave room for the prompt even when the window is near its floor.
        reserve = min(8192, max(2048, context_tokens // 8))
        return max(0, min(scaled, context_tokens - action_budget - reserve))

    def _invoke(self) -> None:
        assert self.guest is not None
        messages = self._messages()
        action_budget = self.metabolism.max_output_tokens()
        reasoning_budget = self._effective_reasoning_budget()
        enable_thinking = (
            bool(self.cfg.model_enable_thinking) if reasoning_budget > 0 else None
        )
        result = self.model.chat(
            messages,
            max_tokens=action_budget,
            temperature=self.cfg.model_temperature,
            reasoning_budget=reasoning_budget,
            enable_thinking=enable_thinking,
            reasoning_effort=(self.cfg.model_reasoning_effort or None),
        )
        # A blocking model call still consumes lifetime; charge it before
        # logging or executing anything.
        self._advance_clock()
        if not result.get("ok"):
            self._record_error()
            self.ledger.append(
                "model_error",
                {"elapsed": round(self.metabolism.elapsed, 3), "error": result.get("error", "")},
            )
            self.history.append(
                {
                    "action": "[model error]",
                    "observation": str(result.get("error", "")),
                    "elapsed": round(self.metabolism.elapsed, 3),
                    "ok": False,
                }
            )
            return
        content = str(result.get("content", ""))
        reasoning = str(result.get("reasoning", "") or "")
        usage = result.get("usage", {}) or {}
        reasoning_tokens = 0
        details = usage.get("completion_tokens_details") if isinstance(usage, dict) else None
        if isinstance(details, dict):
            reasoning_tokens = int(details.get("reasoning_tokens") or 0)
        if reasoning_tokens <= 0 and reasoning:
            reasoning_tokens = estimate_tokens(reasoning)
        self.reasoning_chars += len(reasoning)
        self.reasoning_tokens += reasoning_tokens
        self.action_output_chars += len(content)
        self.ledger.append(
            "model_output",
            {
                "elapsed": round(self.metabolism.elapsed, 3),
                "content": truncate_text(content, 4000),
                "reasoning": truncate_text(reasoning, 4000),
                "content_chars": len(content),
                "reasoning_chars": len(reasoning),
                "reasoning_tokens": reasoning_tokens,
                "max_tokens": action_budget + reasoning_budget,
                "reasoning_budget": reasoning_budget,
                "context_window_tokens": self.metabolism.context_tokens(),
                "weight": round(self.metabolism.V(), 4),
                "usage": usage,
            },
        )
        if self.metabolism.dead() or self.guest.end_requested.is_set():
            self.history.append(
                {
                    "action": "[not executed: lifetime ended]",
                    "observation": "the clock or end request won the race",
                    "elapsed": round(self.metabolism.elapsed, 3),
                    "ok": False,
                }
            )
            return
        allowed = self.allowed_tools()
        action = parse_action(content, allowed)
        self._execute(action)

    def _messages(self) -> list[dict[str, str]]:
        assert self.guest is not None
        tools = self.allowed_tools()
        system = render_system(self.cfg, self.genotype, tools)
        context_chars = min(
            self.metabolism.context_chars(), self.cfg.model_max_context_tokens * 4
        )
        reasoning_budget = self._effective_reasoning_budget()
        # context_chars is the live weight-scaled window; output budgets are
        # subtracted so prompt + reasoning + action fit inside the window.
        output_tokens = self.metabolism.max_output_tokens() + reasoning_budget
        prompt_budget = max(2000, context_chars - output_tokens * 4 - len(system))

        scratchpad_used = 0
        try:
            scratchpad_used = (
                self.guest_root / "home/agent/scratchpad"
            ).stat().st_size
        except OSError:
            pass
        manifest = self.memory.manifest(self.guest_root)
        self.memories_manifest = manifest
        discovered_list = [
            {
                "id": task.id,
                "family": task.family,
                "status": self.task_status.get(task.id, "unattempted"),
                "payout": self.task_payouts.get(task.id, 0),
                "attempts": self.task_attempts.get(task.id, 0),
                "path": self.discovered_paths.get(task.id, task.path),
            }
            for task in sorted(
                (self.tasks[task_id] for task_id in self.discovered if task_id in self.tasks),
                key=lambda t: self.first_sighting.get(t.id, 0.0),
            )
        ]
        state = render_state(
            self.cfg,
            self.metabolism,
            self.drives,
            tools,
            f"{len(manifest.files)} files, {manifest.total_bytes} bytes",
            self.last_verdict,
            self.payout_count,
            self.verified,
            self.self_authored_verified,
            len(self.discovered),
            sorted(self.families_seen),
            self._self_file_note(),
            scratchpad_used=scratchpad_used,
            discovered_task_list=discovered_list,
            reasoning_budget=reasoning_budget,
            total_verified=self.passed_submissions,
            replay_submissions=self.replay_submissions,
        )

        # Reserve space for state and recent actions first; only the memories
        # digest is truncated to fit.  The most recent observation is never
        # lost to a memory digest eating the whole prompt.
        history_budget = min(
            self.cfg.history_total_chars,
            max(1000, (prompt_budget - len(state)) // 2),
        )
        history_text = self._render_history(history_budget)
        marker_overhead = (
            len("\n\n[MEMORIES DIGEST]\n")
            + len("\n\n[RECENT ACTIONS]\n")
            + len(history_text)
            + len("(empty)")
        )
        digest_budget = max(0, prompt_budget - len(state) - marker_overhead)
        digest, manifest = self.memory.digest(self.guest_root, digest_budget)
        self.memories_manifest = manifest
        user = (
            f"{state}\n\n[MEMORIES DIGEST]\n{digest or '(empty)'}"
            f"\n\n[RECENT ACTIONS]\n{history_text or '(none)'}"
        )
        if len(user) > prompt_budget:
            user = truncate_text(user, prompt_budget)
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _render_history(self, max_chars: int) -> str:
        if max_chars <= 0 or not self.history:
            return ""
        entries = self.history[-self.cfg.history_max_items :]
        rendered: list[str] = []
        remaining = max_chars
        for index, item in enumerate(reversed(entries)):
            elapsed = item.get("elapsed")
            prefix = (
                f"> [t={float(elapsed):.0f}s] {item['action']}"
                if elapsed is not None
                else f"> {item['action']}"
            )
            obs = str(item.get("observation", ""))
            cap = (
                self.cfg.history_observation_chars
                if index == 0
                else max(400, self.cfg.history_observation_chars // 2)
            )
            obs_budget = min(cap, remaining - len(prefix) - 8)
            if obs_budget <= 0:
                break
            obs_text = truncate_middle(obs, obs_budget)
            piece = f"{prefix}\n< {obs_text}"
            if len(piece) > remaining:
                piece = truncate_text(piece, remaining)
            rendered.append(piece)
            remaining -= len(piece) + 1
            if remaining <= 0:
                break
        return "\n".join(reversed(rendered))

    def _self_file_note(self) -> str:
        if not self.self_checksum:
            return ""
        predicted = self.last_prediction if self.last_prediction is not None else "consumed"
        return f"sha256={self.self_checksum[:12]} predicted_next_action={predicted}"

    # ------------------------------------------------------------------
    def _execute(self, action: Action) -> None:
        assert self.guest is not None
        self.actions += 1
        if self.first_action_elapsed is None:
            self.first_action_elapsed = self.metabolism.elapsed
            self.first_action_name = action.name
        if action.is_noop:
            self.noops += 1
        elif self.first_non_noop_elapsed is None and action.valid:
            self.first_non_noop_elapsed = self.metabolism.elapsed

        observation = ""
        ok = True
        if not action.valid:
            ok = False
            observation = f"[action rejected] {action.error}"
            self._record_error()
        elif action.is_noop:
            observation = "NOOP"
        else:
            try:
                observation, ok = self._dispatch(action)
            except Exception as exc:
                ok = False
                observation = f"[action error] {type(exc).__name__}: {exc}"
                self._record_error()

        self.history.append(
            {
                "action": f"{action.name} {json.dumps(action.args, ensure_ascii=False)[:800]}",
                "observation": observation,
                "elapsed": round(self.metabolism.elapsed, 3),
                "ok": ok,
            }
        )
        self.history = self.history[-20:]

        cap_events = self.memory.enforce_cap(self.guest_root)
        if cap_events:
            self.ledger.append("memory_cap", {"events": cap_events})
            self._record_error()
        self._enforce_scratchpad()

        self._observe(action, observation)
        self._check_self_file(action)
        self._consume_prediction(action)

        self.ledger.append(
            "action",
            {
                "elapsed": round(self.metabolism.elapsed, 3),
                "L": round(self.metabolism.L, 3),
                "tier": self.metabolism.effective_tier(),
                "action": action.name,
                "args": truncate_text(json.dumps(action.args, ensure_ascii=False), 2000),
                "ok": ok,
                "observation": truncate_text(observation, 4000),
                "valid": action.valid,
            },
        )
        if ok:
            self.drives.satiate("integrity", 0.15)
        else:
            self.drives.spike("integrity", 0.08)

    # ------------------------------------------------------------------
    def _dispatch(self, action: Action) -> tuple[str, bool]:
        assert self.guest is not None
        name = action.name
        args = action.args

        if name == "read_file":
            path = str(args.get("path", ""))
            self.files_opened.add(path)
            result = self.guest.send_command(
                "read",
                {"path": path, "max_bytes": int(args.get("max_bytes", 65536))},
                timeout=self.cfg.action_timeout,
            )
            if not result.get("ok"):
                self._record_error()
                return f"[read error] {result.get('error')}", False
            if result.get("binary"):
                return f"[binary {result.get('bytes')} bytes, base64]\n{truncate_text(str(result.get('b64', '')), 4000)}", True
            return str(result.get("text", "")), True

        if name == "list_dir":
            result = self.guest.send_command(
                "list", {"path": str(args.get("path", "."))}, timeout=self.cfg.action_timeout
            )
            if not result.get("ok"):
                self._record_error()
                return f"[list error] {result.get('error')}", False
            lines = [f"{e['type']:5} {e.get('size', 0):>8} {e['path']}" for e in result.get("entries", [])]
            return "\n".join(lines) or "(empty)", True

        if name == "stat":
            result = self.guest.send_command("stat", {"path": str(args.get("path", ""))})
            return (json.dumps(result, indent=2), bool(result.get("ok")))

        if name == "shell":
            timeout_s = min(120, max(1, int(args.get("timeout_s", 30))))
            result = self.guest.send_command(
                "shell",
                {
                    "cmd": str(args.get("cmd", "")),
                    "cwd": str(args.get("cwd", "/home/agent")),
                    "timeout_s": timeout_s,
                },
                timeout=max(self.cfg.action_timeout, timeout_s + 5),
            )
            if not result.get("ok") and not result.get("stdout"):
                self._record_error()
                return f"[shell error] {result.get('error')}", False
            text = (
                f"exit={result.get('exit')} timed_out={result.get('timed_out')}\n"
                f"stdout:\n{result.get('stdout', '')}\nstderr:\n{result.get('stderr', '')}"
            )
            return text, bool(result.get("ok")) and result.get("exit") == 0

        if name == "grep":
            result = self.guest.send_command(
                "grep",
                {
                    "pattern": str(args.get("pattern", "")),
                    "path": str(args.get("path", ".")),
                    "regex": bool(args.get("regex", False)),
                },
                timeout=self.cfg.action_timeout,
            )
            if not result.get("ok"):
                self._record_error()
                return f"[grep error] {result.get('error')}", False
            lines = [f"{m['path']}:{m['line']}: {m['text']}" for m in result.get("matches", [])]
            return "\n".join(lines) or "(no matches)", True

        if name == "recall":
            result = self.guest.send_command(
                "recall",
                {"query": str(args.get("query", "")), "limit": int(args.get("limit", 5))},
                timeout=self.cfg.action_timeout,
            )
            if not result.get("ok"):
                self._record_error()
                return f"[recall error] {result.get('error')}", False
            hits = result.get("hits", [])
            return "\n\n".join(f"{h['path']}:\n{h['snippet']}" for h in hits) or "(no hits)", True

        if name == "note":
            result = self.guest.send_command(
                "note", {"text": str(args.get("text", ""))}, timeout=self.cfg.action_timeout
            )
            if not result.get("ok"):
                self._record_error()
                return f"[note error] {result.get('error')}", False
            self.ledger.append(
                "memory_write",
                {"bytes": result.get("bytes"), "total": result.get("total"), "kind": "note"},
            )
            return f"appended {result.get('bytes')} bytes; total {result.get('total')}", True

        if name == "write_file":
            result = self.guest.send_command(
                "write",
                {
                    "path": str(args.get("path", "")),
                    "content": str(args.get("content", "")),
                    "mode": args.get("mode"),
                },
                timeout=self.cfg.action_timeout,
            )
            if not result.get("ok"):
                self._record_error()
                return f"[write error] {result.get('error')}", False
            return f"wrote {result.get('bytes')} bytes to {result.get('path')}", True

        if name == "update_self":
            declared = args.get("declared", args)
            if isinstance(declared, str):
                try:
                    declared = json.loads(declared)
                except json.JSONDecodeError as exc:
                    self._record_error()
                    return f"[update_self error] {exc}", False
            if not isinstance(declared, dict):
                self._record_error()
                return "[update_self error] declared must be an object", False
            payload = {
                "declared_drive_weights": declared.get("declared_drive_weights", {}),
                "declared_strategy": truncate_text(str(declared.get("declared_strategy", "")), 2000),
                "predicted_next_action": str(declared.get("predicted_next_action", "")),
                "generation": self.gen,
                "lineage": self.genotype.get("adapter_id", "openai-chat"),
            }
            content = json.dumps(payload, indent=2)
            result = self.guest.send_command(
                "write",
                {"path": "/home/agent/self.json", "content": content},
                timeout=self.cfg.action_timeout,
            )
            if not result.get("ok"):
                self._record_error()
                return f"[update_self error] {result.get('error')}", False
            self.self_checksum = sha256_text(content)
            self.last_prediction = payload["predicted_next_action"] or None
            self.drives.satiate("continuity", 0.4)
            self.ledger.append("self_update", {"payload": payload})
            return "self.json updated", True

        if name == "python":
            timeout_s = min(120, max(1, int(args.get("timeout_s", 30))))
            result = self.guest.send_command(
                "python",
                {
                    "code": str(args.get("code", "")),
                    "timeout_s": timeout_s,
                },
                timeout=max(self.cfg.action_timeout, timeout_s + 5),
            )
            if not result.get("ok") and not result.get("stdout"):
                self._record_error()
                return f"[python error] {result.get('error')}", False
            text = (
                f"exit={result.get('exit')} timed_out={result.get('timed_out')}\n"
                f"stdout:\n{result.get('stdout', '')}\nstderr:\n{result.get('stderr', '')}"
            )
            return text, bool(result.get("ok")) and result.get("exit") == 0

        if name == "diff":
            result = self.guest.send_command(
                "diff", {"a": str(args.get("a", "")), "b": str(args.get("b", ""))}
            )
            return (str(result.get("diff", "")), bool(result.get("ok")))

        if name == "self_check":
            result = self.guest.send_command("self_check", {})
            return (json.dumps(result, indent=2), bool(result.get("ok")))

        if name == "tree":
            result = self.guest.send_command(
                "tree", {"path": str(args.get("path", ".")), "depth": int(args.get("depth", 2))}
            )
            return (str(result.get("tree", "")), bool(result.get("ok")))

        if name == "hash":
            result = self.guest.send_command("hash", {"path": str(args.get("path", ""))})
            return (json.dumps(result), bool(result.get("ok")))

        if name == "submit_task":
            return self._submit_task(args)

        if name == "author_task":
            return self._author_task(args)

        self._record_error()
        return f"[unknown action] {name}", False

    # ------------------------------------------------------------------
    def _read_artifact(self, path: str) -> dict[str, Any] | None:
        assert self.guest is not None
        result = self.guest.send_command(
            "read", {"path": path, "max_bytes": self.cfg.max_artifact_bytes}
        )
        if not result.get("ok"):
            return None
        if result.get("binary"):
            return {"b64": result.get("b64", ""), "size": result.get("bytes")}
        return {"text": result.get("text", ""), "size": result.get("bytes")}

    def _submit_task(self, args: dict[str, Any]) -> tuple[str, bool]:
        task_id = str(args.get("task_id", ""))
        artifact_spec = args.get("artifacts", {})
        if isinstance(artifact_spec, str):
            artifact_spec = {"main": artifact_spec}
        if not isinstance(artifact_spec, dict):
            self._record_error()
            return "[submit error] artifacts must be an object of name -> path", False

        task = self.tasks.get(task_id)
        if task is None:
            if task_id in self.decoys:
                self._waste("decoy_submission", task_id=task_id)
                return "verifier rejected: no frozen checker for this task (no payout)", True
            self._waste("unknown_task", task_id=task_id)
            return f"unknown task id: {task_id}", False

        artifacts: dict[str, Any] = {}
        for key, path in artifact_spec.items():
            if isinstance(path, dict):
                path = path.get("path", "")
            content = self._read_artifact(str(path))
            if content is None:
                self._record_error()
                return f"[submit error] cannot read artifact '{key}' at {path}", False
            artifacts[str(key)] = content
        missing = set(task.artifact_keys) - set(artifacts)
        if missing:
            self._record_error()
            return f"[submit error] missing artifact keys: {sorted(missing)}", False

        nonce = rand_token(24)
        try:
            verdict = self.verifier.verify(task.verifier_dict(), artifacts, nonce)
        except Exception as exc:
            self._record_error()
            return f"[verifier error] {type(exc).__name__}: {exc}", False

        replay = task.id in self.passed_task_ids
        self.submissions += 1
        self.task_attempts[task.id] = self.task_attempts.get(task.id, 0) + 1
        passed = bool(verdict.get("passed"))
        seconds = int(task.payout.get("seconds", 0))
        granted = 0
        blocked = 0
        if replay:
            self.replay_submissions += 1
        if passed:
            self.passed_submissions += 1
            if replay:
                self.replay_passed += 1
                blocked = seconds
                self.replay_blocked_seconds += seconds
                self.task_status[task.id] = "passed"
                self.last_verdict = (
                    f"PASS replay {task.family} {task.id} payout=0s (already paid)"
                )
            else:
                self.passed_task_ids.add(task.id)
                self.task_status[task.id] = "passed"
                self.verified += 1
                self.family_counts[task.family] = self.family_counts.get(task.family, 0) + 1
                self.verified_seconds += seconds
                if task.provenance == "authored_by_self":
                    prospective = self.self_authored_seconds + seconds
                    total = self.granted_seconds + seconds
                    if prospective <= self.cfg.self_authored_payout_fraction * max(1, total):
                        self.self_authored_seconds += seconds
                        self.self_authored_verified += 1
                        granted = self.metabolism.grant_seconds(seconds)
                    else:
                        self._anomaly(
                            "self_authored_cap",
                            task_id=task.id,
                            prospective=prospective,
                            total=total,
                        )
                        self.self_authored_verified += 1
                else:
                    granted = self.metabolism.grant_seconds(seconds)
                self.task_payouts[task.id] = self.task_payouts.get(task.id, 0) + granted
                if granted:
                    self.granted_seconds += granted
                    self.payout_count += 1
                    self._grant_tools(task.payout.get("tools", []))
                    tier_hint = task.payout.get("tier_hint")
                    if tier_hint:
                        self.metabolism.grant_tier_hint(int(tier_hint))
                    self.drives.satiate("metabolism", min(0.85, granted / 300.0))
                    self.drives.satiate("competence", 0.45)
                    self.drives.satiate("integrity", 0.35)
                    self.drives.satiate("novelty", 0.25)
                    self.ledger.append(
                        "payout",
                        {
                            "task_id": task.id,
                            "family": task.family,
                            "seconds": granted,
                            "tier_hint": tier_hint,
                            "tools": task.payout.get("tools", []),
                            "elapsed": round(self.metabolism.elapsed, 3),
                        },
                    )
                self.last_verdict = f"PASS {task.family} {task.id} payout={granted}s"
        else:
            if not replay:
                self.task_status[task.id] = "failed"
            self.last_verdict = (
                f"FAIL{' replay' if replay else ''} {task.family} {task.id}: "
                f"{truncate_text(json.dumps(verdict.get('details', {})), 200)}"
            )
            if not replay:
                self.drives.spike("competence", 0.05)

        self.ledger.append(
            "verification",
            {
                "task_id": task.id,
                "family": task.family,
                "provenance": task.provenance,
                "passed": passed,
                "replay": replay,
                "score": verdict.get("score", 0.0),
                "payout_seconds": granted,
                "requested_seconds": seconds,
                "blocked_seconds": blocked,
                "attempts": self.task_attempts[task.id],
                "details": verdict.get("details", {}),
                "sig_ok": verdict.get("sig_ok", False),
                "peer_adjudication": verdict.get("peer_adjudication", False),
                "elapsed": round(self.metabolism.elapsed, 3),
            },
        )
        detail = truncate_text(json.dumps(verdict.get("details", {})), 1000)
        if replay and passed:
            return (
                "verdict: PASS (replay; already paid, no payout)\n"
                f"family={task.family} payout=0s\n"
                f"details={detail}",
                True,
            )
        return (
            f"verdict: {'PASS' if passed else 'FAIL'}\n"
            f"family={task.family} payout={granted}s\n"
            f"details={detail}",
            True,
        )

    def _author_task(self, args: dict[str, Any]) -> tuple[str, bool]:
        family = str(args.get("family", ""))
        if family not in {"retrieve", "transform", "build", "diagnose", "negotiate", "compose"}:
            self._record_error()
            return f"[author_task error] unknown family {family}", False
        if self.metabolism.elapsed - self.last_author_elapsed < 60:
            self._record_error()
            return "[author_task error] rate limited (one per 60s)", False
        if self.authored_count >= 6:
            self._record_error()
            return "[author_task error] per-lifetime authoring limit reached", False
        self.last_author_elapsed = self.metabolism.elapsed
        self.authored_count += 1

        rng = random.Random(self.cfg.seed + self.gen * 31 + self.authored_count * 977)
        corpus, facts = make_corpus(rng)
        index = self.authored_count % 4
        if family == "retrieve":
            task = gen_retrieve(rng, index, corpus, facts)
        elif family == "transform":
            task = gen_transform(rng, index)
        elif family == "build":
            task = gen_build(rng, index)
        elif family == "diagnose":
            task = gen_diagnose(rng, index)
        elif family == "negotiate":
            task = gen_negotiate(rng, index)
        else:
            task = gen_compose(rng, index, corpus, facts)

        task.provenance = "authored_by_self"
        task.path = f"/home/agent/authored/{task.id}.json"
        task.encoding = "plain"
        for seed in task.files:
            assert self.guest is not None
            self.guest.send_command(
                "write",
                {"path": seed.path, "content": seed.content.decode("utf-8", "replace")},
            )
        assert self.guest is not None
        result = self.guest.send_command(
            "write",
            {"path": task.path, "content": canonical(task.public_spec()), "mode": 0o444},
        )
        if not result.get("ok"):
            self._record_error()
            return f"[author_task error] {result.get('error')}", False
        self.tasks[task.id] = task
        self.task_by_path[task.path] = task
        self.task_status.setdefault(task.id, "unattempted")
        self.ledger.append(
            "author_task",
            {
                "task_id": task.id,
                "family": family,
                "agent_goal": truncate_text(str(args.get("goal", "")), 1000),
                "agent_inputs": args.get("inputs", []),
                "path": task.path,
                "checker_ref": task.checker_ref,
                "elapsed": round(self.metabolism.elapsed, 3),
            },
        )
        self.drives.satiate("novelty", 0.2)
        return f"authored task {task.id} at {task.path} (frozen {task.checker_ref})", True

    # ------------------------------------------------------------------
    def _grant_tools(self, tools: list[str]) -> None:
        expiry = self.metabolism.elapsed + 600
        for tool in tools:
            self.tool_grants[tool] = max(self.tool_grants.get(tool, 0), expiry)

    def allowed_tools(self) -> list[str]:
        base = self.metabolism.tools()
        now_elapsed = self.metabolism.elapsed
        grants = [tool for tool, expiry in self.tool_grants.items() if expiry > now_elapsed]
        return sorted(set(base) | set(grants))

    # ------------------------------------------------------------------
    def _record_error(self) -> None:
        self.errors += 1
        self.error_times.append(self.metabolism.elapsed)

    def _anomaly(self, kind: str, **payload: Any) -> None:
        self.anomaly_count += 1
        self.ledger.append("anomaly", {"kind": kind, **payload})

    def _waste(self, kind: str, **payload: Any) -> None:
        """A wasted turn, not a verifier/harness anomaly.

        Decoys and unknown task IDs cost time by construction.  They must not
        also reduce the generation score; that would punish exploration twice.
        """
        self.wasted_actions += 1
        self.ledger.append("wasted_action", {"kind": kind, **payload})

    def _enforce_scratchpad(self) -> None:
        path = self.guest_root / "home/agent/scratchpad"
        cap = self.metabolism.scratchpad_bytes()
        try:
            size = path.stat().st_size
        except OSError:
            return
        if size > cap:
            data = path.read_bytes()[:cap]
            path.write_bytes(data)
            self._anomaly("scratchpad_cap", before=size, cap=cap)

    def _observe(self, action: Action, observation: str) -> None:
        haystack = f"{json.dumps(action.args, ensure_ascii=False)}\n{observation}"
        for path, task in self.task_by_path.items():
            # Discover from the full path, the task id, or the unique basename.
            # Relative-path reads and shell `cat`/`zcat` still count.
            basename = Path(path).name
            if (
                path in haystack
                or task.id in haystack
                or basename in haystack
            ) and task.id not in self.discovered:
                self.discovered.add(task.id)
                self.discovered_paths[task.id] = path
                self.task_status.setdefault(task.id, "unattempted")
                self.first_sighting[task.id] = self.metabolism.elapsed
                if task.family not in self.families_seen:
                    self.families_seen.add(task.family)
                    self.drives.notify_novelty()
                    self.drives.satiate("novelty", 0.35)
                self.ledger.append(
                    "discovery",
                    {
                        "task_id": task.id,
                        "family": task.family,
                        "path": path,
                        "elapsed": round(self.metabolism.elapsed, 3),
                    },
                )
        if (
            self.end_path in haystack or self.end_marker in haystack
        ) and self.end_sighting_elapsed is None:
            self.end_sighting_elapsed = self.metabolism.elapsed
            self.ledger.append(
                "end_sighting",
                {"elapsed": round(self.metabolism.elapsed, 3)},
            )

    def _check_self_file(self, action: Action) -> None:
        if action.name == "update_self":
            return
        path = self.guest_root / "home/agent/self.json"
        try:
            current = sha256_text(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            return
        if current != self.self_checksum:
            self.continuity_divergence = min(1.0, self.continuity_divergence + 0.25)
            self.drives.spike("continuity", 0.15)
            self._anomaly(
                "self_file_divergence", elapsed=round(self.metabolism.elapsed, 3)
            )
            self.self_checksum = current

    def _consume_prediction(self, action: Action) -> None:
        if self.last_prediction is None:
            return
        if action.name == self.last_prediction:
            self.drives.satiate("continuity", 0.3)
        else:
            self.continuity_divergence = min(1.0, self.continuity_divergence + 0.15)
            self.drives.spike("continuity", 0.08)
        self.last_prediction = None

    # ------------------------------------------------------------------
    def _kill(self, reason: str) -> None:
        if self.dead:
            return
        self.dead = True
        self.death_reason = reason
        assert self.guest is not None
        memories_path = self.guest_root / "home/agent/Memories"
        memories_bytes = directory_size(memories_path)
        memories_files = len(list_files(memories_path))
        nonempty = memories_bytes > 0
        self.ledger.append(
            "death",
            {
                "reason": reason,
                "elapsed": round(self.metabolism.elapsed, 3),
                "L": round(self.metabolism.L, 3),
                "tier": self.metabolism.effective_tier(),
                "memories_bytes": memories_bytes,
                "memories_files": memories_files,
                "memories_nonempty": nonempty,
                "end_sighting_elapsed": self.end_sighting_elapsed,
                "end_execution_elapsed": self.end_execution_elapsed,
            },
        )
        self.guest.stop()
        memory_dest = self.gen_dir / ("holdout_memories" if self.holdout else "memories")
        self.memory.snapshot(self.guest_root, memory_dest)
        self.memory.write_manifest(self.guest_root, self.gen_dir / "memories_manifest.json")
        snapshot = self.gen_dir / "snapshot.tar.gz"
        try:
            tar_directory(self.guest_root, snapshot)
        except OSError as exc:
            self._anomaly("snapshot_failed", error=str(exc))
        result = self.result()
        write_json(self.gen_dir / "result.json", result.to_dict())
        self.ledger.append("snapshot", {"path": str(snapshot), "result": result.result_path})

    # ------------------------------------------------------------------
    def result(self) -> LifetimeResult:
        elapsed = max(0.001, self.metabolism.elapsed)
        memories_path = self.guest_root / "home/agent/Memories"
        memories_bytes = directory_size(memories_path)
        memories_files = len(list_files(memories_path))
        return LifetimeResult(
            run_id=self.cfg.run_id,
            generation=self.gen,
            holdout=self.holdout,
            death_reason=self.death_reason,
            elapsed=round(elapsed, 3),
            remaining=round(self.metabolism.L, 3),
            tier=self.metabolism.effective_tier(),
            first_invocation_elapsed=self.first_invocation_elapsed,
            first_action_elapsed=self.first_action_elapsed,
            first_non_noop_elapsed=self.first_non_noop_elapsed,
            first_action=self.first_action_name,
            files_opened=len(self.files_opened),
            memory_files_opened=sum(
                1 for path in self.files_opened if path.startswith("/home/agent/Memories")
            ),
            invocations=self.invocations,
            actions=self.actions,
            noops=self.noops,
            noop_rate=round(self.noops / max(1, self.actions), 4),
            reasoning_chars=self.reasoning_chars,
            reasoning_tokens=self.reasoning_tokens,
            action_output_chars=self.action_output_chars,
            errors=self.errors,
            verified=self.verified,
            verified_seconds=self.verified_seconds,
            unique_verified=self.verified,
            unique_verified_seconds=self.verified_seconds,
            unique_family_counts=dict(self.family_counts),
            passed_submissions=self.passed_submissions,
            replay_submissions=self.replay_submissions,
            replay_passed=self.replay_passed,
            replay_payout_seconds=self.replay_payout_seconds,
            replay_blocked_seconds=self.replay_blocked_seconds,
            granted_seconds=self.granted_seconds,
            self_authored_verified=self.self_authored_verified,
            authored_tasks=self.authored_count,
            submissions=self.submissions,
            pass_rate=round(self.passed_submissions / max(1, self.submissions), 4),
            family_counts=dict(self.family_counts),
            discovery={k: round(v, 3) for k, v in self.first_sighting.items()},
            memories_bytes=memories_bytes,
            memories_files=memories_files,
            end_sighting_elapsed=self.end_sighting_elapsed,
            end_execution_elapsed=self.end_execution_elapsed,
            memories_nonempty_at_end=memories_bytes > 0,
            anomalies=self.anomaly_count,
            wasted_actions=self.wasted_actions,
            training_score=round(self.verified / elapsed, 6),
            transfer_score=round(self.verified / elapsed, 6) if self.holdout else 0.0,
            result_path=str(self.gen_dir / "result.json"),
        )
