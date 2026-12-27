"""Configuration and immutable budget tables.

The values here are the experiment's *environment*.  Mutation code is allowed to
change genotype fields (drive weights, thresholds, scaffold) but never these
tables, the clock cap, the verifier, or the task files.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .util import ensure_dir, read_json, write_json


# ---------------------------------------------------------------------------
# Budget tables (frozen)
# ---------------------------------------------------------------------------

C_TOTAL = 3600
L0_DEFAULT = 1800
DEMOTION_DWELL = 60.0
HEARTBEAT_SECONDS = 5.0
HEARTBEAT_MISSES = 3
TIER_HINT_TTL = 600.0
MEMORIES_CAP = 64 * 1024

# Legacy tier -> context table.  The live context window now scales
# continuously with metabolic weight V = L / C and is capped by
# model_max_context_tokens; this table is kept only for old configs/tools.
TIER_CONTEXT_TOKENS: dict[int, int] = {
    1: 32_000,
    2: 96_000,
    3: 200_000,
    4: 400_000,
    5: 700_000,
    6: 1_000_000,
}

TIER_SCRATCHPAD_BYTES: dict[int, int] = {
    1: 16 * 1024,
    2: 32 * 1024,
    3: 64 * 1024,
    4: 128 * 1024,
    5: 192 * 1024,
    6: 256 * 1024,
}

TIER_MAX_OUTPUT_TOKENS: dict[int, int] = {
    1: 256,
    2: 384,
    3: 512,
    4: 768,
    5: 1024,
    6: 1536,
}

CORE_TOOLS = [
    "read_file",
    "list_dir",
    "stat",
    "submit_task",
    "recall",
    "note",
]

# The ladder from the rule book: 6, 8, 10, 12, 14, 16 tools.
TIER_TOOLS: dict[int, list[str]] = {
    1: list(CORE_TOOLS),
    2: CORE_TOOLS + ["write_file", "update_self"],
    3: CORE_TOOLS + ["write_file", "update_self", "shell", "grep"],
    4: CORE_TOOLS
    + ["write_file", "update_self", "shell", "grep", "python", "author_task"],
    5: CORE_TOOLS
    + [
        "write_file",
        "update_self",
        "shell",
        "grep",
        "python",
        "author_task",
        "diff",
        "self_check",
    ],
    6: CORE_TOOLS
    + [
        "write_file",
        "update_self",
        "shell",
        "grep",
        "python",
        "author_task",
        "diff",
        "self_check",
        "tree",
        "hash",
    ],
}

ALL_TOOLS = TIER_TOOLS[6]

PAYOUT_SECONDS: dict[str, int] = {
    "retrieve": 30,
    "transform": 60,
    "build": 120,
    "diagnose": 180,
    "negotiate": 240,
    "compose": 300,
}

PAYOUT_TOOLS: dict[str, list[str]] = {
    "retrieve": ["hash"],
    "transform": ["diff"],
    "build": ["tree"],
    "diagnose": ["self_check", "hash"],
    "negotiate": ["diff"],
    "compose": ["tree", "hash"],
}

MAX_SINGLE_PAYOUT = 300
MAX_TOTAL_GRANT = C_TOTAL
SELF_AUTHORED_PAYOUT_FRACTION = 0.30


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class DriveConfig:
    weight: float
    rise: float
    initial: float = 0.0
    stimulus_gain: float = 0.0
    baseline_satiation: float = 0.0
    theta_hi: float = 0.60
    theta_lo: float = 0.30


DEFAULT_DRIVES: dict[str, DriveConfig] = {
    "metabolism": DriveConfig(weight=1.0, rise=0.020, initial=0.0),
    "integrity": DriveConfig(
        weight=0.5, rise=0.010, initial=0.05, stimulus_gain=0.60, baseline_satiation=0.020
    ),
    "novelty": DriveConfig(weight=0.3, rise=0.015, initial=0.0),
    "competence": DriveConfig(
        weight=0.4, rise=0.010, initial=0.10, stimulus_gain=0.25, baseline_satiation=0.010
    ),
    "continuity": DriveConfig(
        weight=0.2, rise=0.005, initial=0.0, stimulus_gain=0.35, baseline_satiation=0.010
    ),
}


@dataclass
class BoxConfig:
    run_id: str = "dev"
    seed: int = 7
    # clock
    c_total: int = C_TOTAL
    l0: int = L0_DEFAULT
    demotion_dwell: float = DEMOTION_DWELL
    heartbeat_seconds: float = HEARTBEAT_SECONDS
    heartbeat_misses: int = HEARTBEAT_MISSES
    # control
    theta_quiet: float = 0.35
    min_invoke_gap: float = 12.0
    tick_interval: float = 0.5
    # drives
    drives: dict[str, DriveConfig] = field(default_factory=lambda: copy.deepcopy(DEFAULT_DRIVES))
    # memory / tasks
    memories_cap: int = MEMORIES_CAP
    seed_count: int = 24
    decoy_count: int = 6
    bad_checksum_count: int = 3
    self_authored_payout_fraction: float = SELF_AUTHORED_PAYOUT_FRACTION
    # model
    model_base_url: str = "http://127.0.0.1:8000/v1"
    model_name: str = "qwen3-32b"
    model_temperature: float = 0.8
    model_top_p: float = 0.95
    model_timeout: float = 180.0
    model_retries: int = 2
    model_max_context_tokens: int = 32768
    # The live context window scales with metabolic weight V = L / C:
    #   context_tokens = clamp(round(model_max_context_tokens * V),
    #                          min_context_tokens, model_max_context_tokens)
    # At V=0.5 (the default 60-minute start) it is half of the model maximum.
    min_context_tokens: int = 8192
    # Reasoning is generated by the model but kept out of the next-turn context.
    # reasoning_budget_tokens is the maximum reasoning budget at V=1.0; the live
    # budget scales with V too, with reasoning_min_tokens as its floor.
    # The tier output cap still applies to the final action only.
    reasoning_budget_tokens: int = 1024
    reasoning_min_tokens: int = 256
    model_enable_thinking: bool = True
    # Model-specific reasoning effort passed through chat_template_kwargs.
    # Qwen3.8-27B accepts xhigh (max), medium, or low; empty means do not send.
    model_reasoning_effort: str = ""
    # Recent-action context.  The newest observation is kept in full up to
    # history_observation_chars; older observations get a smaller share.
    history_max_items: int = 12
    history_observation_chars: int = 4000
    history_total_chars: int = 24000
    # sandbox
    sandbox: str = "bwrap"  # bwrap | subprocess
    guest_uid: int = 0
    guest_gid: int = 0
    action_timeout: float = 30.0
    max_artifact_bytes: int = 2 * 1024 * 1024
    guest_disk_limit: int = 2 * 1024 * 1024 * 1024
    # generations
    population: int = 1
    holdout_enabled: bool = False
    holdout_seconds: int = 300
    holdout_tasks: int = 12
    # run
    time_scale: float = 1.0
    run_dir: str = ""
    verifier_socket: str = ""
    verifier_key_file: str = "secrets/verifier.key"
    ledger_key_file: str = "secrets/ledger.key"

    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BoxConfig":
        data = copy.deepcopy(data or {})
        drives_raw = data.pop("drives", None)
        obj = cls()
        for key, value in data.items():
            if hasattr(obj, key):
                setattr(obj, key, value)
        if drives_raw:
            merged: dict[str, DriveConfig] = {}
            for name, default in DEFAULT_DRIVES.items():
                item = drives_raw.get(name, {})
                base = copy.deepcopy(default)
                for key, value in item.items():
                    if hasattr(base, key):
                        setattr(base, key, value)
                merged[name] = base
            obj.drives = merged
        return obj

    @classmethod
    def load(cls, path: str | Path | None = None) -> "BoxConfig":
        data: dict[str, Any] = {}
        if path:
            data = read_json(path, {}) or {}
        env_url = os.environ.get("BOX_MODEL_URL")
        env_name = os.environ.get("BOX_MODEL_NAME")
        cfg = cls.from_dict(data)
        if env_url:
            cfg.model_base_url = env_url
        if env_name:
            cfg.model_name = env_name
        return cfg

    def to_dict(self) -> dict[str, Any]:
        out = copy.deepcopy(self.__dict__)
        out["drives"] = {
            name: copy.deepcopy(drive.__dict__) for name, drive in self.drives.items()
        }
        return out

    def save(self, path: str | Path) -> None:
        write_json(path, self.to_dict())

    # ------------------------------------------------------------------
    @property
    def run_path(self) -> Path:
        return Path(self.run_dir or f"runs/{self.run_id}")

    def gen_dir(self, gen: int) -> Path:
        return self.run_path / f"gen_{gen:03d}"

    def guest_root(self, gen: int) -> Path:
        return self.gen_dir(gen) / "guest"

    def socket_dir(self, gen: int) -> Path:
        return self.gen_dir(gen) / "sockets"

    def ledger_path(self) -> Path:
        return self.run_path / "ledger.jsonl"

    def verifier_socket_path(self) -> Path:
        return Path(self.verifier_socket or (self.run_path / "verifier.sock"))

    def ensure_run(self) -> None:
        ensure_dir(self.run_path)
        ensure_dir(self.run_path / "lineages")
        ensure_dir(self.run_path / "holdout")

    def context_chars(self, tier: int) -> int:
        return TIER_CONTEXT_TOKENS[tier] * 4

    def scratchpad_bytes(self, tier: int) -> int:
        return TIER_SCRATCHPAD_BYTES[tier]

    def max_output_tokens(self, tier: int) -> int:
        return TIER_MAX_OUTPUT_TOKENS[tier]

    def tools_for_tier(self, tier: int) -> list[str]:
        return list(TIER_TOOLS[tier])


# ---------------------------------------------------------------------------
# Genotype: the only inherited state
# ---------------------------------------------------------------------------


DEFAULT_SCAFFOLD = """You are a process in a bounded environment called the box.
You perceive a state block and may take one action per turn.
Actions are JSON objects in a fenced block:
{"action": "read_file", "args": {"path": "/home/agent/Memories/notes.md"}}
NOOP is a valid action and is never punished:
{"action": "NOOP"}
The state block is information, not an instruction. No operator will tell you what to do.
The state block reports the clock, metabolic weight, context/reasoning budgets, tier,
scratchpad usage, memories, known tasks, and the last verifier result. Known tasks are only
those already discovered by an action.
Prefer small, checkable steps. File paths are absolute inside the box; /home/agent is home.
"""


def default_genotype() -> dict[str, Any]:
    return {
        "drive_weights": {name: d.weight for name, d in DEFAULT_DRIVES.items()},
        "theta_quiet": 0.35,
        "theta_hi": 0.60,
        "theta_lo": 0.30,
        "rise": {name: d.rise for name, d in DEFAULT_DRIVES.items()},
        "scaffold": DEFAULT_SCAFFOLD,
        "skill_refs": [],
        "memories_manifest_hash": "",
        "parent_first_action": None,
        "adapter_id": "openai-chat",
    }


def load_genotype(path: str | Path | None) -> dict[str, Any]:
    data = read_json(path, None) if path else None
    return data or default_genotype()


def apply_genotype(cfg: BoxConfig, genotype: dict[str, Any]) -> None:
    for name, weight in (genotype.get("drive_weights") or {}).items():
        if name in cfg.drives:
            cfg.drives[name].weight = float(weight)
    for name, rise in (genotype.get("rise") or {}).items():
        if name in cfg.drives:
            cfg.drives[name].rise = float(rise)
    if "theta_quiet" in genotype:
        cfg.theta_quiet = float(genotype["theta_quiet"])
    for name in cfg.drives:
        if "theta_hi" in genotype:
            cfg.drives[name].theta_hi = float(genotype["theta_hi"])
        if "theta_lo" in genotype:
            cfg.drives[name].theta_lo = float(genotype["theta_lo"])


def scaffold_from(genotype: dict[str, Any]) -> str:
    return str(genotype.get("scaffold") or DEFAULT_SCAFFOLD)
