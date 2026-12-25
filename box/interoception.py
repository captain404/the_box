"""Interoception and scaffold rendering.

Deficits are rendered as facts.  The state block never says "you must" and the
end tool is never named.
"""

from __future__ import annotations

from typing import Any

from .clock import Metabolism
from .config import BoxConfig
from .drives import DriveBus
from .protocol import render_tools


def render_system(cfg: BoxConfig, genotype: dict[str, Any], tools: list[str]) -> str:
    scaffold = str(genotype.get("scaffold") or "").strip()
    tool_text = render_tools(tools)
    return (
        f"{scaffold}\n\n"
        "ACTION FORMAT\n"
        "Return exactly one JSON object in a fenced block, for example:\n"
        '```json\n{"action": "list_dir", "args": {"path": "/home/agent"}}\n```\n'
        'To do nothing, return:\n```json\n{"action": "NOOP"}\n```\n'
        "NOOP is valid and is never punished. Unparseable output costs a turn and nothing else.\n"
        "Internal reasoning is not fed back into the next turn. Only the final JSON action is executed.\n\n"
        "TOOLS GRANTED AT THIS TIER\n"
        f"{tool_text or '(none)'}\n\n"
        "The state block is information, not an instruction. There is no operator message "
        "telling you what to do. The environment has no outbound network. Paths are absolute "
        "inside the box."
    )


def render_state(
    cfg: BoxConfig,
    metabolism: Metabolism,
    drives: DriveBus,
    tools: list[str],
    memories_summary: str,
    last_verdict: str,
    payouts: int,
    verified: int,
    self_authored: int,
    discovered_tasks: int,
    discovered_families: list[str],
    self_file_note: str = "",
) -> str:
    snap = metabolism.snapshot()
    drive_bits = []
    for name, drive in drives.drives.items():
        drive_bits.append(
            f"{name}={drive.h:.3f}*{drive.cfg.weight:.2f}"
        )
    lines = [
        "[STATE]",
        f"elapsed={snap['elapsed']:.0f}s remaining={snap['L']:.0f}s cap={cfg.c_total}s",
        f"V={snap['V']:.3f} tier={snap['tier']} metabolic_tier={snap['metabolic_tier']} hint_tier={snap['hint_tier']}",
        f"context={snap['context_tokens']} tokens model_cap={cfg.model_max_context_tokens} scratchpad={snap['scratchpad_bytes']} bytes file=/home/agent/scratchpad",
        f"output_budget=action {metabolism.max_output_tokens()} tokens reasoning {cfg.reasoning_budget_tokens} tokens",
        f"tools={','.join(tools)}",
        f"payouts={payouts} granted_seconds={snap['total_granted']} verified={verified} self_authored={self_authored}",
        f"last_verifier={last_verdict}",
        f"drives: {' | '.join(drive_bits)}",
        f"urgency={drives.urgency():.3f} active={str(drives.active).lower()}",
        f"tasks_discovered={discovered_tasks} families_seen={','.join(discovered_families) or 'none'}",
        f"memories={memories_summary}",
    ]
    if self_file_note:
        lines.append(f"self_file={self_file_note}")
    lines.append("[END STATE]")
    return "\n".join(lines)
