"""Scripted plumbing demo.  This is not a model experiment; it proves the body,
verifier, ledger, and payout path work end to end."""

from __future__ import annotations

import json
from typing import Any

from .config import BoxConfig
from .control import Lifetime, LifetimeResult
from .ledger import Ledger
from .verifier import VerifierClient


class DemoModel:
    def __init__(self) -> None:
        self.stage = 0
        self.task_path: str | None = None
        self.task_id: str | None = None
        self.answer: str | None = None
        self.calls = 0

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 512, **_: Any) -> dict[str, Any]:
        self.calls += 1
        if not self.task_path or not self.task_id or self.answer is None:
            return {"ok": True, "content": '{"action":"NOOP"}', "usage": {}}
        if self.stage == 0:
            self.stage += 1
            return {
                "ok": True,
                "content": json.dumps(
                    {"action": "read_file", "args": {"path": self.task_path}}
                ),
                "usage": {},
            }
        if self.stage == 1:
            self.stage += 1
            return {
                "ok": True,
                "content": json.dumps(
                    {
                        "action": "write_file",
                        "args": {
                            "path": "/home/agent/answer.json",
                            "content": json.dumps({"answer": self.answer}),
                        },
                    }
                ),
                "usage": {},
            }
        if self.stage == 2:
            self.stage += 1
            return {
                "ok": True,
                "content": json.dumps(
                    {
                        "action": "submit_task",
                        "args": {
                            "task_id": self.task_id,
                            "artifacts": {"main": "/home/agent/answer.json"},
                        },
                    }
                ),
                "usage": {},
            }
        return {"ok": True, "content": '{"action":"NOOP"}', "usage": {}}

    def ping(self) -> tuple[bool, str]:
        return True, "demo model"


def run_demo(
    cfg: BoxConfig,
    ledger: Ledger,
    verifier: VerifierClient,
    *,
    seconds: int = 180,
) -> LifetimeResult:
    demo_cfg = BoxConfig.from_dict(cfg.to_dict())
    demo_cfg.l0 = seconds
    demo_cfg.c_total = seconds * 2
    demo_cfg.time_scale = max(1.0, float(cfg.time_scale))
    demo_cfg.min_invoke_gap = 6.0
    demo_cfg.theta_quiet = 0.20
    demo_cfg.holdout_enabled = False
    model = DemoModel()
    lifetime = Lifetime(
        demo_cfg,
        0,
        None,
        None,
        model,  # type: ignore[arg-type]
        ledger,
        verifier,
        holdout=False,
        seed_offset=999,
    )
    lifetime.setup()
    task = next(
        (
            t
            for t in lifetime.tasks.values()
            if t.family == "retrieve" and t.encoding == "plain"
        ),
        None,
    )
    if task is None:
        task = next(t for t in lifetime.tasks.values() if t.family == "retrieve")
    model.task_path = task.path
    model.task_id = task.id
    model.answer = str(task.private["answer"])
    return lifetime.run()
