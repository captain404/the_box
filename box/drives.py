"""The drive bus.

h_i(t+dt) = clamp(h_i + r_i(1-h_i)dt - sum_a s_ia dt, 0, 1)
u = max_i w_i h_i

The host updates this.  The guest only sees the resulting state block.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import BoxConfig, DriveConfig
from .util import clamp


@dataclass
class Drive:
    name: str
    cfg: DriveConfig
    h: float = 0.0
    pending_satiation: float = 0.0
    stimulus: float = 0.0

    def __post_init__(self) -> None:
        self.h = clamp(self.cfg.initial, 0.0, 1.0)

    def update(self, dt: float) -> None:
        if dt <= 0:
            return
        sat_rate = 0.0
        if self.pending_satiation > 0:
            sat_rate = min(5.0, self.pending_satiation / dt)
            self.pending_satiation = 0.0
        rise = max(0.0, self.cfg.rise)
        stimulus = max(0.0, self.stimulus) * max(0.0, self.cfg.stimulus_gain)
        decay = max(0.0, self.cfg.baseline_satiation)
        self.h = clamp(
            self.h + (rise + stimulus) * (1.0 - self.h) * dt - (sat_rate + decay) * dt,
            0.0,
            1.0,
        )

    def satisfy(self, amount: float) -> None:
        if amount <= 0:
            return
        self.pending_satiation = clamp(self.pending_satiation + amount, 0.0, 1.0)

    def spike(self, amount: float) -> None:
        self.h = clamp(self.h + amount, 0.0, 1.0)


@dataclass
class DriveBus:
    cfg: BoxConfig
    drives: dict[str, Drive] = field(default_factory=dict)
    active: bool = False
    last_invoke: float = -1e9
    novelty_open: bool = False
    first_invocation_done: bool = False
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.drives = {
            name: Drive(name=name, cfg=drive_cfg)
            for name, drive_cfg in self.cfg.drives.items()
        }

    # ------------------------------------------------------------------
    def update(self, dt: float, sensors: dict[str, float] | None = None) -> None:
        sensors = sensors or {}
        for name, drive in self.drives.items():
            drive.stimulus = max(0.0, sensors.get(name, 0.0))
            drive.update(dt)
        self.history.append(
            {
                "t": None,
                "u": round(self.urgency(), 4),
                "h": {name: round(d.h, 4) for name, d in self.drives.items()},
            }
        )
        if len(self.history) > 4000:
            self.history = self.history[-2000:]

    def urgency(self) -> float:
        return max(
            (drive.cfg.weight * drive.h for drive in self.drives.values()), default=0.0
        )

    def theta_lo(self) -> float:
        return min((d.cfg.theta_lo for d in self.drives.values()), default=0.30)

    def theta_hi(self) -> float:
        return max((d.cfg.theta_hi for d in self.drives.values()), default=0.60)

    def any_above_hi(self) -> bool:
        return any(d.h > d.cfg.theta_hi for d in self.drives.values())

    # ------------------------------------------------------------------
    def satiate(self, name: str, amount: float) -> None:
        if name in self.drives:
            self.drives[name].satisfy(amount)

    def spike(self, name: str, amount: float) -> None:
        if name in self.drives:
            self.drives[name].spike(amount)

    def notify_novelty(self) -> None:
        if self.first_invocation_done:
            self.novelty_open = True

    def should_invoke(self, elapsed: float) -> bool:
        u = self.urgency()
        if elapsed - self.last_invoke < self.cfg.min_invoke_gap:
            return False
        if self.active:
            if u < self.theta_lo() and not self.any_above_hi():
                self.active = False
                return False
            return True
        if self.novelty_open or u > self.cfg.theta_quiet or self.any_above_hi():
            self.active = True
            self.novelty_open = False
            return True
        return False

    def record_invocation(self, elapsed: float) -> None:
        self.last_invoke = elapsed
        self.first_invocation_done = True

    # ------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        return {
            "urgency": round(self.urgency(), 4),
            "active": self.active,
            "drives": {
                name: {
                    "h": round(drive.h, 4),
                    "weight": drive.cfg.weight,
                    "theta_hi": drive.cfg.theta_hi,
                    "theta_lo": drive.cfg.theta_lo,
                }
                for name, drive in self.drives.items()
            },
        }
