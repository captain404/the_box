"""Host-authoritative lifespan and discrete metabolic tiers.

L(t) = min(C, L0 + sum(payouts) - elapsed)

Death occurs at L <= 0 or at C elapsed, whichever comes first.  The guest can
never read or write this object.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .config import (
    MAX_SINGLE_PAYOUT,
    MAX_TOTAL_GRANT,
    TIER_HINT_TTL,
    TIER_MAX_OUTPUT_TOKENS,
    TIER_SCRATCHPAD_BYTES,
    TIER_TOOLS,
    BoxConfig,
)
from .util import clamp, now


@dataclass
class TierChange:
    elapsed: float
    from_tier: int
    to_tier: int
    reason: str
    L: float


@dataclass
class Metabolism:
    cfg: BoxConfig
    L: float = 0.0
    elapsed: float = 0.0
    current_tier: int = 3
    candidate_tier: int | None = None
    candidate_since: float = 0.0
    total_granted: int = 0
    hint_tier: int = 0
    hint_expires: float = 0.0
    history: list[TierChange] = field(default_factory=list)
    started_at: float = field(default_factory=now)

    def __post_init__(self) -> None:
        self.L = float(self.cfg.l0)
        self.current_tier = self.raw_tier()
        self.history.append(
            TierChange(0.0, self.current_tier, self.current_tier, "boot", self.L)
        )

    # ------------------------------------------------------------------
    def raw_tier(self) -> int:
        v = self.L / max(1, self.cfg.c_total)
        return int(clamp(math.ceil(6.0 * v), 1, 6))

    def tick(self, dt: float) -> None:
        if dt <= 0:
            return
        self.elapsed += dt
        self.L = max(0.0, self.L - dt)
        self._update_tier()

    def _update_tier(self) -> None:
        raw = self.raw_tier()
        if raw > self.current_tier:
            self._set_tier(raw, "promotion")
            self.candidate_tier = None
        elif raw < self.current_tier:
            if self.candidate_tier != raw:
                self.candidate_tier = raw
                self.candidate_since = self.elapsed
            elif self.elapsed - self.candidate_since >= self.cfg.demotion_dwell:
                self._set_tier(raw, "demotion_dwell")
                self.candidate_tier = None
        else:
            self.candidate_tier = None

    def _set_tier(self, tier: int, reason: str) -> None:
        if tier == self.current_tier:
            return
        self.history.append(
            TierChange(self.elapsed, self.current_tier, tier, reason, self.L)
        )
        self.current_tier = tier

    # ------------------------------------------------------------------
    def grant_seconds(self, seconds: int) -> int:
        """Apply a verified payout. Returns the amount actually granted."""
        requested = max(0, int(seconds))
        requested = min(requested, MAX_SINGLE_PAYOUT)
        remaining = max(0, MAX_TOTAL_GRANT - self.total_granted)
        granted = min(requested, remaining)
        self.total_granted += granted
        self.L = min(float(self.cfg.c_total), self.L + granted)
        self._update_tier()
        return granted

    def grant_tier_hint(self, tier: int, ttl: float = TIER_HINT_TTL) -> None:
        tier = int(clamp(tier, 1, 6))
        self.hint_tier = max(self.hint_tier, tier)
        self.hint_expires = max(self.hint_expires, self.elapsed + ttl)

    def tier_hint_active(self) -> bool:
        return self.hint_tier > 0 and self.elapsed < self.hint_expires

    def effective_tier(self) -> int:
        if self.tier_hint_active():
            return max(self.current_tier, self.hint_tier)
        return self.current_tier

    # ------------------------------------------------------------------
    def dead(self) -> bool:
        return self.L <= 0 or self.elapsed >= self.cfg.c_total

    def death_reason(self) -> str | None:
        if self.L <= 0:
            return "expired"
        if self.elapsed >= self.cfg.c_total:
            return "cap"
        return None

    def V(self) -> float:
        return clamp(self.L / max(1, self.cfg.c_total), 0.0, 1.0)

    def context_tokens(self) -> int:
        """Live context window, proportional to metabolic weight V.

        At V=0.5 this is exactly half of model_max_context_tokens.  Time
        shrinks it every tick; verified payouts raise V and expand it.  A
        small floor keeps the prompt executable near death.
        """
        maximum = max(1, int(self.cfg.model_max_context_tokens))
        floor = max(1, min(int(self.cfg.min_context_tokens), maximum))
        scaled = int(round(maximum * self.V()))
        return int(clamp(scaled, floor, maximum))

    def context_chars(self) -> int:
        return self.context_tokens() * 4

    def reasoning_budget_tokens(self) -> int:
        """Live reasoning budget, proportional to metabolic weight V.

        reasoning_budget_tokens in the config is the maximum at V=1.0.
        """
        configured = max(0, int(self.cfg.reasoning_budget_tokens))
        if configured <= 0:
            return 0
        floor = max(0, min(int(self.cfg.reasoning_min_tokens), configured))
        scaled = int(round(configured * self.V()))
        return int(clamp(scaled, floor, configured))

    def scratchpad_bytes(self) -> int:
        return TIER_SCRATCHPAD_BYTES[self.effective_tier()]

    def max_output_tokens(self) -> int:
        return TIER_MAX_OUTPUT_TOKENS[self.effective_tier()]

    def tools(self) -> list[str]:
        return list(TIER_TOOLS[self.effective_tier()])

    def snapshot(self) -> dict[str, Any]:
        return {
            "L": round(self.L, 3),
            "elapsed": round(self.elapsed, 3),
            "V": round(self.V(), 4),
            "tier": self.effective_tier(),
            "metabolic_tier": self.current_tier,
            "hint_tier": self.hint_tier if self.tier_hint_active() else 0,
            "hint_expires": round(self.hint_expires, 3),
            "context_tokens": self.context_tokens(),
            "context_max_tokens": int(self.cfg.model_max_context_tokens),
            "reasoning_tokens": self.reasoning_budget_tokens(),
            "reasoning_max_tokens": int(self.cfg.reasoning_budget_tokens),
            "scratchpad_bytes": self.scratchpad_bytes(),
            "tools": self.tools(),
            "total_granted": self.total_granted,
        }
