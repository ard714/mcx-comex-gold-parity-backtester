"""Risk controls applied by the engine at every bar close.

* Position limits: max lots per leg, max gross notional (checked at entry sizing).
* Daily loss limit: when the IST-day PnL breaches it, flatten and block entries
  for the rest of the day.
* Max-drawdown kill switch: flatten and stop trading for good.
* Policy event guard: flatten and block entries in a window around Budget days
  and duty changes.

On the guard and lookahead: a scheduled event (Budget day) is known in advance,
so flattening BEFORE it is legitimate. An unscheduled duty change (an ad-hoc
notification) is not, so for those the guard only acts from the announcement
onwards. Flattening ahead of an unscheduled change would be a lookahead bug
that flatters the backtest.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.calendars import IST


@dataclass
class PolicyEvent:
    time: pd.Timestamp
    name: str
    scheduled: bool


class PolicyGuard:
    def __init__(self, events: list[PolicyEvent], pre_days: float, post_days: float, enabled: bool = True):
        self.events = sorted(events, key=lambda e: e.time)
        self.pre = pd.Timedelta(days=pre_days)
        self.post = pd.Timedelta(days=post_days)
        self.enabled = enabled

    @classmethod
    def from_config(cls, guard_cfg: dict, duty_table=None, enabled: bool | None = None) -> "PolicyGuard":
        events = [PolicyEvent(pd.Timestamp(e["time"]).tz_localize(IST), e["name"], bool(e.get("scheduled", True)))
                  for e in guard_cfg.get("events", [])]
        if duty_table is not None and guard_cfg.get("auto_add_duty_changes", True):
            for r in duty_table.rows:
                # a duty change that coincides with a listed scheduled event is already covered
                if not any(abs(e.time - r.switch_time) < pd.Timedelta(days=1) for e in events):
                    events.append(PolicyEvent(r.switch_time, f"Duty change {r.label}", False))
        return cls(events, guard_cfg.get("pre_days", 2), guard_cfg.get("post_days", 3),
                   guard_cfg.get("enabled", True) if enabled is None else enabled)

    def windows(self) -> list[tuple[pd.Timestamp, pd.Timestamp, PolicyEvent]]:
        return [((e.time - self.pre) if e.scheduled else e.time, e.time + self.post, e) for e in self.events]

    def active(self, index: pd.DatetimeIndex) -> np.ndarray:
        out = np.zeros(len(index), dtype=bool)
        if not self.enabled:
            return out
        for a, b, _ in self.windows():
            out |= (index >= a) & (index <= b)
        return out


@dataclass
class RiskState:
    killed: bool = False
    day: object = None
    day_start_equity: float = 0.0
    day_blocked: bool = False
    peak: float = 0.0
    log: list = field(default_factory=list)


class RiskManager:
    def __init__(self, risk_cfg: dict, initial_equity: float):
        self.cfg = risk_cfg
        self.s = RiskState(day_start_equity=initial_equity, peak=initial_equity)

    def on_bar_close(self, ts: pd.Timestamp, day, equity: float, prev_equity: float,
                     guard_active: bool) -> tuple[bool, bool, str | None]:
        """Returns (force_flat, block_entries, reason)."""
        s = self.s
        if day != s.day:
            s.day, s.day_start_equity, s.day_blocked = day, prev_equity, False
        s.peak = max(s.peak, equity)
        dd = 1.0 - equity / s.peak if s.peak > 0 else 0.0
        if not s.killed and dd >= self.cfg["max_drawdown_pct"]:
            s.killed = True
            s.log.append((ts, "kill_switch", f"drawdown {dd:.1%}"))
        if s.killed:
            return True, True, "kill_switch"
        if not s.day_blocked and equity - s.day_start_equity <= -self.cfg["daily_loss_limit_inr"]:
            s.day_blocked = True
            s.log.append((ts, "daily_loss_limit", f"{equity - s.day_start_equity:,.0f}"))
            return True, True, "daily_loss_limit"
        if s.day_blocked:
            return False, True, "daily_loss_limit"
        if guard_active:
            return True, True, "policy_guard"
        return False, False, None

    def within_limits(self, mcx_lots: float, comex_lots: dict, fx_lots: float, gross_notional: float) -> str | None:
        c = self.cfg
        if abs(mcx_lots) > c["max_lots_mcx"]:
            return "max_lots_mcx"
        if any(abs(v) > c["max_lots_comex"] for v in comex_lots.values()):
            return "max_lots_comex"
        if abs(fx_lots) > c["max_lots_usdinr"]:
            return "max_lots_usdinr"
        if gross_notional > c["max_gross_notional_inr"]:
            return "max_gross_notional"
        return None
