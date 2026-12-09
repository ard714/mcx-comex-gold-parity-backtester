"""Common interface for signal models plus the shared entry/exit state machine.

A model has two methods:

    fit(train)  -> self      estimate parameters from the training window only
    score(data) -> DataFrame causal signal for every row of `data`

`score` must be causal: the row at time t may only depend on rows <= t. It
returns at least a column `z` (positive = MCX rich vs fair value) and may add

    hedge_oz_per_g   model hedge ratio (COMEX oz per MCX gram)
    regime_ok        bool, False blocks new entries (model C)
    z_in/z_out/z_stop  per-row thresholds when fitted in-sample (model A)

plus any diagnostics (alpha, beta, rolling mean, ...). The engine turns `z` into
positions with PositionStateMachine, so every model shares the same entry, exit,
stop and time-stop logic.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


@dataclass
class SignalRules:
    z_in: float = 2.0
    z_out: float = 0.25
    z_stop: float = 4.0
    max_hold_bars: int = 290
    cooldown_bars: int = 29

    @classmethod
    def from_config(cls, d: dict) -> "SignalRules":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def with_(self, **kw) -> "SignalRules":
        return replace(self, **kw)


class SignalModel:
    name = "base"

    def __init__(self, cfg: dict, rules: SignalRules):
        self.cfg = cfg
        self.rules = rules
        self.fitted_params: dict = {}

    def fit(self, train: pd.DataFrame) -> "SignalModel":
        return self

    def score(self, data: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


class PositionStateMachine:
    """dir = +1 long basis (long MCX / short COMEX), -1 short basis, 0 flat.

    Entry : z_in <= |z| < z_stop, entries allowed, regime ok, no cooldown.
            z > 0 (MCX rich) -> short basis.
    Exit  : z back inside z_out (take profit)       -> 'exit'
            |z| >= z_stop against the position       -> 'stop' (+ cooldown)
            held max_hold_bars                       -> 'time' (+ cooldown)
    NaN z while in a position holds the position (time stop still runs).
    """

    def __init__(self, rules: SignalRules):
        self.rules = rules
        self.dir = 0
        self.bars_held = 0
        self.cooldown = 0

    def force_flat(self, cooldown: int = 0) -> None:
        self.dir = 0
        self.bars_held = 0
        self.cooldown = max(self.cooldown, cooldown)

    def step(self, z: float, regime_ok: bool = True, entries_allowed: bool = True,
             z_in: float | None = None, z_out: float | None = None, z_stop: float | None = None):
        r = self.rules
        z_in = r.z_in if z_in is None else z_in
        z_out = r.z_out if z_out is None else z_out
        z_stop = r.z_stop if z_stop is None else z_stop
        if self.dir != 0:
            self.bars_held += 1
            d = self.dir
            if z == z:  # not NaN
                if d * z <= -z_stop:
                    self.force_flat(r.cooldown_bars)
                    return 0, "stop"
                if d * z >= -z_out:
                    self.force_flat()
                    return 0, "exit"
            if self.bars_held >= r.max_hold_bars:
                self.force_flat(r.cooldown_bars)
                return 0, "time"
            return d, None
        if self.cooldown > 0:
            self.cooldown -= 1
            return 0, None
        if entries_allowed and regime_ok and z == z and z_in <= abs(z) < z_stop:
            self.dir = -1 if z > 0 else 1
            self.bars_held = 0
            return self.dir, "entry"
        return 0, None


def quick_sim(z: np.ndarray, basis: np.ndarray, rules: SignalRules, cost_bps: float,
              regime_ok: np.ndarray | None = None, bars_per_year: float = 7000.0) -> float:
    """Fast in-sample objective: trades the log basis directly with the shared
    state machine, one-bar execution delay and a flat round-trip cost. Used only
    to choose parameters inside a training window; never to report results."""
    n = len(z)
    sm = PositionStateMachine(rules)
    dec = np.zeros(n)
    ok = np.ones(n, dtype=bool) if regime_ok is None else regime_ok
    for i in range(n):
        dec[i], _ = sm.step(z[i], bool(ok[i]))
    held = np.r_[0.0, dec[:-1]]                 # decided at t, held from t+1
    db = np.r_[0.0, np.diff(basis)]
    pnl = np.r_[0.0, held[:-1]] * db            # earns the move from t+1 to t+2
    pnl -= np.abs(np.diff(np.r_[0.0, held])) * cost_bps * 1e-4 / 2
    sd = pnl.std()
    return float(pnl.mean() / sd * np.sqrt(bars_per_year)) if sd > 0 else 0.0
