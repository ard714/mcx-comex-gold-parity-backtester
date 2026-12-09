"""Model A: rolling z-score of the landed-parity basis.

z_t = (basis_t - mean(basis_{t-L..t-1})) / std(basis_{t-L..t-1})

The window excludes the current bar, so a sudden dislocation (e.g. a duty change
not yet in the fair value) shows up at full size instead of being half-absorbed
into its own mean.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .base import SignalModel, SignalRules, quick_sim


def rolling_z(x: pd.Series, lookback: int, min_std: float = 1e-5) -> pd.DataFrame:
    past = x.shift(1)
    mu = past.rolling(lookback, min_periods=lookback).mean()
    sd = past.rolling(lookback, min_periods=lookback).std().clip(lower=min_std)
    return pd.DataFrame({"z": (x - mu) / sd, "roll_mean": mu, "roll_std": sd}, index=x.index)


class ZScoreModel(SignalModel):
    name = "A"

    def __init__(self, cfg: dict, rules: SignalRules, basis_col: str = "basis"):
        super().__init__(cfg, rules)
        self.lookback = int(cfg.get("lookback", 290))
        self.basis_col = basis_col

    def fit(self, train: pd.DataFrame) -> "ZScoreModel":
        self.fitted_params = {"lookback": self.lookback, "z_in": self.rules.z_in}
        if not self.cfg.get("optimize", False):
            return self
        grid = self.cfg["grid"]
        b = train[self.basis_col]
        bpy = _bars_per_year(train.index)
        best = None
        for lb, zin in itertools.product(grid["lookback"], grid["z_in"]):
            if zin >= self.rules.z_stop:
                continue
            z = rolling_z(b, int(lb))["z"].to_numpy()
            s = quick_sim(z, b.to_numpy(), self.rules.with_(z_in=float(zin)),
                          float(self.cfg.get("quick_sim_cost_bps", 3.0)), bars_per_year=bpy)
            if best is None or s > best[0]:
                best = (s, int(lb), float(zin))
        _, self.lookback, zin = best
        self.rules = self.rules.with_(z_in=zin)
        self.fitted_params = {"lookback": self.lookback, "z_in": zin, "in_sample_sharpe": best[0]}
        return self

    def score(self, data: pd.DataFrame) -> pd.DataFrame:
        out = rolling_z(data[self.basis_col], self.lookback)
        out["basis"] = data[self.basis_col]
        out["z_in"] = self.rules.z_in
        out["z_out"] = self.rules.z_out
        out["z_stop"] = self.rules.z_stop
        return out


def _bars_per_year(index: pd.DatetimeIndex) -> float:
    days = max((index[-1] - index[0]).days, 1)
    return len(index) / days * 365.25
