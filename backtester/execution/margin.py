"""SPAN-like margin: a configurable % of notional per leg.

Real SPAN margins are portfolio-based and move with volatility; the two gold legs
sit on different exchanges (MCX, CME), so there is no cross-margin offset. A flat
% of notional per leg is therefore a fair first approximation, and conservative
for the spread.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MarginModel:
    cfg: dict

    def by_leg(self, mcx_notional: float, comex_notional_inr: float, fx_notional_inr: float) -> dict:
        return {
            "mcx": abs(mcx_notional) * self.cfg["mcx_pct"],
            "comex": abs(comex_notional_inr) * self.cfg["comex_pct"],
            "usdinr": abs(fx_notional_inr) * self.cfg["usdinr_pct"],
        }

    def cap(self, equity: float) -> float:
        return min(self.cfg["max_margin_inr"], self.cfg["max_margin_pct_of_equity"] * max(equity, 0.0))

    def fits(self, legs: dict, equity: float) -> bool:
        return sum(legs.values()) <= self.cap(equity)
