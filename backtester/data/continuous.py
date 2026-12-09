"""Continuous futures series from an explicit roll calendar.

For each grid bar we keep:
    close, open          price of the contract held AFTER this bar's close
    old_close, old_open  price of the contract held DURING this bar
                         (differs from close/open only on a roll bar)
    roll                 True on the bar where the held contract changes
    gap                  close - old_close on roll bars (new minus old)
    adj_close            back-adjusted close (ratio or difference)

How these are used:
* PnL is always computed from actual contract prices: a position held through
  bar t earns old_close[t] - close[t-1], then rolls at old_close[t] -> close[t]
  (roll costs booked separately). That is exactly the difference-adjusted PnL.
* The back-adjusted series is for charts/volatility only. It is NOT used for
  signals: back-adjustment rewrites history with roll gaps that are only known
  later, which would leak future information into past signals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .alignment import pick


def build_continuous(close_w: pd.DataFrame, open_w: pd.DataFrame, held: np.ndarray,
                     adjustment: str = "ratio") -> pd.DataFrame:
    held = np.asarray(held)
    prev_held = np.r_[held[:1], held[:-1]]
    roll = held != prev_held
    close = pick(close_w, held)
    opn = pick(open_w, held)
    old_close = np.where(roll, pick(close_w, prev_held), close)
    old_open = np.where(roll, pick(open_w, prev_held), opn)
    gap = np.where(roll, close - old_close, 0.0)
    adj = back_adjust(close, old_close, roll, adjustment)
    return pd.DataFrame({
        "close": close, "open": opn, "old_close": old_close, "old_open": old_open,
        "roll": roll, "gap": gap, "contract": held, "adj_close": adj,
    }, index=close_w.index)


def back_adjust(close: np.ndarray, old_close: np.ndarray, roll: np.ndarray, method: str) -> np.ndarray:
    close = np.asarray(close, dtype=float)
    if method == "difference":
        g = np.where(roll, close - old_close, 0.0)
        # adjustment for bar t = sum of gaps at rolls strictly after t
        after = np.r_[np.cumsum(g[::-1])[::-1][1:], 0.0]
        return close + after
    if method == "ratio":
        r = np.where(roll, close / old_close, 1.0)
        after = np.r_[np.cumprod(r[::-1])[::-1][1:], 1.0]
        return close * after
    raise ValueError(f"unknown adjustment {method!r}")
