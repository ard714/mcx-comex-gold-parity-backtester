"""Put MCX, COMEX and USDINR on one snapshot grid.

Rules:
* The grid is a set of IST snapshot times inside the MCX session (bars mode), or
  one fixed IST time per day (daily_snapshot mode).
* The value of a leg at grid time t is the last close observed at or before t
  (as-of join, backward). Never anything after t.
* A value older than the leg's `max_staleness` is treated as missing. Bars where
  any leg is missing are dropped and counted by reason. Nothing is forward-filled
  beyond the staleness limit.
* The execution "open" for bar t is the open of the first native bar that starts
  in [t_prev, t), i.e. the first price after the previous decision. If there is
  none, the close at t is used.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import calendars as cal

log = logging.getLogger(__name__)


def build_grid(start, end, align_cfg: dict, holidays=frozenset()) -> pd.DatetimeIndex:
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D")
    days = [d for d in days if cal.is_business_day(d, holidays)]
    stamps = []
    if align_cfg["mode"] == "daily_snapshot":
        for d in days:
            stamps.append(pd.Timestamp(f"{d.date()} {align_cfg['snapshot_time']}").tz_localize(cal.IST))
        return pd.DatetimeIndex(stamps)
    freq = pd.Timedelta(align_cfg["freq"])
    sess = align_cfg["mcx_session"]
    for d in days:
        o, c = cal.mcx_session_bounds(d, sess)
        stamps.append(pd.date_range(o + freq, c, freq=freq))
    return pd.DatetimeIndex(np.concatenate([s.values for s in stamps])).tz_localize("UTC").tz_convert(cal.IST)


def align_contracts(grid: pd.DatetimeIndex, df: pd.DataFrame, tolerance) -> tuple[pd.DataFrame, pd.DataFrame]:
    """As-of align every contract in a long frame onto the grid.
    Returns (close, exec_open) wide frames indexed by grid, one column per contract."""
    tol = pd.Timedelta(tolerance)
    g = pd.DataFrame({"t": grid.tz_convert("UTC")})
    prev = g["t"].shift(1)
    prev.iloc[0] = g["t"].iloc[0] - tol
    g["tp"] = prev
    closes, opens = {}, {}
    for c, d in df.groupby("contract", sort=False):
        d = d.sort_values("timestamp")
        m = pd.merge_asof(g[["t"]], d[["timestamp", "close"]].rename(columns={"timestamp": "obs"}),
                          left_on="t", right_on="obs", direction="backward", tolerance=tol)
        close = m["close"].to_numpy(dtype=float)
        ds = d.sort_values("bar_start")[["bar_start", "open"]]
        f = pd.merge_asof(g[["tp"]], ds, left_on="tp", right_on="bar_start", direction="forward")
        ok = (f["bar_start"] < g["t"]).to_numpy() & f["open"].notna().to_numpy()
        opn = np.where(ok, f["open"].to_numpy(dtype=float), close)
        closes[c], opens[c] = close, opn
    return pd.DataFrame(closes, index=grid), pd.DataFrame(opens, index=grid)


def pick(wide: pd.DataFrame, contracts: np.ndarray) -> np.ndarray:
    """wide[t, contracts[t]] for every row; NaN where the contract has no column."""
    cols = {c: i for i, c in enumerate(wide.columns)}
    idx = np.array([cols.get(c, -1) for c in contracts])
    vals = wide.to_numpy(dtype=float)
    out = np.full(len(contracts), np.nan)
    ok = idx >= 0
    out[ok] = vals[np.flatnonzero(ok), idx[ok]]
    return out


def drop_report(grid: pd.DatetimeIndex, reasons: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per dropped bar with the first failing reason, logged in summary."""
    dropped = np.zeros(len(grid), dtype=bool)
    why = np.full(len(grid), "", dtype=object)
    for name, bad in reasons.items():
        new = bad & ~dropped
        why[new] = name
        dropped |= bad
    rep = pd.DataFrame({"reason": why[dropped]}, index=grid[dropped])
    if len(rep):
        counts = rep["reason"].value_counts().to_dict()
        log.info("alignment dropped %d of %d bars: %s", len(rep), len(grid), counts)
    return rep
