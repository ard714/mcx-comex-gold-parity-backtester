"""Dated import-duty table (BCD + AIDC) and the CBIC tariff-value proxy.

The duty is read from config, never hard-coded. Each row switches the rate on at
its effective date (00:00 IST), or at its announcement time when
`use_announcement_time` is on, because the market reprices when the Budget speech
is read, not when the notification takes effect.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .calendars import IST


@dataclass
class DutyRow:
    switch_time: pd.Timestamp     # tz-aware IST
    effective: pd.Timestamp
    total: float
    bcd: float | None
    aidc: float | None
    verify: bool
    label: str


class DutyTable:
    def __init__(self, rows: list[DutyRow]):
        if not rows:
            raise ValueError("duty table is empty")
        self.rows = sorted(rows, key=lambda r: r.switch_time)
        self._times = np.array([r.switch_time.value for r in self.rows], dtype=np.int64)
        self._rates = np.array([r.total for r in self.rows], dtype=float)

    @classmethod
    def from_config(cls, duty_cfg: dict, scenario: str | None = None) -> "DutyTable":
        use_ann = duty_cfg.get("use_announcement_time", True)
        rows: dict[pd.Timestamp, DutyRow] = {}
        for r in duty_cfg["table"]:
            eff = pd.Timestamp(str(r["date"])).tz_localize(IST)
            ann = r.get("announced")
            switch = pd.Timestamp(ann).tz_localize(IST) if (ann and use_ann) else eff
            bcd, aidc = float(r.get("bcd", 0.0)), float(r.get("aidc", 0.0))
            total = float(r["total"]) if "total" in r else round(bcd + aidc, 10)
            rows[eff] = DutyRow(switch, eff, total, bcd, aidc, bool(r.get("verify", False)),
                                f"{eff.date()} {total:.1%} (BCD {bcd:.1%} + AIDC {aidc:.1%})")
        scenario = scenario or duty_cfg.get("scenario", "mfn")
        if scenario and scenario != "mfn":
            for r in duty_cfg.get("scenarios", {}).get(scenario, []):
                eff = pd.Timestamp(str(r["date"])).tz_localize(IST)
                base = rows.get(eff)
                switch = base.switch_time if base else eff
                rows[eff] = DutyRow(switch, eff, float(r["total"]), None, None, True,
                                    f"{eff.date()} {float(r['total']):.1%} ({scenario})")
        return cls(list(rows.values()))

    def rate_at(self, index: pd.DatetimeIndex) -> np.ndarray:
        t = index.tz_convert("UTC").asi8
        pos = np.searchsorted(self._times, t, side="right") - 1
        if (pos < 0).any():
            raise ValueError(f"duty table starts after the data: first row {self.rows[0].switch_time}")
        return self._rates[pos]

    def changes_between(self, start, end) -> list[DutyRow]:
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        return [r for r in self.rows if s < r.switch_time <= e]


def tariff_value_proxy(index: pd.DatetimeIndex, comex_usd_oz: np.ndarray, usdinr: np.ndarray,
                       fix_days=(1, 16)) -> tuple[np.ndarray, np.ndarray]:
    """Approximate the CBIC tariff value and customs exchange rate.

    CBIC notifies a tariff value (USD per 10 g) and a customs exchange rate
    roughly every fortnight, based on recent prices. The proxy holds the last
    observed COMEX price and USDINR fixed from each fix date (00:00 IST on
    `fix_days`) until the next one. Only past prices are used.
    Returns (tariff_usd_per_oz, customs_fx) aligned to `index`.
    """
    local = index.tz_convert(IST)
    day = local.day
    d = local.tz_localize(None).normalize()
    new_day = np.r_[True, d.values[1:] != d.values[:-1]]
    is_fix = new_day & np.isin(day, list(fix_days))
    tv = np.full(len(index), np.nan)
    fx = np.full(len(index), np.nan)
    last_tv, last_fx = comex_usd_oz[0], usdinr[0]
    for i in range(len(index)):
        if is_fix[i] and i > 0:
            # fix uses the last price known before the fix date
            last_tv, last_fx = comex_usd_oz[i - 1], usdinr[i - 1]
        tv[i], fx[i] = last_tv, last_fx
    return tv, fx


def load_tariff_value_csv(path: str, index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Real CBIC tariff values: CSV with date, usd_per_10g, customs_fx.
    Converted to USD per troy oz and forward-filled onto the index."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])          # local (IST) dates, naive
    df = df.sort_values("date")
    usd_oz = df["usd_per_10g"].values * 31.1035 / 10.0
    pos = np.searchsorted(df["date"].values.astype("datetime64[ns]"),
                          index.tz_convert(IST).tz_localize(None).values.astype("datetime64[ns]"),
                          side="right") - 1
    if (pos < 0).any():
        raise ValueError("tariff value file starts after the data")
    return usd_oz[pos], df["customs_fx"].values[pos]
