"""Trading calendars, contract expiries and roll schedules.

Everything here depends only on dates and config, never on prices, so a roll
schedule is known in advance and introduces no lookahead.

Holidays: pass exchange holiday lists where you have them. Without them the
calendars fall back to Mon-Fri, which is wrong on exchange holidays (an expiry
falling on a holiday moves to the previous business day).
"""
from __future__ import annotations

from datetime import date, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST = "Asia/Kolkata"
NY = ZoneInfo("America/New_York")
MONTH_ABBR = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
CME_MONTH_CODES = "FGHJKMNQUVXZ"


def _as_date(d) -> date:
    return pd.Timestamp(d).date()


def is_business_day(d, holidays=frozenset()) -> bool:
    d = _as_date(d)
    return d.weekday() < 5 and d not in holidays


def prev_business_day(d, holidays=frozenset(), inclusive: bool = True) -> date:
    d = _as_date(d)
    if not inclusive:
        d -= timedelta(days=1)
    while not is_business_day(d, holidays):
        d -= timedelta(days=1)
    return d


def add_business_days(d, n: int, holidays=frozenset()) -> date:
    """Move n business days from d (n may be negative). d itself need not be a business day."""
    d = _as_date(d)
    step = 1 if n >= 0 else -1
    remaining = abs(n)
    while remaining:
        d += timedelta(days=step)
        if is_business_day(d, holidays):
            remaining -= 1
    return d


def last_business_day_of_month(year: int, month: int, holidays=frozenset()) -> date:
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    return prev_business_day(nxt - timedelta(days=1), holidays)


# --------------------------------------------------------------------------- MCX
def mcx_expiry(year: int, month: int, day: int = 5, holidays=frozenset()) -> date:
    """MCX bullion expiry: `day` of the month, or the previous business day."""
    return prev_business_day(date(year, month, day), holidays)


def mcx_contract_code(root: str, year: int, month: int) -> str:
    return f"{root}{year % 100:02d}{MONTH_ABBR[month - 1]}"


# ------------------------------------------------------------------------- COMEX
def comex_first_notice_day(year: int, month: int, holidays=frozenset()) -> date:
    """GC/MGC first notice day: last business day of the month before the contract month."""
    py, pm = (year - 1, 12) if month == 1 else (year, month - 1)
    return last_business_day_of_month(py, pm, holidays)


def comex_last_trade_day(year: int, month: int, holidays=frozenset()) -> date:
    """GC last trading day: third-last business day of the contract month."""
    d = last_business_day_of_month(year, month, holidays)
    return add_business_days(d, -2, holidays)


def comex_contract_code(root: str, year: int, month: int) -> str:
    return f"{root}{CME_MONTH_CODES[month - 1]}{year % 100:02d}"


# ------------------------------------------------------------------------ USDINR
def usdinr_expiry(year: int, month: int, holidays=frozenset()) -> date:
    """NSE USDINR futures: two business days before the last business day of the month."""
    return add_business_days(last_business_day_of_month(year, month, holidays), -2, holidays)


# --------------------------------------------------------------------- schedules
def contract_months(start, end, months) -> list[tuple[int, int]]:
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    for y in range(s.year, e.year + 2):
        for m in sorted(months):
            out.append((y, m))
    return out


def mcx_roll_schedule(root: str, start, end, months, expiry_day: int, days_before: int,
                      holidays=frozenset()) -> pd.DataFrame:
    """One row per contract: the contract is held until `roll_date` (exclusive)."""
    rows = []
    for y, m in contract_months(start, end, months):
        exp = mcx_expiry(y, m, expiry_day, holidays)
        rows.append({
            "contract": mcx_contract_code(root, y, m),
            "expiry": pd.Timestamp(exp),
            "roll_date": pd.Timestamp(add_business_days(exp, -days_before, holidays)),
        })
    return _finish_schedule(rows, start)


def comex_roll_schedule(root: str, start, end, months, days_before_fnd: int,
                        holidays=frozenset()) -> pd.DataFrame:
    rows = []
    for y, m in contract_months(start, end, months):
        fnd = comex_first_notice_day(y, m, holidays)
        rows.append({
            "contract": comex_contract_code(root, y, m),
            "expiry": pd.Timestamp(comex_last_trade_day(y, m, holidays)),
            "first_notice": pd.Timestamp(fnd),
            "roll_date": pd.Timestamp(add_business_days(fnd, -days_before_fnd, holidays)),
        })
    return _finish_schedule(rows, start)


def _finish_schedule(rows, start) -> pd.DataFrame:
    df = pd.DataFrame(rows).sort_values("roll_date").reset_index(drop=True)
    # drop contracts already rolled out of before the start
    df = df[df["roll_date"] > pd.Timestamp(start).normalize()].reset_index(drop=True)
    return df


def held_contract(index: pd.DatetimeIndex, schedule: pd.DataFrame, tz: str = IST) -> np.ndarray:
    """Contract held at each timestamp: the first contract whose roll date is after
    the (local) trading date. The switch happens on the first bar of the roll date."""
    local_dates = index.tz_convert(tz).tz_localize(None).normalize()
    roll_dates = schedule["roll_date"].values.astype("datetime64[ns]")
    pos = np.searchsorted(roll_dates, local_dates.values.astype("datetime64[ns]"), side="right")
    if pos.max() >= len(schedule):
        raise ValueError("roll schedule does not extend to the end of the data")
    return schedule["contract"].values[pos]


def usdinr_roll_flags(index: pd.DatetimeIndex, tz: str = IST) -> np.ndarray:
    """True on the first bar of each USDINR roll date (one business day before expiry)."""
    local = index.tz_convert(tz)
    d = local.tz_localize(None).normalize()
    rolls = {pd.Timestamp(add_business_days(usdinr_expiry(y, m), -1))
             for y in range(d.min().year, d.max().year + 1) for m in range(1, 13)}
    is_roll_day = d.isin(list(rolls))
    first_of_day = np.r_[True, d.values[1:] != d.values[:-1]]
    return np.asarray(is_roll_day & first_of_day)


# ----------------------------------------------------------------------- sessions
def us_on_dst(d) -> bool:
    noon = pd.Timestamp(_as_date(d)).replace(hour=12).tz_localize(NY)
    return bool(noon.dst() and noon.dst().total_seconds() > 0)


def mcx_session_bounds(d, session_cfg: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    """MCX open/close (IST, tz-aware) for a date. The evening close tracks US DST."""
    d = _as_date(d)
    close = session_cfg["close_us_dst"] if us_on_dst(d) else session_cfg["close_us_std"]
    o = pd.Timestamp(f"{d} {session_cfg['open']}").tz_localize(IST)
    c = pd.Timestamp(f"{d} {close}").tz_localize(IST)
    return o, c
