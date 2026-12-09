"""Loaders for real data files.

Every loader returns the canonical long format, one row per (bar, contract):

    timestamp   tz-aware UTC, bar END time (when the close was observed)
    bar_start   tz-aware UTC, bar start time (when the open was observed)
    contract    e.g. GOLD25FEB, GCG25, USDINR
    expiry      naive date (NaT for spot)
    open, high, low, close, volume

Bar-start vs bar-end matters: Zerodha/Dhan stamp intraday candles with their OPEN
time. Treating that stamp as the time of the close leaks up to one bar of the
future into every signal, so `timestamp_convention` is mandatory.

Column layouts of broker exports change; the presets below are my best reading
of them and are tagged verify. Pass `columns=` to override any mapping.
"""
from __future__ import annotations

import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import calendars as cal

PRESETS = {
    # Kite historical candles: date,open,high,low,close,volume[,oi]  # verify
    "zerodha": {"timestamp": "date", "open": "open", "high": "high", "low": "low",
                "close": "close", "volume": "volume"},
    # Dhan historical data export: epoch seconds or datetime in `timestamp`  # verify
    "dhan": {"timestamp": "timestamp", "open": "open", "high": "high", "low": "low",
             "close": "close", "volume": "volume"},
    # MCX bhavcopy (daily, all contracts in one file)  # verify
    "bhavcopy": {"timestamp": "Date", "contract_symbol": "Symbol", "expiry": "Expiry Date",
                 "instrument": "Instrument Name", "open": "Open", "high": "High",
                 "low": "Low", "close": "Close", "volume": "Volume"},
    "generic": {"timestamp": "timestamp", "open": "open", "high": "high", "low": "low",
                "close": "close", "volume": "volume", "contract": "contract", "expiry": "expiry"},
}

_MCX_CODE = re.compile(r"(?P<root>[A-Z]+?)(?P<yy>\d{2})(?P<mon>JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)")
_CME_CODE = re.compile(r"(?P<root>[A-Z]+?)(?P<m>[FGHJKMNQUVXZ])(?P<yy>\d{2})")


def parse_contract_from_name(name: str, exchange: str, expiry_day: int = 5) -> tuple[str, pd.Timestamp]:
    stem = Path(name).stem.upper()
    if exchange == "mcx":
        m = _MCX_CODE.search(stem)
        if not m:
            raise ValueError(f"cannot parse MCX contract from {name!r}")
        y, mon = 2000 + int(m["yy"]), cal.MONTH_ABBR.index(m["mon"]) + 1
        return cal.mcx_contract_code(m["root"], y, mon), pd.Timestamp(cal.mcx_expiry(y, mon, expiry_day))
    m = _CME_CODE.search(stem)
    if not m:
        raise ValueError(f"cannot parse CME contract from {name!r}")
    y, mon = 2000 + int(m["yy"]), cal.CME_MONTH_CODES.index(m["m"]) + 1
    return cal.comex_contract_code(m["root"], y, mon), pd.Timestamp(cal.comex_last_trade_day(y, mon))


def _parse_timestamps(s: pd.Series, tz: str) -> pd.DatetimeIndex:
    if np.issubdtype(s.dtype, np.number):
        return pd.DatetimeIndex(pd.to_datetime(s, unit="s", utc=True))
    ts = pd.to_datetime(s, utc=False, format="mixed")
    ts = pd.DatetimeIndex(ts)
    if ts.tz is None:
        ts = ts.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
    return ts.tz_convert("UTC")


def to_canonical(raw: pd.DataFrame, columns: dict, tz: str, convention: str, bar_minutes: int,
                 contract: str | None = None, expiry=None) -> pd.DataFrame:
    if convention not in ("start", "end"):
        raise ValueError("timestamp_convention must be 'start' or 'end'")
    ts = _parse_timestamps(raw[columns["timestamp"]], tz)
    bar = pd.Timedelta(minutes=bar_minutes)
    out = pd.DataFrame({
        "timestamp": ts + bar if convention == "start" else ts,
        "bar_start": ts if convention == "start" else ts - bar,
    })
    for c in ("open", "high", "low", "close", "volume"):
        col = columns.get(c)
        out[c] = pd.to_numeric(raw[col], errors="coerce").values if col in raw else np.nan
    if out["open"].isna().all():
        out["open"] = out["close"]
    out["contract"] = raw[columns["contract"]].values if columns.get("contract") in raw else contract
    if columns.get("expiry") in raw:
        out["expiry"] = pd.to_datetime(raw[columns["expiry"]]).values
    else:
        out["expiry"] = expiry
    out = out.dropna(subset=["timestamp", "close"])
    return out.sort_values(["contract", "timestamp"]).reset_index(drop=True)


def load_leg(spec: dict, exchange: str, expiry_day: int = 5) -> pd.DataFrame:
    """Load one leg from a file or glob described by a `data.files.<leg>` config block."""
    fmt = spec.get("format", "generic")
    columns = {**PRESETS[fmt], **spec.get("columns", {})}
    paths = sorted(glob.glob(spec["path"]))
    if not paths:
        raise FileNotFoundError(f"no files match {spec['path']}")
    frames = []
    for p in paths:
        raw = pd.read_csv(p)
        if fmt == "bhavcopy":
            frames.append(_bhavcopy(raw, columns, spec))
            continue
        contract = expiry = None
        if columns.get("contract") not in raw:
            if exchange == "usdinr":
                contract, expiry = "USDINR", pd.NaT
            else:
                contract, expiry = parse_contract_from_name(p, exchange, expiry_day)
        frames.append(to_canonical(raw, columns, spec.get("tz", cal.IST),
                                   spec.get("timestamp_convention", "end"),
                                   int(spec.get("bar_minutes", 15)), contract, expiry))
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates(["contract", "timestamp"], keep="last").reset_index(drop=True)


def _bhavcopy(raw: pd.DataFrame, columns: dict, spec: dict) -> pd.DataFrame:
    """Daily bhavcopy rows are stamped at that day's session close (IST, DST-aware),
    so they only align with COMEX prices observed at that same time."""
    root = spec.get("root", "GOLD")
    d = raw[raw[columns["contract_symbol"]].astype(str).str.strip() == root].copy()
    if columns.get("instrument") in d:
        d = d[d[columns["instrument"]].astype(str).str.contains("FUT")]
    dates = pd.to_datetime(d[columns["timestamp"]], format="mixed")
    sess = spec.get("session", {"open": "09:00", "close_us_dst": "23:30", "close_us_std": "23:55"})
    closes = [cal.mcx_session_bounds(x, sess)[1] for x in dates]
    opens = [cal.mcx_session_bounds(x, sess)[0] for x in dates]
    exp = pd.to_datetime(d[columns["expiry"]], format="mixed")
    out = pd.DataFrame({
        "timestamp": pd.DatetimeIndex(closes).tz_convert("UTC"),
        "bar_start": pd.DatetimeIndex(opens).tz_convert("UTC"),
        "contract": [cal.mcx_contract_code(root, e.year, e.month) for e in exp],
        "expiry": exp.dt.normalize().values,
    })
    for c in ("open", "high", "low", "close", "volume"):
        out[c] = pd.to_numeric(d[columns[c]], errors="coerce").values
    return out.dropna(subset=["close"])
