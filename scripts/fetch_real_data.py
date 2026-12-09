"""Download the real data used by configs/real_*.yaml into data/real/ (gitignored).

Sources (public, no login):
  * Dukascopy historical datafeed: XAUUSD hourly BID candles (spot gold, USD/oz).
    Hourly candles are stamped with their START time in UTC; files are
    LZMA-compressed records of (seconds offset, open, close, low, high, volume).
    Dukascopy carries no USD/INR.
  * Yahoo Finance: GOLDBEES.NS (Nippon India ETF Gold BeES, NSE), daily since
    2007 and hourly for the last ~730 days; INR=X (USD/INR), hourly (~2024-02
    onwards) and daily. Yahoo's DAILY FX bar is not stamped at the NSE close,
    so the daily dataset has an FX timing mismatch (quantified in the report).

MCX GOLD futures data is NOT freely downloadable (mcxindia.com and nseindia.com
block automated clients). GOLDBEES is used as the domestic gold price proxy; to run
on real MCX data, export candles from your broker and use the mcx loaders.

Usage:  python scripts/fetch_real_data.py --start 2015-01 --end 2026-12
"""
from __future__ import annotations

import argparse
import lzma
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "real"
DUKA = "https://datafeed.dukascopy.com/datafeed/{sym}/{y}/{m:02d}/BID_candles_hour_1.bi5"
POINT = {"XAUUSD": 1000.0}     # price = int / 1000 (checked: Jul 2024 ~ $2,325-2,445)


def clean_outliers(df: pd.DataFrame, thresh: float, name: str) -> pd.DataFrame:
    """Drop isolated bad prints: a close more than `thresh` (log) away from the
    median of its 5-bar neighbourhood (e.g. GOLDBEES 2019-12-19 printed 0.34 between
    two ~33 closes). Every dropped row is printed. This is data hygiene on the
    stored file, applied identically to the whole history."""
    import numpy as np
    med = df["close"].rolling(5, center=True, min_periods=3).median()
    bad = (np.log(df["close"] / med).abs() > thresh)
    for _, r in df[bad].iterrows():
        print(f"  [clean] {name}: dropped {r['timestamp']} close={r['close']:.4f}")
    return df[~bad]


PAUSE = 12.0          # seconds between Dukascopy requests (bursts trigger long 429 lockouts)


def _get(url: str, tries: int = 10) -> bytes:
    wait = 60.0
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-backtester/0.1"})
            return urllib.request.urlopen(req, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b""
            if e.code in (429, 503) and k < tries - 1:
                time.sleep(wait)
                wait = min(wait * 1.5, 300)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if k == tries - 1:
                raise
            time.sleep(wait)
    return b""


def dukascopy_month(sym: str, year: int, month: int, cache: Path) -> pd.DataFrame:
    f = cache / f"{sym}_{year}_{month:02d}.parquet.csv"
    if f.exists():
        return pd.read_csv(f, parse_dates=["bar_start"])
    raw = _get(DUKA.format(sym=sym, y=year, m=month - 1))   # Dukascopy months are 0-based
    rows = []
    if raw:
        data = lzma.decompress(raw)
        base = pd.Timestamp(year=year, month=month, day=1, tz="UTC")
        for i in range(0, len(data), 24):
            t, o, c, lo, hi, v = struct.unpack(">5if", data[i:i + 24])
            rows.append((base + pd.Timedelta(seconds=t), o, hi, lo, c, v))
    df = pd.DataFrame(rows, columns=["bar_start", "open", "high", "low", "close", "volume"])
    for col in ("open", "high", "low", "close"):
        df[col] = df[col] / POINT[sym]
    df = df[df["volume"] > 0]                                   # flat filler candles = market closed
    df.to_csv(f, index=False)
    time.sleep(PAUSE)                                           # stay under the free feed's rate limit
    return df


def fetch_dukascopy(sym: str, start: str, end: str) -> Path:
    cache = OUT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    months = pd.period_range(start, end, freq="M")[::-1]     # newest first
    parts = []
    for p in months:
        if p.to_timestamp() > pd.Timestamp.now():
            break
        d = dukascopy_month(sym, p.year, p.month, cache)
        parts.append(d)
        print(f"  {sym} {p}: {len(d)} bars", flush=True)
    df = pd.concat(parts, ignore_index=True).drop_duplicates("bar_start").sort_values("bar_start")
    df["timestamp"] = (pd.to_datetime(df["bar_start"], utc=True) + pd.Timedelta(hours=1)).dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
    df["contract"] = sym
    df = clean_outliers(df.reset_index(drop=True), 0.10, sym)
    out = OUT / f"{sym.lower()}_1h.csv"
    df[["timestamp", "open", "high", "low", "close", "volume", "contract"]].to_csv(out, index=False)
    return out


def fetch_goldbees() -> list[Path]:
    import yfinance as yf
    paths = []
    d = yf.Ticker("GOLDBEES.NS").history(period="max", interval="1d", auto_adjust=False)
    if len(d):
        # NSE official close = VWAP of 15:00-15:30, observed at 15:30 IST
        ts = d.index.tz_convert("Asia/Kolkata").normalize() + pd.Timedelta(hours=15, minutes=30)
        df = pd.DataFrame({"timestamp": ts.strftime("%Y-%m-%d %H:%M:%S%z"), "open": d["Open"].values,
                           "high": d["High"].values, "low": d["Low"].values, "close": d["Close"].values,
                           "volume": d["Volume"].values, "contract": "GOLDBEES"})
        df = clean_outliers(df, 0.25, "GOLDBEES 1d")
        p = OUT / "goldbees_1d.csv"
        df.to_csv(p, index=False)
        paths.append(p)
        print(f"  GOLDBEES daily: {len(df)} bars {df['timestamp'].iloc[0]} .. {df['timestamp'].iloc[-1]}")
    h = yf.Ticker("GOLDBEES.NS").history(period="730d", interval="1h", auto_adjust=False)
    if len(h):
        # Yahoo stamps hourly candles with their START time (09:15, 10:15, ...)
        df = pd.DataFrame({"timestamp": h.index.tz_convert("Asia/Kolkata").strftime("%Y-%m-%d %H:%M:%S%z"),
                           "open": h["Open"].values, "high": h["High"].values, "low": h["Low"].values,
                           "close": h["Close"].values, "volume": h["Volume"].values, "contract": "GOLDBEES"})
        df = clean_outliers(df, 0.25, "GOLDBEES 1h")
        p = OUT / "goldbees_1h.csv"
        df.to_csv(p, index=False)
        paths.append(p)
        print(f"  GOLDBEES hourly: {len(df)} bars {df['timestamp'].iloc[0]} .. {df['timestamp'].iloc[-1]}")
    return paths


def fetch_gld() -> Path | None:
    """SPDR Gold Shares (GLD): physically backed spot gold, daily close at 16:00 ET.
    Used as the international leg of the long daily run (no futures rolls)."""
    import yfinance as yf
    d = yf.Ticker("GLD").history(period="max", interval="1d", auto_adjust=False)
    if not len(d):
        return None
    ts = d.index.tz_convert("America/New_York").normalize() + pd.Timedelta(hours=16)
    df = pd.DataFrame({"timestamp": ts.tz_convert("UTC").strftime("%Y-%m-%d %H:%M:%S+00:00"),
                       "open": d["Open"].values, "high": d["High"].values, "low": d["Low"].values,
                       "close": d["Close"].values, "volume": d["Volume"].values, "contract": "GLD"})
    df = clean_outliers(df.reset_index(drop=True), 0.10, "GLD 1d")
    p = OUT / "gld_1d.csv"
    df.to_csv(p, index=False)
    print(f"  GLD daily: {len(df)} bars {df['timestamp'].iloc[0]} .. {df['timestamp'].iloc[-1]}")
    return p


def fetch_usdinr() -> list[Path]:
    import yfinance as yf
    paths = []
    for itv, per, name in (("1h", "730d", "usdinr_1h.csv"), ("1d", "max", "usdinr_1d.csv")):
        d = yf.Ticker("INR=X").history(period=per, interval=itv)
        if not len(d):
            continue
        idx = d.index.tz_convert("UTC")
        if itv == "1h":
            ts = idx + pd.Timedelta(hours=1)           # bar start -> bar end
        else:
            ts = idx + pd.Timedelta(hours=23)          # daily bar: treat close as end of the UTC day
        df = pd.DataFrame({"timestamp": ts.strftime("%Y-%m-%d %H:%M:%S+00:00"), "open": d["Open"].values,
                           "high": d["High"].values, "low": d["Low"].values, "close": d["Close"].values,
                           "volume": d["Volume"].values, "contract": "USDINR"})
        df = df[(df["close"] > 30) & (df["close"] < 200)].reset_index(drop=True)
        df = clean_outliers(df, 0.03, f"USDINR {itv}")
        p = OUT / name
        df.to_csv(p, index=False)
        paths.append(p)
        print(f"  USDINR {itv}: {len(df)} bars {df['timestamp'].iloc[0]} .. {df['timestamp'].iloc[-1]}")
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-01")
    ap.add_argument("--end", default=pd.Timestamp.now().strftime("%Y-%m"))
    ap.add_argument("--skip-yahoo", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.skip_yahoo:
        fetch_goldbees()
        fetch_usdinr()
        fetch_gld()
    print(fetch_dukascopy("XAUUSD", a.start, a.end))
    return 0


if __name__ == "__main__":
    sys.exit(main())
