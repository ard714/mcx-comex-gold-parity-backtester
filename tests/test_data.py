from datetime import date

import numpy as np
import pandas as pd
import pytest

from backtester.data import calendars as cal
from backtester.data.alignment import align_contracts, build_grid
from backtester.data.continuous import back_adjust, build_continuous
from backtester.data.loaders import parse_contract_from_name, to_canonical, PRESETS


# ------------------------------------------------------------------ roll calendar
def test_mcx_expiry_and_roll_dates():
    assert cal.mcx_expiry(2025, 2) == date(2025, 2, 5)            # Wednesday
    assert cal.mcx_expiry(2025, 10) == date(2025, 10, 3)          # 5th is a Sunday -> Friday
    assert cal.mcx_expiry(2024, 10, holidays={date(2024, 10, 4)}) == date(2024, 10, 3)  # 5th Sat, 4th holiday
    sched = cal.mcx_roll_schedule("GOLD", "2025-01-01", "2025-03-01", [2, 4, 6, 8, 10, 12], 5, 5)
    row = sched.set_index("contract").loc["GOLD25FEB"]
    assert row["expiry"] == pd.Timestamp("2025-02-05")
    assert row["roll_date"] == pd.Timestamp("2025-01-29")        # 5 business days earlier


def test_comex_fnd_ltd_and_roll_dates():
    assert cal.comex_first_notice_day(2025, 2) == date(2025, 1, 31)   # last bday of January
    assert cal.comex_first_notice_day(2025, 6) == date(2025, 5, 30)   # 31 May is a Saturday
    assert cal.comex_last_trade_day(2025, 2) == date(2025, 2, 26)     # 3rd-last bday of Feb
    sched = cal.comex_roll_schedule("GC", "2025-01-01", "2025-03-01", [2, 4, 6, 8, 10, 12], 2)
    row = sched.set_index("contract").loc["GCG25"]
    assert row["roll_date"] == pd.Timestamp("2025-01-29")
    assert cal.comex_contract_code("GC", 2025, 2) == "GCG25"
    assert cal.mcx_contract_code("GOLD", 2025, 2) == "GOLD25FEB"


def test_held_contract_switches_on_roll_date():
    sched = cal.mcx_roll_schedule("GOLD", "2025-01-01", "2025-06-01", [2, 4, 6, 8, 10, 12], 5, 5)
    idx = pd.DatetimeIndex(["2025-01-28 23:00", "2025-01-29 09:30"]).tz_localize(cal.IST)
    assert list(cal.held_contract(idx, sched)) == ["GOLD25FEB", "GOLD25APR"]


def test_mcx_session_close_tracks_us_dst():
    sess = {"open": "09:00", "close_us_dst": "23:30", "close_us_std": "23:55"}
    assert cal.mcx_session_bounds("2025-07-15", sess)[1].strftime("%H:%M") == "23:30"
    assert cal.mcx_session_bounds("2025-01-15", sess)[1].strftime("%H:%M") == "23:55"


# --------------------------------------------------------------------- alignment
def _long(times_ist, closes, contract="X", bar_min=15):
    ts = pd.DatetimeIndex(times_ist).tz_localize(cal.IST).tz_convert("UTC").astype("datetime64[ns, UTC]")
    return pd.DataFrame({"timestamp": ts, "bar_start": ts - pd.Timedelta(minutes=bar_min),
                         "contract": contract, "open": np.array(closes) - 1, "close": closes})


def test_asof_alignment_never_uses_future_and_respects_staleness():
    df = _long(["2025-01-06 10:00", "2025-01-06 10:40"], [100.0, 200.0])
    grid = pd.DatetimeIndex(["2025-01-06 10:30", "2025-01-06 10:45", "2025-01-06 11:30"]).tz_localize(cal.IST)
    close, _ = align_contracts(grid, df, "30min")
    assert close["X"].iloc[0] == 100.0           # 10:40 print is in the future at 10:30
    assert close["X"].iloc[1] == 200.0
    assert np.isnan(close["X"].iloc[2])          # 50 minutes stale > 30 min limit
    close15, _ = align_contracts(grid, df, "15min")
    assert np.isnan(close15["X"].iloc[0])        # 30 minutes stale > 15 min limit


def test_grid_is_inside_mcx_session():
    g = build_grid("2025-01-06", "2025-01-07", {"mode": "bars", "freq": "30min",
                   "mcx_session": {"open": "09:00", "close_us_dst": "23:30", "close_us_std": "23:55"}})
    assert g[0].strftime("%H:%M") == "09:30" and g[-1].strftime("%H:%M") == "23:30"
    assert str(g.tz) == cal.IST


def test_bar_start_convention_shifts_to_bar_end():
    raw = pd.DataFrame({"date": ["2025-01-06 09:15:00+05:30"], "open": [1.0], "high": [1.0],
                        "low": [1.0], "close": [2.0], "volume": [5]})
    out = to_canonical(raw, PRESETS["zerodha"], cal.IST, "start", 15, "GOLD25FEB", pd.Timestamp("2025-02-05"))
    assert out["timestamp"].iloc[0].tz_convert(cal.IST).strftime("%H:%M") == "09:30"
    assert out["bar_start"].iloc[0].tz_convert(cal.IST).strftime("%H:%M") == "09:15"


def test_contract_parsing_from_filename():
    assert parse_contract_from_name("data/GOLD25FEBFUT.csv", "mcx")[0] == "GOLD25FEB"
    code, exp = parse_contract_from_name("GCJ25.csv", "comex")
    assert code == "GCJ25" and exp == pd.Timestamp("2025-04-28")


# -------------------------------------------------------------------- continuous
def test_continuous_series_and_back_adjustment():
    idx = pd.date_range("2025-01-01", periods=4, freq="D", tz=cal.IST)
    close_w = pd.DataFrame({"A": [100.0, 101.0, 102.0, np.nan], "B": [np.nan, 111.0, 113.0, 114.0]}, index=idx)
    held = np.array(["A", "A", "B", "B"])
    c = build_continuous(close_w, close_w, held, "difference")
    assert list(c["roll"]) == [False, False, True, False]
    assert c["old_close"].iloc[2] == 102.0 and c["close"].iloc[2] == 113.0
    # difference-adjusted increments equal the held contract's own increments
    assert np.allclose(np.diff(c["adj_close"]), [1.0, 1.0, 1.0])
    ratio = back_adjust(c["close"].values, c["old_close"].values, c["roll"].values, "ratio")
    assert ratio[-1] == 114.0 and np.isclose(ratio[1] / ratio[0], 101.0 / 100.0)


# ---------------------------------------------------------------------- synthetic
def test_synthetic_market_properties(market):
    f = market.frame
    assert str(f.index.tz) == cal.IST
    assert f.index.is_monotonic_increasing
    assert market.info["dropped_bars"] > 0                     # holidays were logged, not filled
    # MCX next contract trades at a premium (INR carry) on roll bars
    assert (f.loc[f["mcx_roll"], "mcx_gap"] > 0).all()
    # carry-adjusted basis has no roll jumps: change on roll bars is ordinary-sized
    db = f["basis"].diff().abs()
    assert db[f["mcx_roll"]].max() < 6 * db.std()
    # duty-aware basis is close to the synthetic truth
    truth = market.truth["basis"].reindex(f.index, method="ffill")
    assert np.corrcoef(truth, f["basis"])[0, 1] > 0.95


# ------------------------------------------------------------- file round trip
def test_file_loaders_round_trip_synthetic_csvs(cfg, market, tmp_path):
    """Write the synthetic data as CSVs, load them through the file path, and get
    the same market frame: the real-data path is exercised end to end."""
    from backtester.config import deep_merge
    from backtester.data.pipeline import build_market
    from backtester.data.synthetic import generate_synthetic, write_synthetic_csvs
    write_synthetic_csvs(generate_synthetic(cfg), tmp_path)
    spec = {"format": "generic", "tz": cal.IST, "timestamp_convention": "end", "bar_minutes": 15}
    files = {leg: {**spec, "path": str(tmp_path / f"{leg}.csv")} for leg in ("mcx", "comex", "usdinr")}
    c = deep_merge(cfg, {"data": {"source": "files", "files": files}})
    m = build_market(c)
    pd.testing.assert_series_equal(m.frame["basis"], market.frame["basis"], check_exact=False, rtol=1e-12)


def test_real_data_style_config_single_series_scale_and_window(cfg, market, tmp_path):
    """Spot/ETF-style legs: one series each, no rolls, a constant price scale fixed
    from the first bars, and a date window."""
    from backtester.config import deep_merge
    from backtester.data.pipeline import build_market
    from backtester.data.synthetic import generate_synthetic
    syn = generate_synthetic(cfg)
    held = market.frame["mcx_contract"].iloc[0]
    one = {}
    for leg, df, name in (("mcx", syn.mcx, "PROXY"), ("comex", syn.comex, "XAU"), ("usdinr", syn.usdinr, "USDINR")):
        d = df[df["contract"] == (held if leg == "mcx" else df["contract"].iloc[0])].copy()
        if leg == "mcx":
            d[["open", "high", "low", "close"]] /= 1000.0          # an "ETF unit" price
        d["contract"] = name
        d["timestamp"] = d["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
        p = tmp_path / f"{leg}.csv"
        d.drop(columns=["bar_start", "expiry"]).to_csv(p, index=False)
        one[leg] = {"path": str(p), "format": "generic", "tz": "UTC", "timestamp_convention": "end",
                    "bar_minutes": 15, "single_series": leg != "usdinr"}
    one["mcx"].update(price_scale="auto", calib_bars=10)
    c = deep_merge(cfg, {"data": {"source": "files", "files": one, "end": "2024-01-20"},
                         "fair_value": {"carry_adjust": False}})
    m = build_market(c)
    f = m.frame
    assert not f["mcx_roll"].any() and not f["cmx_roll"].any()
    assert f.index[-1] <= pd.Timestamp("2024-01-20", tz=cal.IST)
    assert 900 < m.info["mcx_price_scale"] < 1100                 # undoes the /1000
    assert abs(np.median(f["basis"].iloc[:10])) < 1e-9            # calibrated level


def test_config_inheritance(tmp_path):
    from backtester.config import load_config
    from pathlib import Path
    base = Path(__file__).resolve().parent.parent / "configs" / "gold_spread.yaml"
    child = tmp_path / "child.yaml"
    child.write_text(f"base: {base.as_posix()}\nsignal_rules: {{z_in: 1.7}}\n")
    c = load_config(child)
    assert c["signal_rules"]["z_in"] == 1.7 and c["signal_rules"]["z_stop"] == 4.0
    assert c["duty"]["table"][-1]["date"] is not None
