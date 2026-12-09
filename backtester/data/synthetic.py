"""Synthetic MCX / COMEX / USDINR data.

Built to exercise everything the real data would throw at the backtester:

* COMEX gold and USDINR follow fat-tailed (Student-t) random walks; gold has a
  calm/stressed volatility regime.
* MCX spot = landed fair value * exp(basis), so MCX is cointegrated with
  COMEX * USDINR, with the duty from the same dated table the strategy uses.
* The basis switches between a fast mean-reverting regime and a slow drifting one
  (a hidden Markov chain), with extra volatility around policy events.
* A duty change is only partly priced at once; the rest is a transient
  dislocation that decays (the event the duty-aware model has to survive).
* Futures for every listed contract are priced off spot with carry; MCX trades
  09:00-23:30/23:55 IST, COMEX nearly 24h with a daily break, and both have
  holidays/feed gaps, so alignment and staleness logic are exercised.

Timestamps are bar END times in UTC.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import calendars as cal
from .duty import DutyTable
from ..models.fair_value import TROY_OZ_G


@dataclass
class SyntheticData:
    mcx: pd.DataFrame
    comex: pd.DataFrame
    usdinr: pd.DataFrame
    truth: pd.DataFrame


def _std_t(rng, dof, n):
    return rng.standard_t(dof, n) / np.sqrt(dof / (dof - 2.0))


def _markov_chain(rng, n, p_leave: np.ndarray, start: int = 0) -> np.ndarray:
    """Two-state chain; p_leave[s] = per-step probability of leaving state s."""
    u = rng.random(n)
    out = np.empty(n, dtype=np.int8)
    s = start
    for i in range(n):
        if u[i] < p_leave[s]:
            s = 1 - s
        out[i] = s
    return out


def _round_tick(x, tick):
    return np.round(x / tick) * tick


def generate_synthetic(cfg: dict) -> SyntheticData:
    s = cfg["data"]["synthetic"]
    rng = np.random.default_rng(cfg["run"].get("seed", 0))
    bar = int(s["bar_minutes"])
    start = pd.Timestamp(str(s["start"])).tz_localize(cal.IST)
    end = (pd.Timestamp(str(s["end"])) + pd.Timedelta(days=1)).tz_localize(cal.IST)
    t = pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"), freq=f"{bar}min")
    n = len(t)
    dt_days = bar / 1440.0
    dt_years = dt_days / 365.25
    dof = float(s["t_dof"])

    # ---- when are markets "moving" (weekend damping, in New York time) -----------
    ny = t.tz_convert("America/New_York")
    wd, hr = ny.weekday, ny.hour + ny.minute / 60.0
    weekend = (wd == 5) | ((wd == 6) & (hr <= 18)) | ((wd == 4) & (hr > 17))
    move = np.where(weekend, float(s["weekend_vol_mult"]), 1.0)

    # ---- COMEX spot: fat tails + vol regimes ------------------------------------
    vol_lo, vol_hi = s["comex_vol"]
    dur_lo, dur_hi = s["comex_vol_regime_days"]
    vreg = _markov_chain(rng, n, np.array([dt_days / dur_lo, dt_days / dur_hi]))
    sig = np.where(vreg == 0, vol_lo, vol_hi)
    mu = float(s["comex_drift"])
    r_g = (mu - 0.5 * sig ** 2) * dt_years + sig * np.sqrt(dt_years) * _std_t(rng, dof, n) * move
    comex_spot = float(s["comex_start"]) * np.exp(np.cumsum(r_g))

    # ---- USDINR spot --------------------------------------------------------------
    fxv, fxmu = float(s["fx_vol"]), float(s["fx_drift"])
    r_fx = (fxmu - 0.5 * fxv ** 2) * dt_years + fxv * np.sqrt(dt_years) * _std_t(rng, dof, n) * move
    fx_spot = float(s["fx_start"]) * np.exp(np.cumsum(r_fx))

    # ---- duty, from the same dated table the strategy uses --------------------
    duty_tab = DutyTable.from_config(cfg["duty"])
    duty = duty_tab.rate_at(t)

    # ---- policy-event volatility -------------------------------------------------
    # Scheduled events (Budget days) are known in advance, so the market can get
    # nervous before them. Unscheduled duty changes only add volatility AFTER the
    # announcement; anything else would leak the event date into the data.
    sched = [pd.Timestamp(e["time"]).tz_localize(cal.IST)
             for e in cfg["risk"]["policy_guard"].get("events", []) if e.get("scheduled", True)]
    unsched = [r.switch_time for r in duty_tab.rows
               if not any(abs(r.switch_time - e) < pd.Timedelta(days=1) for e in sched)]
    ev_mult = np.ones(n)
    tv = t.asi8
    two_days = pd.Timedelta(days=2).value
    for et in sched:
        m = np.abs(tv - et.tz_convert("UTC").value) <= two_days
        ev_mult[m] = float(s["event_vol_mult"])
    for et in unsched:
        d0 = tv - et.tz_convert("UTC").value
        ev_mult[(d0 >= 0) & (d0 <= two_days)] = float(s["event_vol_mult"])

    # ---- basis: regime-switching OU ------------------------------------------------
    rg = s["regimes"]
    kap = np.array([rg["mr"]["kappa_per_day"], rg["drift"]["kappa_per_day"]])
    bvol = np.array([rg["mr"]["vol_per_day"], rg["drift"]["vol_per_day"]])
    breg = _markov_chain(rng, n, np.array([dt_days / rg["mr"]["mean_duration_days"],
                                            dt_days / rg["drift"]["mean_duration_days"]]))
    eps = _std_t(rng, dof, n) * np.sqrt(dt_days) * ev_mult * move
    mean_b = float(s["basis_mean"])
    b = np.empty(n)
    prev = mean_b
    kd = (kap * dt_days).tolist()
    bv = bvol.tolist()
    br = breg.tolist()
    ep = eps.tolist()
    mv = move.tolist()
    for i in range(n):
        r_ = br[i]
        prev = prev + kd[r_] * mv[i] * (mean_b - prev) + bv[r_] * ep[i]
        b[i] = prev

    # ---- duty shock: MCX under-reacts, the gap decays ----------------------------
    trans = np.zeros(n)
    f_imm = float(s["duty_shock"]["immediate_fraction"])
    tau = pd.Timedelta(days=float(s["duty_shock"]["decay_days"])).value
    for prev_row, row in zip(duty_tab.rows[:-1], duty_tab.rows[1:]):
        jump = np.log1p(row.total) - np.log1p(prev_row.total)
        te = row.switch_time.tz_convert("UTC").value
        m = tv >= te
        trans[m] += -(1.0 - f_imm) * jump * np.exp(-(tv[m] - te) / tau)

    micro = rng.normal(0.0, float(s["micro_noise_bps"]) * 1e-4, n)
    purity = float(cfg["fair_value"]["purity"])
    fv_spot = comex_spot * fx_spot * (10.0 / TROY_OZ_G) * purity * (1.0 + duty)
    mcx_spot = fv_spot * np.exp(b + trans + micro)

    truth = pd.DataFrame({
        "comex_spot": comex_spot, "fx_spot": fx_spot, "duty": duty, "basis": b + trans,
        "basis_ou": b, "basis_transient": trans, "basis_regime": breg, "vol_regime": vreg,
        "mcx_spot": mcx_spot, "fv_spot": fv_spot,
    }, index=t)

    # ---- sessions ------------------------------------------------------------------
    ist = t.tz_convert(cal.IST)
    local_date = ist.tz_localize(None).normalize()
    udates = pd.DatetimeIndex(local_date.unique())
    holidays = set(udates[rng.random(len(udates)) < float(s["mcx_holiday_prob"])])
    sess = cfg["alignment"]["mcx_session"]
    close_map = {}
    for d in udates:
        o, c = cal.mcx_session_bounds(d, sess)
        close_map[d] = ((o - d.tz_localize(cal.IST)).total_seconds() / 3600,
                        (c - d.tz_localize(cal.IST)).total_seconds() / 3600)
    oc = np.array([close_map[d] for d in local_date])
    ist_hr = ist.hour + ist.minute / 60.0
    mcx_open = ((ist.weekday < 5) & ~local_date.isin(list(holidays))
                & (ist_hr > oc[:, 0]) & (ist_hr <= oc[:, 1]))

    comex_open = ~weekend & ~((hr > 17) & (hr <= 18))
    comex_open &= rng.random(n) >= float(s["comex_gap_prob"])
    fx_open = ist.weekday < 5

    # ---- futures contracts -----------------------------------------------------
    r_inr, r_usd = float(s["r_inr"]), float(s["r_usd"])
    cn = float(s["contract_noise_bps"]) * 1e-4
    mspec = cfg["contracts"]["mcx"][cfg["sizing"]["mcx_contract"]]
    root = cfg["sizing"]["mcx_contract"]
    mcx_rows = []
    for y, m in cal.contract_months(s["start"], s["end"], mspec["expiry_months"]):
        exp = cal.mcx_expiry(y, m, mspec["expiry_day"])
        exp_ts = pd.Timestamp(f"{exp} 23:30").tz_localize(cal.IST).tz_convert("UTC")
        active = mcx_open & (t <= exp_ts) & (t >= exp_ts - pd.Timedelta(days=130))
        if active.any():
            mcx_rows.append(_contract_frame(rng, t, active, mcx_spot, exp_ts, r_inr, cn,
                                            cal.mcx_contract_code(root, y, m), pd.Timestamp(exp),
                                            float(mspec["tick"]), bar))
    cmx_rows = []
    gc_months = cfg["contracts"]["comex"]["GC"]["months"]
    for y, m in cal.contract_months(s["start"], s["end"], gc_months):
        ltd = cal.comex_last_trade_day(y, m)
        exp_ts = pd.Timestamp(f"{ltd} 13:30").tz_localize("America/New_York").tz_convert("UTC")
        active = comex_open & (t <= exp_ts) & (t >= exp_ts - pd.Timedelta(days=150))
        if active.any():
            cmx_rows.append(_contract_frame(rng, t, active, comex_spot, exp_ts, r_usd, cn,
                                            cal.comex_contract_code("GC", y, m), pd.Timestamp(ltd),
                                            float(cfg["contracts"]["comex"]["GC"]["tick"]), bar))
    fx_df = _contract_frame(rng, t, fx_open, fx_spot, None, 0.0, 0.0, "USDINR", pd.NaT,
                            float(cfg["contracts"]["usdinr"]["tick"]), bar)
    return SyntheticData(pd.concat(mcx_rows, ignore_index=True),
                         pd.concat(cmx_rows, ignore_index=True), fx_df, truth)


def _contract_frame(rng, t, active, spot, exp_ts, r, noise, code, expiry, tick, bar):
    idx = np.flatnonzero(active)
    ts = t[idx]
    if exp_ts is not None:
        tau = (exp_ts.value - ts.asi8) / (365.25 * 86400e9)
        px = spot[idx] * np.exp(r * tau) * np.exp(rng.normal(0, noise, len(idx)))
    else:
        px = spot[idx].copy()
    close = _round_tick(px, tick)
    opn = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.5e-4, len(idx)))
    opn = _round_tick(opn, tick)
    wig = np.abs(rng.normal(0, 3e-4, len(idx)))
    high = _round_tick(np.maximum(opn, close) * (1 + wig), tick)
    low = _round_tick(np.minimum(opn, close) * (1 - wig), tick)
    return pd.DataFrame({
        "timestamp": ts, "bar_start": ts - pd.Timedelta(minutes=bar), "contract": code,
        "expiry": expiry, "open": opn, "high": high, "low": low, "close": close,
        "volume": rng.integers(1, 500, len(idx)),
    })


def write_synthetic_csvs(data: SyntheticData, out_dir) -> list[str]:
    """Write synthetic data in the `generic` loader format (one file per leg) so the
    file-based path can be exercised end to end."""
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, df in (("mcx", data.mcx), ("comex", data.comex), ("usdinr", data.usdinr)):
        d = df.copy()
        d["timestamp"] = d["timestamp"].dt.tz_convert(cal.IST).dt.strftime("%Y-%m-%d %H:%M:%S%z")
        d = d.drop(columns=["bar_start"])
        d["expiry"] = pd.to_datetime(d["expiry"]).dt.strftime("%Y-%m-%d")
        p = out / f"{name}.csv"
        d.to_csv(p, index=False)
        paths.append(str(p))
    return paths
