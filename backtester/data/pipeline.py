"""Raw legs -> one aligned market frame with fair value and basis.

Output frame (IST tz-aware index, one row per surviving grid bar):

    mcx_close/open/old_close/old_open/roll/gap/contract/expiry/adj_close
    cmx_...  (same, COMEX)
    fx_close, fx_open, fx_roll
    duty, duty_naive
    mcx_se, cmx_se            carry-adjusted (spot-equivalent) prices
    fv, fv_naive              landed fair value, duty-aware and constant-duty
    basis, basis_naive        ln(MCX) - ln(FV)
    hedge_value               COMEX oz per MCX gram, notional-neutral
    hedge_quantity            COMEX oz per MCX gram, gold-content-neutral
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import calendars as cal
from .alignment import align_contracts, build_grid, drop_report, pick
from .continuous import build_continuous
from .duty import DutyTable, load_tariff_value_csv, tariff_value_proxy
from .loaders import load_leg
from .synthetic import SyntheticData, generate_synthetic
from ..models.fair_value import TROY_OZ_G, landed_fair_value, log_basis

log = logging.getLogger(__name__)


@dataclass
class Market:
    frame: pd.DataFrame
    duty: DutyTable
    schedules: dict
    dropped: pd.DataFrame
    truth: pd.DataFrame | None = None
    info: dict = field(default_factory=dict)


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ("timestamp", "bar_start"):
        df[c] = pd.to_datetime(df[c], utc=True).astype("datetime64[ns, UTC]")
    return df


def load_raw(cfg: dict) -> tuple[dict[str, pd.DataFrame], pd.DataFrame | None]:
    if cfg["data"]["source"] == "synthetic":
        syn: SyntheticData = generate_synthetic(cfg)
        return {"mcx": syn.mcx, "comex": syn.comex, "usdinr": syn.usdinr}, syn.truth
    files = cfg["data"]["files"]
    mspec = cfg["contracts"]["mcx"][cfg["sizing"]["mcx_contract"]]
    return {
        "mcx": load_leg(files["mcx"], "mcx", mspec["expiry_day"]),
        "comex": load_leg(files["comex"], "comex"),
        "usdinr": load_leg(files["usdinr"], "usdinr"),
    }, None


def build_market(cfg: dict, raw: dict[str, pd.DataFrame] | None = None,
                 truth: pd.DataFrame | None = None) -> Market:
    if raw is None:
        raw, truth = load_raw(cfg)
    raw = {k: _normalise(v) for k, v in raw.items()}
    lo, hi = cfg["data"].get("start"), cfg["data"].get("end")
    if lo or hi:
        lo = pd.Timestamp(str(lo)).tz_localize(cal.IST) if lo else None
        hi = pd.Timestamp(str(hi)).tz_localize(cal.IST) if hi else None
        raw = {k: v[((v["timestamp"] >= lo) if lo is not None else True)
                    & ((v["timestamp"] <= hi) if hi is not None else True)] for k, v in raw.items()}
    al = cfg["alignment"]
    start = raw["mcx"]["timestamp"].min().tz_convert(cal.IST)
    end = raw["mcx"]["timestamp"].max().tz_convert(cal.IST)
    grid = build_grid(start.date(), end.date(), al)
    grid = grid[(grid >= start - pd.Timedelta(al.get("freq", "1D"))) & (grid <= end)]

    # ---- roll schedules (calendar only, no prices) --------------------------------
    root = cfg["sizing"]["mcx_contract"]
    mspec = cfg["contracts"]["mcx"][root]
    rl = cfg["rolls"]
    if _single_series(cfg, "mcx"):
        mcx_sched, held_m = _no_rolls(raw["mcx"], grid)
    else:
        mcx_sched = cal.mcx_roll_schedule(root, start.date(), end.date(), mspec["expiry_months"],
                                          mspec["expiry_day"], rl["mcx_days_before_expiry"])
        held_m = cal.held_contract(grid, mcx_sched)
    if _single_series(cfg, "comex"):
        cmx_sched, held_c = _no_rolls(raw["comex"], grid)
    else:
        cmx_sched = cal.comex_roll_schedule("GC", start.date(), end.date(),
                                            cfg["contracts"]["comex"]["GC"]["months"],
                                            rl["comex_days_before_fnd"])
        held_c = cal.held_contract(grid, cmx_sched)

    # ---- as-of alignment within staleness limits --------------------------------
    st = al["max_staleness"]
    mc_w, mo_w = align_contracts(grid, raw["mcx"], st["mcx"])
    cc_w, co_w = align_contracts(grid, raw["comex"], st["comex"])
    fc_w, fo_w = align_contracts(grid, raw["usdinr"], st["usdinr"])
    fx_contract = np.full(len(grid), fc_w.columns[0], dtype=object)

    prev_m = np.r_[held_m[:1], held_m[:-1]]
    prev_c = np.r_[held_c[:1], held_c[:-1]]
    reasons = {
        "mcx_stale_or_missing": ~np.isfinite(pick(mc_w, held_m)),
        "comex_stale_or_missing": ~np.isfinite(pick(cc_w, held_c)),
        "usdinr_stale_or_missing": ~np.isfinite(pick(fc_w, fx_contract)),
        # a roll bar needs both contracts' prices; otherwise the roll can't be booked
        "mcx_roll_old_contract_missing": (held_m != prev_m) & ~np.isfinite(pick(mc_w, prev_m)),
        "comex_roll_old_contract_missing": (held_c != prev_c) & ~np.isfinite(pick(cc_w, prev_c)),
    }
    dropped = drop_report(grid, reasons)
    keep = ~grid.isin(dropped.index)
    g = grid[keep]

    mcx = build_continuous(mc_w[keep], mo_w[keep], held_m[keep], rl["adjustment"])
    cmx = build_continuous(cc_w[keep], co_w[keep], held_c[keep], rl["adjustment"])
    # if a roll bar itself was dropped, the next kept bar is the roll bar; its old
    # contract price must exist there too
    for name, cont, w in (("mcx", mcx, mc_w[keep]), ("comex", cmx, cc_w[keep])):
        bad = cont["roll"].to_numpy() & ~np.isfinite(cont["old_close"].to_numpy())
        if bad.any():
            raise ValueError(f"{name}: {bad.sum()} roll bars without an old-contract price")

    f = pd.DataFrame(index=g)
    for pre, cont, sched in (("mcx", mcx, mcx_sched), ("cmx", cmx, cmx_sched)):
        for c in cont.columns:
            f[f"{pre}_{c}"] = cont[c].values
        exp = sched.set_index("contract")["expiry"]
        f[f"{pre}_expiry"] = exp.reindex(cont["contract"]).values
    f["fx_close"] = pick(fc_w[keep], fx_contract[keep])
    f["fx_open"] = pick(fo_w[keep], fx_contract[keep])
    f["fx_roll"] = cal.usdinr_roll_flags(g) if rl.get("usdinr_monthly", True) else False

    # ---- duty and fair value --------------------------------------------------
    duty_tab = DutyTable.from_config(cfg["duty"])
    f["duty"] = duty_tab.rate_at(g)
    naive = cfg["duty"].get("naive_constant_duty")
    f["duty_naive"] = float(naive) if naive is not None else float(f["duty"].iloc[0])

    fvc = cfg["fair_value"]
    purity = float(fvc["purity"])
    local_naive = g.tz_convert(cal.IST).tz_localize(None)
    # expiry treated as end of expiry date; precision here is irrelevant to carry
    f["tau_mcx"] = (pd.to_datetime(f["mcx_expiry"]) + pd.Timedelta(hours=23, minutes=30)
                    - local_naive).dt.total_seconds().to_numpy() / (365.25 * 86400) if f["mcx_expiry"].notna().any() else np.nan
    f["tau_cmx"] = (pd.to_datetime(f["cmx_expiry"]) + pd.Timedelta(hours=23)
                    - local_naive).dt.total_seconds().to_numpy() / (365.25 * 86400) if f["cmx_expiry"].notna().any() else np.nan
    cscale = _comex_scale(cfg)
    if cscale != 1.0:
        for c in ("cmx_close", "cmx_open", "cmx_old_close", "cmx_old_open", "cmx_gap", "cmx_adj_close"):
            f[c] = f[c] * cscale
    if fvc.get("carry_adjust", True):
        f["mcx_se"] = f["mcx_close"] * np.exp(-float(fvc["r_inr"]) * f["tau_mcx"])
        f["cmx_se"] = f["cmx_close"] * np.exp(-float(fvc["r_usd"]) * f["tau_cmx"])
    else:
        f["mcx_se"], f["cmx_se"] = f["mcx_close"], f["cmx_close"]

    tv = cfx = None
    if cfg["duty"].get("base", "market") == "tariff_value":
        path = cfg["data"]["files"].get("tariff_value")
        if path:
            tv, cfx = load_tariff_value_csv(path, g)
        else:
            tv, cfx = tariff_value_proxy(g, f["cmx_se"].to_numpy(), f["fx_close"].to_numpy(),
                                         cfg["duty"]["tariff_value"].get("fix_days", [1, 16]))
        f["tariff_usd_oz"], f["customs_fx"] = tv, cfx
    f["fv"] = landed_fair_value(f["cmx_se"], f["fx_close"], f["duty"], purity,
                                tariff_usd_oz=tv, customs_fx=cfx)
    scale = _price_scale(cfg, f)
    if scale != 1.0:
        for c in ("mcx_close", "mcx_open", "mcx_old_close", "mcx_old_open", "mcx_gap", "mcx_adj_close", "mcx_se"):
            f[c] = f[c] * scale
    f["fv_naive"] = landed_fair_value(f["cmx_se"], f["fx_close"], f["duty_naive"], purity,
                                      tariff_usd_oz=tv, customs_fx=cfx)
    f["basis"] = log_basis(f["mcx_se"], f["fv"])
    f["basis_naive"] = log_basis(f["mcx_se"], f["fv_naive"])
    # notional-neutral hedge: INR value of 1 g of MCX gold / INR value of 1 oz COMEX
    f["hedge_value"] = (f["mcx_close"] / 10.0) / (f["cmx_close"] * f["fx_close"])
    f["hedge_quantity"] = purity / TROY_OZ_G

    info = {"grid_bars": len(grid), "kept_bars": len(g), "dropped_bars": len(dropped), "mcx_price_scale": scale,
            "dropped_by_reason": dropped["reason"].value_counts().to_dict() if len(dropped) else {},
            "start": str(g[0]), "end": str(g[-1])}
    log.info("market frame: %s", info)
    return Market(f, duty_tab, {"mcx": mcx_sched, "comex": cmx_sched}, dropped, truth, info)


def _single_series(cfg: dict, leg: str) -> bool:
    """Spot / ETF proxies have one continuous series and no contracts to roll."""
    return cfg["data"]["source"] == "files" and bool(cfg["data"]["files"][leg].get("single_series", False))


def _no_rolls(df: pd.DataFrame, grid: pd.DatetimeIndex):
    names = df["contract"].unique()
    if len(names) != 1:
        raise ValueError(f"single_series leg has {len(names)} contracts: {names[:5]}")
    sched = pd.DataFrame({"contract": [names[0]], "expiry": [pd.NaT], "roll_date": [pd.NaT]})
    return sched, np.full(len(grid), names[0], dtype=object)


def _price_scale(cfg: dict, f: pd.DataFrame) -> float:
    """Convert a proxy domestic price (e.g. a gold ETF unit) to INR per 10 g.

    `price_scale: auto` fixes ONE constant from the first `calib_bars` bars (median
    of FV / price). Those bars lie inside the first walk-forward training window,
    so no out-of-sample data is used. A constant scale shifts the log basis by a
    constant: z-scores and the Kalman beta are unaffected; it only sets notional
    and the basis level, which is therefore relative, not absolute."""
    if cfg["data"]["source"] != "files":
        return 1.0
    spec = cfg["data"]["files"]["mcx"]
    s = spec.get("price_scale", 1.0)
    if s == "auto":
        n = int(spec.get("calib_bars", 20))
        return float(np.median(f["fv"].iloc[:n] / f["mcx_close"].iloc[:n]))
    return float(s)


def _comex_scale(cfg: dict) -> float:
    """Numeric scale for an international proxy quoted per share (e.g. GLD, about
    0.09-0.10 oz per share) to USD per troy ounce."""
    if cfg["data"]["source"] != "files":
        return 1.0
    return float(cfg["data"]["files"]["comex"].get("price_scale", 1.0))
