"""Bar-by-bar backtest engine.

Timing (no lookahead):
    bar t close : signal z_t known -> state machine -> target position
    bar t+1     : target executed at the next snapshot (close of t+1, default)
                  or the first price after the decision (open of t+1)
Rolls are executed at the close of the roll bar, old contract -> new contract,
with both legs' fees and slippage booked as `cost_roll`.

PnL is marked on actual contract prices (old contract during a roll bar), COMEX
USD PnL is converted at the bar's USDINR.

Attribution (INR, sums exactly to net PnL):
    basis        MCX PnL + ideal-hedge COMEX PnL, minus the FX and duty parts below
                 (convergence of the basis, plus carry and hedge-ratio drift)
    duty_step    MCX notional * change in ln(1 + duty): repricing at a duty change
    fx           MCX notional * USDINR return (the unhedged INR/USD exposure)
                 + PnL of the USDINR hedge leg
    lot_rounding (actual - ideal COMEX oz) * COMEX move: integer-lot residual
    cost_trade   fees + slippage on signal trades
    cost_roll    fees + slippage on roll trades
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..execution.costs import CostModel
from ..execution.margin import MarginModel
from ..execution.sizing import fx_hedge_lots, residual_grams, round_comex_lots
from ..risk.controls import PolicyGuard, RiskManager
from ..models.base import PositionStateMachine, SignalRules


@dataclass
class BacktestResult:
    label: str
    bars: pd.DataFrame
    trades: pd.DataFrame
    events: pd.DataFrame
    initial_capital: float
    params: dict = field(default_factory=dict)


ATTR_COLS = ["attr_basis", "attr_duty_step", "attr_fx", "attr_lot_rounding", "cost_trade", "cost_roll"]


def run_backtest(mkt: pd.DataFrame, signals: pd.DataFrame, cfg: dict, *, label: str = "",
                 cost_multiplier: float = 1.0, guard_enabled: bool | None = None,
                 duty_table=None, hedge_mode: str | None = None) -> BacktestResult:
    sig = signals.reindex(mkt.index)
    n = len(mkt)
    idx = mkt.index
    rules = SignalRules.from_config(cfg["signal_rules"])
    sm = PositionStateMachine(rules)
    costs = CostModel(cfg["costs"], cfg["contracts"], cfg["sizing"]["mcx_contract"], cost_multiplier)
    margin = MarginModel(cfg["margin"])
    capital = float(cfg["sizing"]["initial_capital_inr"])
    risk = RiskManager(cfg["risk"], capital)
    guard = PolicyGuard.from_config(cfg["risk"]["policy_guard"], duty_table, guard_enabled).active(idx)

    mspec = cfg["contracts"]["mcx"][cfg["sizing"]["mcx_contract"]]
    mult = mspec["lot_grams"] / mspec["quote_grams"]
    codes = list(cfg["sizing"]["comex_contracts"])
    ozs = [cfg["contracts"]["comex"][c]["oz"] for c in codes]
    lot_usd = cfg["contracts"]["usdinr"]["lot_usd"]
    base_lots = int(cfg["sizing"]["mcx_lots"])
    fx_hedge = bool(cfg["sizing"].get("fx_hedge", False))
    next_open = cfg["execution"]["price"] == "next_open"

    A = lambda c: mkt[c].to_numpy(dtype=float)  # noqa: E731
    mc, moc, moo = A("mcx_close"), A("mcx_old_close"), A("mcx_old_open")
    cc, coc, coo = A("cmx_close"), A("cmx_old_close"), A("cmx_old_open")
    fc, fo = A("fx_close"), A("fx_open")
    mroll, croll = mkt["mcx_roll"].to_numpy(bool), mkt["cmx_roll"].to_numpy(bool)
    froll = mkt["fx_roll"].to_numpy(bool) if fx_hedge else np.zeros(n, bool)
    lduty = np.log1p(A("duty"))
    z = sig["z"].to_numpy(dtype=float)
    zin = sig["z_in"].to_numpy(float) if "z_in" in sig else np.full(n, rules.z_in)
    zout = sig["z_out"].to_numpy(float) if "z_out" in sig else np.full(n, rules.z_out)
    zstop = sig["z_stop"].to_numpy(float) if "z_stop" in sig else np.full(n, rules.z_stop)
    zin, zout, zstop = (np.where(np.isnan(a), d, a) for a, d in
                        ((zin, rules.z_in), (zout, rules.z_out), (zstop, rules.z_stop)))
    ok = sig["regime_ok"].fillna(False).to_numpy(bool) if "regime_ok" in sig else np.ones(n, bool)
    mode = hedge_mode or cfg["sizing"].get("hedge_mode", "value")
    if mode == "model" and "hedge_oz_per_g" in sig and sig["hedge_oz_per_g"].notna().any():
        hedge = sig["hedge_oz_per_g"].to_numpy(float)
        hedge = np.where(np.isfinite(hedge) & (hedge > 0), hedge, A("hedge_value"))
    elif mode == "quantity":
        hedge = A("hedge_quantity")
    else:
        hedge = A("hedge_value")
    days = idx.tz_localize(None).normalize().asi8

    out = {k: np.zeros(n) for k in [
        "equity", "pnl_mcx", "pnl_comex", "pnl_fx_leg", "cost_trade", "cost_trade_slippage",
        "cost_roll", "attr_basis", "attr_duty_step", "attr_fx", "attr_lot_rounding",
        "pos_mcx_lots", "pos_comex_oz", "pos_fx_lots", "ideal_comex_oz", "margin_mcx",
        "margin_comex", "margin_usdinr", "gross_notional", "dir", "traded_notional"]}
    flags = np.zeros(n, dtype=object)

    pm, pcl, pf, qi = 0.0, [0.0] * len(codes), 0.0, 0.0
    pending = None
    equity = capital
    events, trades = [], []
    open_trade = None

    def comex_cost(lots_list, fx):
        return costs.comex(dict(zip(codes, lots_list)), fx)

    for i in range(n):
        eq_prev = equity
        flat = pending is None and pm == 0 and pf == 0 and not any(pcl)
        if i > 0 and not flat:
            if pending is not None:
                tm, tcl, tf, tq = pending
            else:
                tm, tcl, tf, tq = pm, pcl, pf, qi
            m_prev, m_end = mc[i - 1], moc[i]
            c_prev, c_end = cc[i - 1], coc[i]
            f_prev, f_end = fc[i - 1], fc[i]
            m_ex = moo[i] if next_open else m_end
            c_ex = coo[i] if next_open else c_end
            f_ex = fo[i] if next_open else f_end
            oz_old = sum(l * o for l, o in zip(pcl, ozs))
            oz_new = sum(l * o for l, o in zip(tcl, ozs))
            p_m = mult * (pm * (m_ex - m_prev) + tm * (m_end - m_ex))
            p_c = (oz_old * (c_ex - c_prev) + oz_new * (c_end - c_ex)) * f_end
            p_ci = (qi * (c_ex - c_prev) + tq * (c_end - c_ex)) * f_end
            p_f = lot_usd * (pf * (f_ex - f_prev) + tf * (f_end - f_ex))
            v_old, v_new = pm * mult * m_prev, tm * mult * m_ex
            a_fx = v_old * (f_ex / f_prev - 1.0) + v_new * (f_end / f_ex - 1.0)
            a_duty = (v_new if next_open else v_old) * (lduty[i] - lduty[i - 1])
            c_trade = c_slip = traded = 0.0
            if pending is not None:
                dm, df_ = tm - pm, tf - pf
                dcl = [a - b for a, b in zip(tcl, pcl)]
                cm = costs.mcx(dm, m_ex, "buy" if dm > 0 else "sell")
                ccx = comex_cost(dcl, f_end)
                cf = costs.usdinr(df_, f_ex, "buy" if df_ > 0 else "sell")
                c_trade = cm["total"] + ccx["total"] + cf["total"]
                c_slip = cm["slippage"] + ccx["slippage"] + cf["slippage"]
                traded = (abs(dm) * mult * m_ex + abs(sum(d * o for d, o in zip(dcl, ozs))) * c_ex * f_end
                          + abs(df_) * lot_usd * f_ex)
                pm, pcl, pf, qi = tm, list(tcl), tf, tq
                pending = None
            c_roll = 0.0
            if mroll[i] and pm != 0:
                c_roll += costs.mcx(pm, moc[i], "sell" if pm > 0 else "buy")["total"]
                c_roll += costs.mcx(pm, mc[i], "buy" if pm > 0 else "sell")["total"]
            if croll[i] and any(pcl):
                c_roll += 2.0 * comex_cost(pcl, f_end)["total"]
            if froll[i] and pf != 0:
                c_roll += costs.usdinr(pf, fc[i], "buy")["total"] + costs.usdinr(pf, fc[i], "sell")["total"]
            equity += p_m + p_c + p_f - c_trade - c_roll
            out["pnl_mcx"][i], out["pnl_comex"][i], out["pnl_fx_leg"][i] = p_m, p_c, p_f
            out["cost_trade"][i], out["cost_trade_slippage"][i], out["cost_roll"][i] = c_trade, c_slip, c_roll
            out["attr_lot_rounding"][i] = p_c - p_ci
            out["attr_fx"][i] = a_fx + p_f
            out["attr_duty_step"][i] = a_duty
            out["attr_basis"][i] = p_m + p_ci - a_fx - a_duty
            out["traded_notional"][i] = traded

        # ---------------------------------------------------- decision at close of bar i
        force, block, why = risk.on_bar_close(idx[i], days[i], equity, eq_prev, bool(guard[i]))
        flags[i] = why or ""
        if force:
            if pm != 0 or sm.dir != 0:
                pending = (0.0, [0.0] * len(codes), 0.0, 0.0)
                if open_trade is not None:
                    open_trade.update(i_exit_dec=i, exit_reason=why, z_exit=z[i])
                    trades.append(open_trade)
                    open_trade = None
                events.append((idx[i], why, "flatten"))
            sm.force_flat()
        else:
            d, ev = sm.step(z[i], bool(ok[i]), not block, zin[i], zout[i], zstop[i])
            if ev == "entry":
                plan = _size_entry(d, base_lots, hedge[i], mc[i], cc[i], fc[i], mult, mspec, codes, ozs,
                                   cfg, fx_hedge, lot_usd, risk, margin, equity)
                if isinstance(plan, str):
                    sm.force_flat()
                    events.append((idx[i], "entry_rejected", plan))
                else:
                    tm, tcl, tf, fill = plan
                    pending = (tm, tcl, tf, fill.target_oz)
                    open_trade = {"i_dec": i, "dir": d, "z_entry": z[i], "mcx_lots": tm,
                                  **{f"{c}_lots": l for c, l in zip(codes, tcl)}, "fx_lots": tf,
                                  "ideal_comex_oz": fill.target_oz, "actual_comex_oz": fill.oz,
                                  "residual_oz": fill.residual_oz,
                                  "residual_grams": residual_grams(abs(fill.residual_oz), hedge[i])
                                  * np.sign(fill.residual_oz),
                                  "hedge_oz_per_g": hedge[i]}
                    if tm != base_lots * d:
                        events.append((idx[i], "entry_resized", f"{abs(tm):.0f} of {base_lots} lots"))
            elif ev is not None and d == 0:
                pending = (0.0, [0.0] * len(codes), 0.0, 0.0)
                if open_trade is not None:
                    open_trade.update(i_exit_dec=i, exit_reason=ev, z_exit=z[i])
                    trades.append(open_trade)
                    open_trade = None

        # ---------------------------------------------------- record
        out["equity"][i] = equity
        if pm == 0 and pf == 0 and not any(pcl):
            continue
        oz_now = sum(l * o for l, o in zip(pcl, ozs))
        mg = margin.by_leg(pm * mult * mc[i], oz_now * cc[i] * fc[i], pf * lot_usd * fc[i])
        out["pos_mcx_lots"][i], out["pos_comex_oz"][i], out["pos_fx_lots"][i] = pm, oz_now, pf
        out["ideal_comex_oz"][i] = qi
        out["margin_mcx"][i], out["margin_comex"][i], out["margin_usdinr"][i] = mg["mcx"], mg["comex"], mg["usdinr"]
        out["gross_notional"][i] = abs(pm * mult * mc[i]) + abs(oz_now * cc[i] * fc[i]) + abs(pf * lot_usd * fc[i])
        out["dir"][i] = np.sign(pm)

    if open_trade is not None:
        open_trade.update(i_exit_dec=n - 1, exit_reason="end_of_data", z_exit=z[n - 1])
        trades.append(open_trade)

    bars = pd.DataFrame(out, index=idx)
    bars["z"] = z
    bars["risk_flag"] = flags
    bars["guard_active"] = guard
    bars["net_pnl"] = bars["equity"].diff().fillna(bars["equity"].iloc[0] - capital)
    bars["costs"] = bars["cost_trade"] + bars["cost_roll"]
    bars["gross_pnl"] = bars["net_pnl"] + bars["costs"]
    bars["gross_equity"] = capital + bars["gross_pnl"].cumsum()
    tr = _trade_table(trades, bars, idx)
    ev = pd.DataFrame(events + [(t, k, v) for t, k, v in risk.s.log], columns=["time", "event", "detail"])
    return BacktestResult(label, bars, tr, ev.sort_values("time").reset_index(drop=True), capital,
                          {"cost_multiplier": cost_multiplier, "guard_bars": int(guard.sum())})


def _size_entry(d, base_lots, h, m_px, c_px, fx, mult, mspec, codes, ozs, cfg, fx_hedge, lot_usd,
                risk: RiskManager, margin: MarginModel, equity):
    """Largest MCX lot count <= base_lots that passes limits and the margin cap."""
    reason = "no_lots"
    for lots in range(base_lots, 0, -1):
        grams = lots * mspec["lot_grams"]
        fill = round_comex_lots(-d * grams * h, cfg["contracts"]["comex"], codes)
        tcl = [float(fill.lots[c]) for c in codes]
        m_not = d * lots * mult * m_px
        tf = float(fx_hedge_lots(m_not, fx, lot_usd)) if fx_hedge else 0.0
        c_not = abs(fill.oz) * c_px * fx
        f_not = abs(tf) * lot_usd * fx
        gross = abs(m_not) + c_not + f_not
        lim = risk.within_limits(lots, fill.lots, tf, gross)
        if lim:
            reason = lim
            continue
        if not margin.fits(margin.by_leg(m_not, c_not, f_not), equity):
            reason = "margin_cap"
            continue
        if fill.oz == 0:
            reason = "hedge_rounds_to_zero"
            continue
        return float(d * lots), tcl, tf, fill
    return reason


def _trade_table(trades, bars, idx) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(columns=["entry_time", "exit_time", "dir", "net_pnl"])
    n = len(bars)
    net = bars["net_pnl"].to_numpy()
    cost = bars["costs"].to_numpy()
    rows = []
    for t in trades:
        e = min(t["i_dec"] + 1, n - 1)
        x = min(t["i_exit_dec"] + 1, n - 1)
        row = {k: v for k, v in t.items() if k not in ("i_dec", "i_exit_dec")}
        row.update(entry_time=idx[e], exit_time=idx[x], bars_held=x - e,
                   hours_held=(idx[x] - idx[e]).total_seconds() / 3600,
                   net_pnl=net[e:x + 1].sum(), costs=cost[e:x + 1].sum())
        row["gross_pnl"] = row["net_pnl"] + row["costs"]
        rows.append(row)
    df = pd.DataFrame(rows)
    first = ["entry_time", "exit_time", "dir", "z_entry", "z_exit", "exit_reason", "bars_held",
             "hours_held", "gross_pnl", "costs", "net_pnl"]
    return df[first + [c for c in df.columns if c not in first]]
