import numpy as np
import pandas as pd

from backtester.backtest.engine import run_backtest
from backtester.config import deep_merge
from backtester.data.calendars import IST
from backtester.risk.controls import PolicyEvent, PolicyGuard, RiskManager

T = lambda s: pd.Timestamp(s).tz_localize(IST)  # noqa: E731


def test_guard_scheduled_vs_unscheduled_windows():
    g = PolicyGuard([PolicyEvent(T("2024-07-23 11:00"), "Budget", True),
                     PolicyEvent(T("2026-05-13 00:00"), "Ad-hoc duty hike", False)], pre_days=2, post_days=3)
    idx = pd.DatetimeIndex([T("2024-07-21 12:00"), T("2024-07-26 10:00"), T("2024-07-27 12:00"),
                            T("2026-05-12 23:00"), T("2026-05-13 09:30"), T("2026-05-16 09:30")])
    assert list(g.active(idx)) == [True, True, False, False, True, False]
    # no pre-window for an unscheduled event: flattening ahead of it would be lookahead
    assert not PolicyGuard(g.events, 2, 3, enabled=False).active(idx).any()


def test_guard_auto_adds_duty_changes_without_duplicates(market, cfg):
    g = PolicyGuard.from_config(cfg["risk"]["policy_guard"], market.duty)
    near_budget = [e for e in g.events if abs(e.time - T("2024-07-23 12:00")) < pd.Timedelta(days=1)]
    assert len(near_budget) == 1 and near_budget[0].scheduled
    hike = [e for e in g.events if e.name.startswith("Duty change 2026-05-13")]
    assert len(hike) == 1 and not hike[0].scheduled


def test_daily_loss_limit_and_kill_switch():
    rm = RiskManager({"daily_loss_limit_inr": 100, "max_drawdown_pct": 0.15, "max_lots_mcx": 1,
                      "max_lots_comex": 1, "max_lots_usdinr": 1, "max_gross_notional_inr": 1}, 1000)
    d1, d2 = pd.Timestamp("2025-01-06"), pd.Timestamp("2025-01-07")
    assert rm.on_bar_close(T("2025-01-06 10:00"), d1, 1000, 1000, False) == (False, False, None)
    assert rm.on_bar_close(T("2025-01-06 11:00"), d1, 950, 1000, False)[:2] == (False, False)
    assert rm.on_bar_close(T("2025-01-06 12:00"), d1, 899, 950, False) == (True, True, "daily_loss_limit")
    assert rm.on_bar_close(T("2025-01-06 13:00"), d1, 905, 899, False) == (False, True, "daily_loss_limit")
    assert rm.on_bar_close(T("2025-01-07 10:00"), d2, 905, 905, False) == (False, False, None)  # new day
    assert rm.on_bar_close(T("2025-01-07 11:00"), d2, 899, 905, True) == (True, True, "policy_guard")
    assert rm.on_bar_close(T("2025-01-07 12:00"), d2, 840, 899, False)[2] == "kill_switch"  # 16% off peak
    assert rm.on_bar_close(T("2025-01-08 10:00"), pd.Timestamp("2025-01-08"), 2000, 840, False)[2] == "kill_switch"


def _sig(index, k, n=40, z=2.5):
    s = pd.DataFrame({"z": 0.0}, index=index)
    s.iloc[k:k + n, 0] = z
    return s


def test_margin_cap_resizes_or_rejects(cfg, market):
    f = market.frame
    base = deep_merge(cfg, {"risk": {"policy_guard": {"enabled": False}}})
    one_lot_margin = 0.09 * 100 * f["mcx_close"].iloc[400] + 0.07 * 37 * f["cmx_close"].iloc[400] * f["fx_close"].iloc[400]
    tight = deep_merge(base, {"margin": {"max_margin_inr": one_lot_margin * 1.5}})
    r = run_backtest(f, _sig(f.index, 400), tight)
    assert abs(r.bars["pos_mcx_lots"].iloc[401]) == 1
    assert (r.events["event"] == "entry_resized").any()
    none = deep_merge(base, {"margin": {"max_margin_inr": 1000.0}})
    r = run_backtest(f, _sig(f.index, 400), none)
    assert (r.bars["pos_mcx_lots"] == 0).all()
    assert r.events.loc[r.events["event"] == "entry_rejected", "detail"].iloc[0] == "margin_cap"


def test_max_lots_limit(cfg, market):
    f = market.frame
    c = deep_merge(cfg, {"risk": {"policy_guard": {"enabled": False}, "max_lots_mcx": 2}})
    r = run_backtest(f, _sig(f.index, 400), c)
    assert r.bars["pos_mcx_lots"].abs().max() == 2


def test_policy_guard_flattens_and_blocks(cfg, market):
    f = market.frame
    sig = pd.DataFrame({"z": 2.5}, index=f.index)          # always wants to be short basis
    c = deep_merge(cfg, {"signal_rules": {"max_hold_bars": 10**6}})
    r = run_backtest(f, sig, c, duty_table=market.duty)
    b = r.bars
    g = b["guard_active"].to_numpy()
    pos = b["pos_mcx_lots"].to_numpy()
    # one bar after the guard switches on, the book is flat for as long as it stays on
    inside = g & np.r_[False, g[:-1]]
    assert (pos[inside] == 0).all()
    assert (pos[~g] != 0).any()
    r_off = run_backtest(f, sig, c, duty_table=market.duty, guard_enabled=False)
    assert (r_off.bars["pos_mcx_lots"].to_numpy()[inside] != 0).any()
