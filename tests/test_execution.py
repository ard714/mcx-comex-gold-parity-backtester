import numpy as np
import pandas as pd
import pytest

from backtester.backtest.engine import ATTR_COLS, run_backtest
from backtester.config import deep_merge
from backtester.data.continuous import back_adjust
from backtester.execution.costs import CostModel
from backtester.execution.margin import MarginModel
from backtester.execution.sizing import round_comex_lots


# ----------------------------------------------------------------------- costs
def test_mcx_costs_hand_computed(cfg):
    cm = CostModel(cfg["costs"], cfg["contracts"], "GOLD")
    # 1 GOLD lot (1 kg = 100 x 10 g) at Rs 72,000 / 10 g -> turnover Rs 72,00,000
    sell = cm.mcx(1, 72000.0, "sell")
    assert sell["brokerage"] == pytest.approx(20.0)        # min(20, 0.03% = 2,160)
    assert sell["exchange"] == pytest.approx(151.2)        # 0.0021%
    assert sell["ctt"] == pytest.approx(720.0)             # 0.01% sell side
    assert sell["stamp"] == 0.0
    assert sell["sebi"] == pytest.approx(7.2)
    assert sell["gst"] == pytest.approx(32.112)            # 18% of 178.40
    assert sell["fees"] == pytest.approx(930.512)
    assert sell["slippage"] == pytest.approx(100.0)        # 1 tick Rs 1/10 g * 100
    buy = cm.mcx(1, 72000.0, "buy")
    assert buy["ctt"] == 0.0 and buy["stamp"] == pytest.approx(144.0)
    assert buy["fees"] == pytest.approx(354.512)


def test_comex_and_usdinr_costs_hand_computed(cfg):
    cm = CostModel(cfg["costs"], cfg["contracts"], "GOLD")
    c = cm.comex({"GC": 1, "MGC": -2}, usdinr=83.0)
    assert c["fees_usd"] == pytest.approx(1 * 3.20 + 2 * 1.40)
    assert c["slippage_usd"] == pytest.approx(10.0 + 2.0)
    assert c["total"] == pytest.approx((6.0 + 12.0) * 83.0)
    f = cm.usdinr(-10, 83.5, "sell")                       # turnover Rs 8,35,000
    assert f["fees"] == pytest.approx(20 + 2.9225 + 0.835 + 0.18 * (20 + 2.9225 + 0.835))
    assert f["slippage"] == pytest.approx(25.0)


def test_cost_multiplier_scales_everything(cfg):
    a = CostModel(cfg["costs"], cfg["contracts"], "GOLD").mcx(2, 70000, "sell")["total"]
    b = CostModel(cfg["costs"], cfg["contracts"], "GOLD", multiplier=2.0).mcx(2, 70000, "sell")["total"]
    assert b == pytest.approx(2 * a)


# ------------------------------------------------------------------ lot rounding
CMX = {"GC": {"oz": 100}, "MGC": {"oz": 10}}


@pytest.mark.parametrize("target,lots,resid", [
    (33.91, {"GC": 0, "MGC": 3}, 3.91),
    (101.7, {"GC": 1, "MGC": 0}, 1.7),
    (109.87, {"GC": 1, "MGC": 1}, -0.13),
    (-55.0, {"GC": 0, "MGC": -5}, -5.0),       # tie 50 vs 60 -> fewer contracts
])
def test_lot_rounding(target, lots, resid):
    f = round_comex_lots(target, CMX, ["GC", "MGC"])
    assert {k: abs(v) for k, v in f.lots.items()} == {k: abs(v) for k, v in lots.items()}
    assert f.residual_oz == pytest.approx(resid)
    assert f.oz + f.residual_oz == pytest.approx(target)


def test_lot_rounding_single_contract():
    f = round_comex_lots(155.0, CMX, ["GC"])
    assert f.lots == {"GC": 2.0} and f.residual_oz == pytest.approx(-45.0)


def test_margin_cap():
    m = MarginModel({"mcx_pct": 0.1, "comex_pct": 0.1, "usdinr_pct": 0.03,
                     "max_margin_pct_of_equity": 0.5, "max_margin_inr": 1e9})
    legs = m.by_leg(3e7, 3e7, 0)
    assert sum(legs.values()) == pytest.approx(6e6)
    assert m.fits(legs, 2e7) and not m.fits(legs, 1e7)


# ---------------------------------------------------------------------- engine
def _pulse(index, k, length=6, z=2.5):
    s = pd.DataFrame({"z": 0.0}, index=index)
    s.iloc[k:k + length, 0] = z
    return s


def _no_guard(cfg):
    return deep_merge(cfg, {"risk": {"policy_guard": {"enabled": False}}})


def test_signal_executes_on_next_bar(cfg, market):
    f = market.frame
    k = 400
    res = run_backtest(f, _pulse(f.index, k), _no_guard(cfg))
    pos = res.bars["pos_mcx_lots"].to_numpy()
    assert pos[k] == 0 and pos[k + 1] == -3          # decided at k, filled at k+1
    assert res.bars["pnl_mcx"].iloc[k + 1] == 0.0    # filled at that bar's close: no PnL yet
    assert res.trades.iloc[0]["entry_time"] == f.index[k + 1]


def test_attribution_sums_to_net_pnl(cfg, market):
    f = market.frame
    sig = _pulse(f.index, 300, length=200, z=2.5)
    for c in (_no_guard(cfg), deep_merge(_no_guard(cfg), {"sizing": {"fx_hedge": True},
                                                          "execution": {"price": "next_open"}})):
        b = run_backtest(f, sig, c).bars
        attr = b["attr_basis"] + b["attr_duty_step"] + b["attr_fx"] + b["attr_lot_rounding"] \
            - b["cost_trade"] - b["cost_roll"]
        assert np.allclose(attr, b["net_pnl"], atol=1e-6)


def test_pnl_through_roll_matches_difference_adjusted_series(cfg, market):
    f = market.frame
    roll_i = int(np.flatnonzero(f["mcx_roll"].to_numpy())[0])
    k = roll_i - 20
    c = deep_merge(_no_guard(cfg), {"signal_rules": {"max_hold_bars": 10000, "z_stop": 1e9}})
    sig = _pulse(f.index, k, length=60, z=2.5)
    b = run_backtest(f, sig, c).bars
    e, x = k + 1, k + 61                             # entry fill bar; exit decided at k+60, filled k+61
    adj = back_adjust(f["mcx_close"].values, f["mcx_old_close"].values, f["mcx_roll"].values, "difference")
    expected = -3 * 100 * (adj[x] - adj[e])
    assert b["pnl_mcx"].iloc[e + 1:x + 1].sum() == pytest.approx(expected, rel=1e-9)
    assert b["cost_roll"].iloc[roll_i] > 0           # roll costs booked as their own line
