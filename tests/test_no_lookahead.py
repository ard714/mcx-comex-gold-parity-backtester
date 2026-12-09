"""Perturbing data after time T must not change anything at or before T.

The whole pipeline is re-run on perturbed RAW data (alignment, rolls, fair
value, walk-forward fitting, every model, the engine), so a leak anywhere shows up.
"""
import numpy as np
import pandas as pd
import pytest

from backtester.backtest.engine import run_backtest
from backtester.backtest.walkforward import walk_forward
from backtester.data.continuous import back_adjust
from backtester.data.pipeline import build_market, load_raw
from backtester.models.fair_value import log_basis
from backtester.models.zscore import rolling_z

T = pd.Timestamp("2024-08-15 15:00", tz="Asia/Kolkata")


@pytest.fixture(scope="module")
def raw_pair(cfg):
    raw, truth = load_raw(cfg)
    rng = np.random.default_rng(99)
    pert = {}
    for k, df in raw.items():
        d = df.copy()
        after = d["timestamp"] > T.tz_convert("UTC")
        shock = np.exp(rng.normal(0, 0.03, after.sum()))
        for c in ("open", "high", "low", "close"):
            d.loc[after, c] = d.loc[after, c].to_numpy() * shock
        pert[k] = d
    return build_market(cfg, raw, truth), build_market(cfg, pert, truth)


def _same_upto(a: pd.Series, b: pd.Series) -> bool:
    a, b = a[a.index <= T], b[b.index <= T]
    return a.index.equals(b.index) and np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)


def test_perturbation_really_changes_the_future(raw_pair):
    m0, m1 = raw_pair
    assert not np.allclose(m0.frame.loc[m0.frame.index > T, "basis"], m1.frame.loc[m1.frame.index > T, "basis"])


def test_market_frame_unchanged_before_T(raw_pair):
    m0, m1 = raw_pair
    for c in ("mcx_close", "cmx_close", "fx_close", "mcx_open", "fv", "basis", "basis_naive", "hedge_value"):
        assert _same_upto(m0.frame[c], m1.frame[c]), c


@pytest.mark.parametrize("model", ["A", "A_naive", "B", "C"])
def test_signals_and_pnl_unchanged_before_T(cfg, raw_pair, model):
    from backtester.config import deep_merge
    c = deep_merge(cfg, {"models": {"A": {"optimize": True, "grid": {"lookback": [100, 150], "z_in": [1.5, 2.0]}}}})
    m0, m1 = raw_pair
    s0, f0 = walk_forward(m0.frame, model, c)
    s1, f1 = walk_forward(m1.frame, model, c)
    assert _same_upto(s0["z"], s1["z"])
    if "regime_ok" in s0:
        assert _same_upto(s0["regime_ok"].astype(float), s1["regime_ok"].astype(float))
    if "hedge_oz_per_g" in s0:
        assert _same_upto(s0["hedge_oz_per_g"], s1["hedge_oz_per_g"])
    oos0, oos1 = m0.frame.loc[s0.index], m1.frame.loc[s1.index]
    r0 = run_backtest(oos0, s0, c, duty_table=m0.duty, hedge_mode="model")
    r1 = run_backtest(oos1, s1, c, duty_table=m1.duty, hedge_mode="model")
    for col in ("equity", "pos_mcx_lots", "pos_comex_oz", "cost_trade"):
        assert _same_upto(r0.bars[col], r1.bars[col]), col


def test_detector_catches_a_real_leak(raw_pair):
    """Negative control: a basis built on back-adjusted prices (which embed roll
    gaps from the future) must FAIL the same check."""
    m0, m1 = raw_pair

    def leaky_z(m):
        f = m.frame
        adj = back_adjust(f["mcx_close"].values, f["mcx_old_close"].values, f["mcx_roll"].values, "difference")
        return rolling_z(pd.Series(log_basis(adj, f["fv"]), index=f.index), 100)["z"]

    assert not _same_upto(leaky_z(m0), leaky_z(m1))
