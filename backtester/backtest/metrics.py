"""Performance metrics. Returns are daily (IST trading day) on equity, rf = 0."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import BacktestResult

DAYS = 252


def daily_equity(bars: pd.DataFrame, col: str = "equity", capital: float | None = None) -> pd.Series:
    eq = bars[col].groupby(bars.index.tz_localize(None).normalize()).last()
    if capital is not None:
        eq = pd.concat([pd.Series([capital], index=[eq.index[0] - pd.Timedelta(days=1)]), eq])
    return eq


def daily_returns(bars: pd.DataFrame, col: str = "equity", capital: float | None = None) -> pd.Series:
    return daily_equity(bars, col, capital).pct_change().dropna()


def sharpe(r: pd.Series | np.ndarray) -> float:
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / sd * np.sqrt(DAYS)) if sd > 0 else 0.0


def sortino(r) -> float:
    r = np.asarray(r, dtype=float)
    dn = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    return float(r.mean() / dn * np.sqrt(DAYS)) if dn > 0 else 0.0


def max_drawdown(eq: pd.Series) -> float:
    return float((eq / eq.cummax() - 1.0).min())


def compute_metrics(res: BacktestResult) -> dict:
    b, cap = res.bars, res.initial_capital
    eq = daily_equity(b, "equity", cap)
    geq = daily_equity(b, "gross_equity", cap)
    r, gr = eq.pct_change().dropna(), geq.pct_change().dropna()
    years = max(len(r) / DAYS, 1e-9)
    cagr = (eq.iloc[-1] / cap) ** (1 / years) - 1 if eq.iloc[-1] > 0 else -1.0
    mdd = max_drawdown(eq)
    tr = res.trades
    gross, costs = b["gross_pnl"].sum(), b["costs"].sum()
    return {
        "net_pnl_inr": float(b["net_pnl"].sum()),
        "gross_pnl_inr": float(gross),
        "costs_inr": float(costs),
        "cagr": float(cagr),
        "ann_vol": float(r.std(ddof=1) * np.sqrt(DAYS)),
        "sharpe": sharpe(r),
        "gross_sharpe": sharpe(gr),
        "sortino": sortino(r),
        "max_drawdown": mdd,
        "calmar": float(cagr / abs(mdd)) if mdd < 0 else np.nan,
        "n_trades": int(len(tr)),
        "hit_rate": float((tr["net_pnl"] > 0).mean()) if len(tr) else np.nan,
        "avg_hold_hours": float(tr["hours_held"].mean()) if len(tr) else np.nan,
        "avg_trade_net_inr": float(tr["net_pnl"].mean()) if len(tr) else np.nan,
        "turnover_x_capital_pa": float(b["traded_notional"].sum() / cap / years),
        "cost_drag_pct_of_gross": float(costs / gross) if gross > 0 else np.nan,
        "time_in_market": float((b["pos_mcx_lots"] != 0).mean()),
        "max_margin_inr": float((b["margin_mcx"] + b["margin_comex"] + b["margin_usdinr"]).max()),
        "years": float(years),
    }


def attribution(res: BacktestResult) -> pd.Series:
    b = res.bars
    s = pd.Series({
        "basis convergence": b["attr_basis"].sum(),
        "duty step": b["attr_duty_step"].sum(),
        "FX (USDINR)": b["attr_fx"].sum(),
        "lot-rounding residual": b["attr_lot_rounding"].sum(),
        "trading costs": -b["cost_trade"].sum(),
        "roll costs": -b["cost_roll"].sum(),
    })
    s["net PnL"] = s.sum()
    return s


def bootstrap_sharpe(r: pd.Series, n: int = 2000, block: int = 5, seed: int = 0,
                     alpha: float = 0.05) -> dict:
    """Moving-block bootstrap of the daily Sharpe ratio (keeps short-range autocorrelation)."""
    x = np.asarray(r, dtype=float)
    m = len(x)
    if m < block * 2:
        return {"sharpe": sharpe(x), "lo": np.nan, "hi": np.nan, "p_le_0": np.nan}
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(m / block))
    starts = rng.integers(0, m - block + 1, size=(n, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n, -1)[:, :m]
    s = x[idx]
    sd = s.std(axis=1, ddof=1)
    sh = np.where(sd > 0, s.mean(axis=1) / sd * np.sqrt(DAYS), 0.0)
    return {"sharpe": sharpe(x), "lo": float(np.quantile(sh, alpha / 2)),
            "hi": float(np.quantile(sh, 1 - alpha / 2)), "p_le_0": float((sh <= 0).mean())}
