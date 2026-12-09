"""Full study: walk-forward every model, then event study and robustness checks."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..backtest.engine import BacktestResult, run_backtest
from ..backtest.metrics import attribution, bootstrap_sharpe, compute_metrics, daily_returns, sharpe
from ..backtest.walkforward import walk_forward
from ..data.pipeline import Market, build_market
from ..models.base import SignalRules
from ..models.zscore import ZScoreModel

log = logging.getLogger(__name__)


@dataclass
class Study:
    cfg: dict
    market: Market
    signals: dict = field(default_factory=dict)
    folds: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)        # guard as configured
    results_alt: dict = field(default_factory=dict)    # guard toggled the other way
    metrics: pd.DataFrame | None = None
    attribution: pd.DataFrame | None = None
    bootstrap: pd.DataFrame | None = None
    events: pd.DataFrame | None = None
    heatmap: pd.DataFrame | None = None
    cost_curve: pd.DataFrame | None = None
    timings: dict = field(default_factory=dict)


def _hedge_mode(name: str, cfg: dict) -> str:
    mode = cfg["sizing"].get("hedge_mode", "value")
    return mode if (mode != "model" or name == "B") else "value"


def run_study(cfg: dict, robustness: bool = True, market: Market | None = None) -> Study:
    t0 = time.time()
    mkt = market or build_market(cfg)
    st = Study(cfg, mkt)
    st.timings["market"] = time.time() - t0
    f = mkt.frame
    guard_on = bool(cfg["risk"]["policy_guard"].get("enabled", True))
    for name in cfg["run"]["models"]:
        t = time.time()
        sig, folds = walk_forward(f, name, cfg)
        oos = f.loc[sig.index]
        kw = dict(label=name, duty_table=mkt.duty, hedge_mode=_hedge_mode(name, cfg))
        st.signals[name], st.folds[name] = sig, folds
        st.results[name] = run_backtest(oos, sig, cfg, guard_enabled=guard_on, **kw)
        st.results_alt[name] = run_backtest(oos, sig, cfg, guard_enabled=not guard_on, **kw)
        st.timings[f"model_{name}"] = time.time() - t
        log.info("model %s done in %.1fs", name, time.time() - t)

    rows, attr, boot = [], {}, []
    for name in st.results:
        for guard, res in ((guard_on, st.results[name]), (not guard_on, st.results_alt[name])):
            rows.append({"model": name, "policy_guard": "on" if guard else "off", **compute_metrics(res)})
        attr[name] = attribution(st.results[name])
        b = cfg["evaluation"]["bootstrap"]
        r = daily_returns(st.results[name].bars, "equity", st.results[name].initial_capital)
        boot.append({"model": name, **bootstrap_sharpe(r, int(b["n"]), int(b["block_days"]),
                                                       int(cfg["run"].get("seed", 0)))})
    st.metrics = pd.DataFrame(rows)
    st.attribution = pd.DataFrame(attr)
    st.bootstrap = pd.DataFrame(boot)
    st.events = event_study(st)
    if robustness:
        t = time.time()
        st.heatmap = param_heatmap(st)
        st.cost_curve = cost_sensitivity(st)
        st.timings["robustness"] = time.time() - t
    st.timings["total"] = time.time() - t0
    return st


# ------------------------------------------------------------------ event study
def event_study(st: Study) -> pd.DataFrame:
    f = st.market.frame
    first = min(r.bars.index[0] for r in st.results.values())
    last = f.index[-1]
    days = pd.Timedelta(days=float(st.cfg["evaluation"]["event_window_days"]))
    rows = []
    for ev in st.market.duty.changes_between(first, last):
        t0 = ev.switch_time
        pre = f[(f.index >= t0 - pd.Timedelta(days=5)) & (f.index < t0)]
        post = f[(f.index >= t0) & (f.index < t0 + pd.Timedelta(days=5))]
        base = {"event": ev.label, "time": t0,
                "basis_pre_5d_bp": pre["basis"].mean() * 1e4, "basis_post_5d_bp": post["basis"].mean() * 1e4,
                "naive_basis_pre_5d_bp": pre["basis_naive"].mean() * 1e4,
                "naive_basis_post_5d_bp": post["basis_naive"].mean() * 1e4}
        for name, res in st.results.items():
            alt = st.results_alt[name]
            win = (res.bars.index >= t0 - days) & (res.bars.index <= t0 + days)
            sig = st.signals[name]["z"]
            zw = sig[(sig.index >= t0 - days) & (sig.index <= t0 + days)]
            tr = res.trades
            n_tr = int(((tr["entry_time"] >= t0 - days) & (tr["entry_time"] <= t0 + days)).sum()) if len(tr) else 0
            rows.append({**base, "model": name,
                         "max_abs_z": float(zw.abs().max()) if len(zw) else np.nan,
                         "pnl_guard_cfg_inr": float(res.bars.loc[win, "net_pnl"].sum()),
                         "pnl_guard_toggled_inr": float(alt.bars.loc[win, "net_pnl"].sum()),
                         "trades_entered": n_tr})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- robustness
def param_heatmap(st: Study) -> pd.DataFrame:
    """Model A Sharpe over (z_in x lookback) with fixed parameters on the OOS period.
    Not walk-forward: this shows how sensitive the result is to the choice, it is
    not a way to pick parameters."""
    cfg, f = st.cfg, st.market.frame
    ev = cfg["evaluation"]["heatmap"]
    oos_idx = st.results[next(iter(st.results))].bars.index
    rules = SignalRules.from_config(cfg["signal_rules"])
    out = pd.DataFrame(index=ev["lookback"], columns=ev["z_in"], dtype=float)
    out.index.name, out.columns.name = "lookback_bars", "z_in"
    for lb in ev["lookback"]:
        sc = ZScoreModel({"lookback": int(lb)}, rules).score(f).loc[oos_idx]
        for zin in ev["z_in"]:
            if zin >= rules.z_stop:
                continue
            res = run_backtest(f.loc[oos_idx], sc.assign(z_in=float(zin)), cfg, duty_table=st.market.duty)
            out.loc[lb, zin] = sharpe(daily_returns(res.bars, "equity", res.initial_capital))
    return out


def cost_sensitivity(st: Study) -> pd.DataFrame:
    cfg, f = st.cfg, st.market.frame
    mults = cfg["evaluation"]["cost_multipliers"]
    guard_on = bool(cfg["risk"]["policy_guard"].get("enabled", True))
    out = pd.DataFrame(index=pd.Index(mults, name="cost_multiplier"), dtype=float)
    for name, sig in st.signals.items():
        if name == "A_naive":
            continue
        vals = []
        for m in mults:
            res = run_backtest(f.loc[sig.index], sig, cfg, cost_multiplier=float(m), guard_enabled=guard_on,
                               duty_table=st.market.duty, hedge_mode=_hedge_mode(name, cfg))
            vals.append(sharpe(daily_returns(res.bars, "equity", res.initial_capital)))
        out[name] = vals
    return out
