"""Run the real-data studies and the extra analyses used in the LaTeX report.

    python scripts/real_data_analysis.py            # needs data/real/* (scripts/fetch_real_data.py)

Writes:
    docs/real_daily/     full report (walk-forward, event study, robustness)
    docs/real_hourly/    full report
    docs/real_analysis/  basis statistics, duty verification, asynchrony study, figures
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtester.backtest.engine import run_backtest  # noqa: E402
from backtester.backtest.metrics import compute_metrics  # noqa: E402
from backtester.config import load_config  # noqa: E402
from backtester.data.pipeline import build_market  # noqa: E402
from backtester.models.base import SignalRules  # noqa: E402
from backtester.models.zscore import ZScoreModel  # noqa: E402
from backtester.reports import plots  # noqa: E402
from backtester.reports.evaluation import run_study  # noqa: E402
from backtester.reports.report import write_report  # noqa: E402

OUT = ROOT / "docs" / "real_analysis"


def daily_basis(frame: pd.DataFrame, col: str = "basis") -> pd.Series:
    return frame[col].groupby(frame.index.tz_localize(None).normalize()).last()


def basis_stats(name: str, b: pd.Series) -> dict:
    """Mean reversion diagnostics on the DAILY basis (last snapshot of each day)."""
    b = b.dropna()
    db = b.diff().dropna()
    x, y = b.shift(1).dropna(), b.iloc[1:]
    phi = float(np.polyfit(x.values, y.values, 1)[0])
    hl = float(np.log(0.5) / np.log(phi)) if 0 < phi < 1 else np.inf
    out = {"dataset": name, "days": len(b), "mean_bp": b.mean() * 1e4, "std_bp": b.std() * 1e4,
           "daily_change_std_bp": db.std() * 1e4, "ar1_phi": phi, "half_life_days": hl,
           "lag1_autocorr_of_changes": float(db.autocorr(1)),
           "variance_ratio_5d": float(b.diff(5).dropna().var() / (5 * db.var()))}
    try:
        from statsmodels.tsa.stattools import adfuller
        adf = adfuller(b.values, regression="c", autolag="AIC")
        out.update(adf_stat=float(adf[0]), adf_pvalue=float(adf[1]))
    except Exception:          # statsmodels optional
        out.update(adf_stat=np.nan, adf_pvalue=np.nan)
    return out


def duty_verification(m) -> pd.DataFrame:
    """For each duty change: how far did the constant-duty basis jump across the
    event, vs the jump the duty table implies? Close agreement supports the table row."""
    f = m.frame
    rows = []
    prev = None
    for r in m.duty.rows:
        if prev is not None and f.index[0] < r.switch_time <= f.index[-1]:
            before = f[f.index < r.switch_time]
            after = f[f.index >= r.switch_time]
            if len(before) and len(after) > 5:
                implied = np.log1p(r.total) - np.log1p(prev.total)
                naive = f["basis_naive"]
                d1 = naive[after.index[0]] - naive[before.index[-1]]
                pre5 = naive[before.index[-5:]].mean()
                post5 = naive[after.index[:5]].mean()
                post_far = naive[after.index[5:25]].mean() if len(after) > 25 else np.nan
                aware = f["basis"]
                rows.append({"event": str(r.effective.date()), "old_duty": prev.total, "new_duty": r.total,
                             "implied_jump_bp": implied * 1e4,
                             "observed_jump_1bar_bp": d1 * 1e4,
                             "observed_jump_5bar_avg_bp": (post5 - pre5) * 1e4,
                             "observed_jump_6_25bar_avg_bp": (post_far - pre5) * 1e4,
                             "passthrough_1bar": d1 / implied,
                             "passthrough_5bar": (post5 - pre5) / implied,
                             "duty_aware_basis_change_5bar_bp": (aware[after.index[:5]].mean()
                                                                  - aware[before.index[-5:]].mean()) * 1e4})
        prev = r
    return pd.DataFrame(rows)


XAU_1H = {"path": "data/real/xauusd_1h.csv", "format": "generic", "tz": "UTC", "timestamp_convention": "end",
          "bar_minutes": 60, "single_series": True, "price_scale": 1.0}
INR_1H = {"path": "data/real/usdinr_1h.csv", "format": "generic", "tz": "UTC", "timestamp_convention": "end",
          "bar_minutes": 60}


def _xau_window() -> tuple[str, str]:
    x = pd.read_csv(ROOT / XAU_1H["path"], usecols=[0])
    t = pd.to_datetime(x.iloc[:, 0], utc=True)
    s = (t.min() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    e = (t.max() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return s, e


def asynchrony_study(cfg_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The daily 15:30 IST strategy on one window, three ways:
    (1) async: GLD close (previous US session) + Yahoo daily USD/INR (previous UTC day),
    (2) FX aligned: GLD close + USD/INR hourly bar ending 15:30 IST,
    (3) fully aligned: XAU/USD and USD/INR hourly bars both ending 15:30 IST.
    The domestic leg (GOLDBEES close at 15:30 IST) is identical in all three, so any
    difference in the basis is pure timing error of the international legs."""
    from backtester.config import deep_merge
    start, end = _xau_window()
    variants = {
        "async (GLD prev close, daily FX)": {},
        "FX aligned (GLD prev close, FX 15:30)": {
            "data": {"files": {"usdinr": INR_1H}}, "alignment": {"max_staleness": {"usdinr": "60min"}}},
        "fully aligned (XAU and FX at 15:30)": {
            "data": {"files": {"usdinr": INR_1H, "comex": XAU_1H}},
            "alignment": {"max_staleness": {"usdinr": "60min", "comex": "60min"}}},
    }
    rows, bases = [], {}
    for name, over in variants.items():
        cfg = load_config(cfg_path, deep_merge({"data": {"start": start, "end": end}}, over))
        m = build_market(cfg)
        f = m.frame
        bases[name] = f["basis"]
        rules = SignalRules.from_config(cfg["signal_rules"])
        res = {}
        for lb in (20, 40, 60):
            sig = ZScoreModel({"lookback": lb}, rules).score(f)
            res[lb] = compute_metrics(run_backtest(f, sig, cfg, duty_table=m.duty))
        b = f["basis"]
        db = b.diff().dropna()
        rows.append({"variant": name, "days": len(f), "basis_change_std_bp": db.std() * 1e4,
                     "lag1_autocorr_of_changes": float(db.autocorr(1)),
                     "sharpe_lb20": res[20]["sharpe"], "sharpe_lb40": res[40]["sharpe"],
                     "sharpe_lb60": res[60]["sharpe"],
                     "net_pnl_inr_lb40": res[40]["net_pnl_inr"], "n_trades_lb40": res[40]["n_trades"],
                     "hit_rate_lb40": res[40]["hit_rate"]})
    names = list(bases)
    ref = bases[names[-1]]
    errs = {}
    for n in names[:-1]:
        common = bases[n].index.intersection(ref.index)
        e = (bases[n][common] - ref[common])
        errs[n] = (e - e.mean()) * 1e4             # levels differ by the calibration constant
    out = pd.DataFrame(rows)
    out["timing_error_std_bp"] = [errs[n].std() if n in errs else 0.0 for n in out["variant"]]
    out["timing_error_ac1"] = [float(errs[n].autocorr(1)) if n in errs else np.nan for n in out["variant"]]
    out["window"] = f"{start} to {end}"
    err_frame = pd.DataFrame(errs)
    return out, err_frame


def drift_check(m) -> dict:
    """Linear trend of the daily basis after 2014. Both legs are ETFs: GOLDBEES loses its
    expense ratio (~0.8-1.0 %/yr, verify) against gold, GLD loses 0.40 %/yr, so with fixed
    conversion constants the basis should drift by about -(TER_goldbees - TER_gld)."""
    b = daily_basis(m.frame).dropna()
    b = b[b.index >= "2015-01-01"]
    t = np.asarray((b.index - b.index[0]).days, dtype=float) / 365.25
    slope, icpt = np.polyfit(t, b.values, 1)
    resid = b.values - (slope * t + icpt)
    return {"from": str(b.index[0].date()), "to": str(b.index[-1].date()), "slope_bp_per_year": slope * 1e4,
            "expected_bp_per_year_lo": -(1.00 - 0.40) * 100, "expected_bp_per_year_hi": -(0.80 - 0.40) * 100,
            "resid_std_bp": resid.std() * 1e4, "raw_std_bp": b.std() * 1e4}


def long_history_figure(m, path: Path):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    f = m.frame
    x = f.index.tz_localize(None)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    a1.plot(x, f["basis"] * 1e4, color=plots.INK, lw=0.7, label="vs duty-aware fair value")
    a1.set_title("Real data: GOLDBEES vs landed parity of XAU/USD × USD/INR (daily, 15:30 IST)")
    a1.set_ylabel("basis (bp, relative level)")
    a1.legend(loc="lower left")
    a2.plot(x, f["basis_naive"] * 1e4, color=plots.SERIES["A_naive"], lw=0.7, label="vs constant-duty fair value")
    a2.set_ylabel("bp")
    a2.set_title("Same basis with a constant duty: each duty change is a level shift")
    a2.legend(loc="lower left")
    for r in m.duty.changes_between(f.index[0], f.index[-1]):
        for a in (a1, a2):
            a.axvline(r.switch_time.tz_localize(None), color=plots.EVENT, lw=0.9, ls="--")
        a1.annotate(f"{r.total * 100:g}%", (r.switch_time.tz_localize(None), 1.0), xycoords=("data", "axes fraction"),
                    xytext=(3, -10), textcoords="offset points", color=plots.EVENT, fontsize=8)
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def asynchrony_figure(err: pd.DataFrame, path: Path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    colors = [plots.SERIES["A"], plots.SERIES["C"]]
    lim = float(np.nanpercentile(np.abs(err.values), 99.5))
    bins = np.linspace(-lim, lim, 61)
    for c, col in zip(colors, err.columns):
        ax.hist(err[col].dropna().values, bins=bins, color=c, alpha=0.6, label=f"{col}: sd {err[col].std():.0f} bp")
    ax.set_xlabel("basis error vs fully aligned snapshot (demeaned), bp")
    ax.set_ylabel("days")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Timing error of the asynchronous daily basis")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["real_hourly", "real_daily"])
    ap.add_argument("--skip-async", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stats = []
    syn_cfg = load_config(ROOT / "configs" / "gold_spread.yaml")
    stats.append(basis_stats("synthetic (30-min, generator)", daily_basis(build_market(syn_cfg).frame)))

    for name in args.runs:
        cfg = load_config(ROOT / "configs" / f"{name}.yaml")
        print(f"== {name}", flush=True)
        st = run_study(cfg, robustness=True)
        write_report(st, ROOT / "docs" / name)
        print(st.metrics[["model", "policy_guard", "net_pnl_inr", "sharpe", "gross_sharpe", "n_trades"]]
              .to_string(index=False), flush=True)
        stats.append(basis_stats(f"{name.replace('_', ' ')} (GOLDBEES proxy)", daily_basis(st.market.frame)))
        info = pd.Series(st.market.info, name=name)
        info.to_csv(OUT / f"info_{name}.csv")
        if name == "real_daily":
            duty_verification(st.market).to_csv(OUT / "duty_verification.csv", index=False)
            long_history_figure(st.market, OUT / "real_daily_basis_history.png")
            pd.Series(drift_check(st.market)).to_csv(OUT / "drift_check.csv")
        else:
            duty_verification(st.market).to_csv(OUT / "duty_verification_hourly.csv", index=False)

    pd.DataFrame(stats).to_csv(OUT / "basis_stats.csv", index=False)
    if args.skip_async:
        return 0
    asy, err = asynchrony_study(ROOT / "configs" / "real_daily.yaml")
    asy.to_csv(OUT / "asynchrony.csv", index=False)
    asynchrony_figure(err, OUT / "asynchrony_error.png")
    print(pd.read_csv(OUT / "basis_stats.csv").to_string())
    print(pd.read_csv(OUT / "duty_verification.csv").to_string())
    print(asy.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
