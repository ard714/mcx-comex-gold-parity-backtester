"""Static matplotlib figures for the report.

Colour by identity in a fixed order (validated for colour-vision deficiency):
A blue, B orange, C aqua, A_naive yellow. Every figure has a legend and a table
next to it in the report, so nothing is read from colour alone.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "A_naive": "#f2a600"}
NAMES = {"A": "A  rolling z", "B": "B  Kalman", "C": "C  HMM-gated", "A_naive": "A  constant duty (naive)"}
EVENT = "#6a4ce2"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#f47230", "#efefef", "#257de0"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 110, "font.size": 9, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "axes.titleweight": "bold",
    "axes.titlesize": 10, "axes.titlelocation": "left", "lines.linewidth": 1.4,
})


def _save(fig, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path.name


def _naive_x(idx):
    return idx.tz_localize(None)


def _events(ax, events, label=True):
    for t, name in events:
        ax.axvline(t.tz_localize(None), color=EVENT, lw=1.0, ls="--")
        if label:
            ax.annotate(name, (t.tz_localize(None), 1.0), xycoords=("data", "axes fraction"),
                        xytext=(3, -10), textcoords="offset points", color=EVENT, fontsize=8)


def _end_labels(ax, series: dict):
    """Direct labels at line ends, nudged apart so they never collide."""
    items = sorted(((s.iloc[-1], name, s.index[-1]) for name, s in series.items()), key=lambda t: t[0])
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.045
    placed = []
    for y, name, x in items:
        y_lab = max(y, placed[-1] + gap) if placed else y
        placed.append(y_lab)
        ax.annotate(name, (x, y), xytext=(x + pd.Timedelta(days=8), y_lab), textcoords="data", color=INK,
                    fontsize=8, va="center", ha="left")
    ax.set_xlim(right=ax.get_xlim()[1] + (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.04)


def equity_and_drawdown(st, out: Path, events) -> str:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ends = {}
    for name, res in st.results.items():
        eq = res.bars["equity"].groupby(res.bars.index.tz_localize(None).normalize()).last()
        pnl = (eq - res.initial_capital) / 1e5
        a1.plot(pnl.index, pnl.values, color=SERIES[name], label=NAMES[name])
        ends[name] = pnl
        dd = eq / eq.cummax() - 1
        a2.plot(dd.index, dd.values * 100, color=SERIES[name], label=NAMES[name])
    _end_labels(a1, ends)
    a1.axhline(0, color=AXIS, lw=0.8)
    a1.set_ylabel("cumulative net PnL (Rs lakh)")
    a1.set_title("Out-of-sample equity, net of all costs (walk-forward)")
    a1.legend(loc="upper left", ncol=2)
    a2.set_ylabel("drawdown (%)")
    a2.set_title("Drawdown")
    _events(a1, events)
    _events(a2, events, label=False)
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    return _save(fig, out / "equity_drawdown.png")


def gross_vs_net(st, out: Path) -> str:
    names = list(st.results)
    fig, axes = plt.subplots(1, len(names), figsize=(10, 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        b = st.results[name].bars
        d = b.groupby(b.index.tz_localize(None).normalize())[["gross_pnl", "net_pnl"]].sum().cumsum() / 1e5
        ax.plot(d.index, d["gross_pnl"], color=SERIES[name], ls="--", label="gross")
        ax.plot(d.index, d["net_pnl"], color=SERIES[name], label="net")
        ax.set_title(NAMES[name], fontsize=9)
        ax.legend(loc="upper left", fontsize=8)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].set_ylabel("cum. PnL (Rs lakh)")
    return _save(fig, out / "gross_vs_net.png")


def basis_bands(st, out: Path, events) -> str:
    f = st.market.frame
    sig = st.signals.get("A")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    x = _naive_x(f.index)
    a1.plot(x, f["basis"] * 1e4, color=INK2, lw=0.6, label="basis (duty-aware FV)")
    if sig is not None:
        xs = _naive_x(sig.index)
        zin = sig["z_in"]
        a1.plot(xs, sig["roll_mean"] * 1e4, color=SERIES["A"], lw=1.2, label="rolling mean (model A)")
        a1.fill_between(xs, (sig["roll_mean"] - zin * sig["roll_std"]) * 1e4,
                        (sig["roll_mean"] + zin * sig["roll_std"]) * 1e4,
                        color=SERIES["A"], alpha=0.15, lw=0, label="entry band (± z_in σ)")
    a1.set_ylabel("ln(MCX) − ln(FV)  (bp)")
    a1.set_title("Landed-parity basis with model A entry bands")
    a1.legend(loc="lower left", ncol=3)
    a2.plot(x, f["basis_naive"] * 1e4, color=SERIES["A_naive"], lw=0.8, label="basis vs constant-duty FV")
    a2.plot(x, f["basis"] * 1e4, color=INK2, lw=0.6, label="basis vs duty-aware FV")
    a2.set_ylabel("bp")
    a2.set_title("Naive constant-duty fair value: every duty change becomes a permanent 'dislocation'")
    a2.legend(loc="lower left")
    _events(a1, events)
    _events(a2, events, label=False)
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    return _save(fig, out / "basis_bands.png")


def kalman_states(st, out: Path, events) -> str | None:
    sig = st.signals.get("B")
    if sig is None:
        return None
    x = _naive_x(sig.index)
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True)
    a1.plot(x, sig["beta"], color=SERIES["B"])
    a1.set_title("Kalman β_t (MCX ₹/10g per ₹/oz of COMEX×USDINR), one-step-ahead")
    a1.set_ylabel("β")
    a2.plot(x, sig["alpha"], color=SERIES["B"])
    a2.set_title("Kalman α_t (₹ per 10 g)")
    a2.set_ylabel("α (₹)")
    a3.plot(x, sig["z"], color=SERIES["B"], lw=0.6)
    a3.set_title("Standardised innovation z_t (traded signal)")
    a3.set_ylabel("z")
    a3.set_ylim(-8, 8)
    for a in (a1, a2, a3):
        _events(a, events, label=a is a1)
    for k, fold in st.folds["B"].iterrows():
        a3.axvline(fold["train_end"].tz_localize(None), color=AXIS, lw=0.6)
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    return _save(fig, out / "kalman_states.png")


def hmm_regime(st, out: Path) -> str | None:
    sig = st.signals.get("C")
    if sig is None:
        return None
    x = _naive_x(sig.index)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
    a1.plot(x, sig["basis"] * 1e4, color=INK2, lw=0.6)
    a1.set_title("Basis (bp)")
    a2.fill_between(x, 0, sig["p_mr"], color=SERIES["C"], alpha=0.5, lw=0)
    a2.axhline(float(st.cfg["models"]["C"]["p_threshold"]), color=INK2, ls="--", lw=0.8)
    a2.set_title("Filtered P(mean-reverting regime); entries allowed above the dashed line")
    a2.set_ylim(0, 1)
    truth = st.market.truth
    if truth is not None:
        tr = (truth["basis_regime"] == 0).astype(float).reindex(sig.index, method="ffill")
        a2.plot(x, tr * 0.98, color=INK, lw=0.5, label="true synthetic MR regime")
        a2.legend(loc="lower left")
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    return _save(fig, out / "hmm_regime.png")


def event_panels(st, out: Path) -> list[str]:
    f = st.market.frame
    days = pd.Timedelta(days=float(st.cfg["evaluation"]["event_window_days"]))
    first = min(r.bars.index[0] for r in st.results.values())
    files = []
    for k, ev in enumerate(st.market.duty.changes_between(first, f.index[-1])):
        t0 = ev.switch_time
        lo, hi = t0 - days, t0 + days
        w = f[(f.index >= lo) & (f.index <= hi)]
        fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
        a1.plot(_naive_x(w.index), w["basis"] * 1e4, color=INK, label="duty-aware basis")
        a1.plot(_naive_x(w.index), w["basis_naive"] * 1e4, color=SERIES["A_naive"], label="constant-duty basis")
        a1.set_title(f"Event: duty change {ev.label}")
        a1.set_ylabel("bp")
        a1.legend(loc="best")
        for name, sig in st.signals.items():
            z = sig["z"][(sig.index >= lo) & (sig.index <= hi)]
            a2.plot(_naive_x(z.index), z.clip(-15, 15), color=SERIES[name], label=NAMES[name], lw=1.0)
        a2.set_title("Model z-scores (clipped at ±15)")
        a2.legend(loc="best", ncol=2, fontsize=8)
        for name, res in st.results.items():
            b = res.bars[(res.bars.index >= lo) & (res.bars.index <= hi)]
            alt = st.results_alt[name].bars.loc[b.index]
            a3.plot(_naive_x(b.index), b["net_pnl"].cumsum() / 1e5, color=SERIES[name], label=f"{name} guard on")
            a3.plot(_naive_x(b.index), alt["net_pnl"].cumsum() / 1e5, color=SERIES[name], ls=":",
                    label=f"{name} guard off")
        a3.set_title("Cumulative net PnL in window (Rs lakh): solid = policy guard on, dotted = off")
        a3.legend(loc="best", ncol=4, fontsize=7)
        for a in (a1, a2, a3):
            _events(a, [(t0, "")], label=False)
        a3.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        files.append(_save(fig, out / f"event_{k}_{t0:%Y%m%d}.png"))
    return files


def heatmap(st, out: Path) -> str | None:
    h = st.heatmap
    if h is None:
        return None
    v = h.to_numpy(float)
    lim = max(np.nanmax(np.abs(v)), 0.1)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    im = ax.imshow(v, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(h.shape[1]), [f"{c:g}" for c in h.columns])
    ax.set_yticks(range(h.shape[0]), [str(i) for i in h.index])
    ax.set_xlabel("z_in")
    ax.set_ylabel("lookback (bars)")
    ax.grid(False)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if np.isfinite(v[i, j]):
                ax.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center", color=INK, fontsize=8)
    ax.set_title("Model A net Sharpe, fixed parameters (OOS period)")
    fig.colorbar(im, ax=ax, label="Sharpe")
    return _save(fig, out / "heatmap.png")


def cost_curve(st, out: Path) -> str | None:
    c = st.cost_curve
    if c is None:
        return None
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for name in c.columns:
        ax.plot(c.index, c[name], color=SERIES[name], marker="o", ms=5, label=NAMES[name])
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.axvline(1.0, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("cost multiplier (1.0 = config rates)")
    ax.set_ylabel("net Sharpe")
    ax.set_title("Cost sensitivity")
    ax.legend(loc="best")
    return _save(fig, out / "cost_sensitivity.png")


def attribution_bars(st, out: Path) -> str:
    a = st.attribution.drop(index="net PnL") / 1e5
    fig, ax = plt.subplots(figsize=(8, 3.8))
    names = list(a.columns)
    width = 0.8 / len(names)
    y = np.arange(len(a.index))
    for k, name in enumerate(names):
        ax.barh(y + k * width, a[name], height=width * 0.9, color=SERIES[name], label=NAMES[name])
    ax.set_yticks(y + width * (len(names) - 1) / 2, a.index)
    ax.invert_yaxis()
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("Rs lakh")
    ax.set_title("PnL attribution (OOS, policy guard as configured)")
    ax.legend(loc="best", fontsize=8)
    return _save(fig, out / "attribution.png")
