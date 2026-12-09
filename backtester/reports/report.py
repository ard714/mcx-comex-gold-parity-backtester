"""Write the study to disk as Markdown + HTML (same content), figures and CSVs."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .evaluation import Study

PCT = {"cagr", "ann_vol", "max_drawdown", "hit_rate", "cost_drag_pct_of_gross", "time_in_market"}


def _fmt(v, col: str = "") -> str:
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "–"
        if col in PCT:
            return f"{v:.1%}"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.2f}"
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d %H:%M")
    return str(v)


def _table_rows(df: pd.DataFrame, index: bool):
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    rows = [[_fmt(v, str(c)) for c, v in zip(d.columns, r)] for r in d.itertuples(index=False)]
    return cols, rows


class Doc:
    def __init__(self):
        self.blocks = []

    def h(self, level, text):
        self.blocks.append(("h", level, text))

    def p(self, text):
        self.blocks.append(("p", text))

    def table(self, df, index=False):
        self.blocks.append(("table", df, index))

    def img(self, name, alt):
        if name:
            self.blocks.append(("img", name, alt))

    def markdown(self) -> str:
        out = []
        for b in self.blocks:
            if b[0] == "h":
                out.append("#" * b[1] + " " + b[2])
            elif b[0] == "p":
                out.append(b[1])
            elif b[0] == "table":
                cols, rows = _table_rows(b[1], b[2])
                out.append("| " + " | ".join(cols) + " |")
                out.append("|" + "|".join("---" for _ in cols) + "|")
                out += ["| " + " | ".join(r) + " |" for r in rows]
            elif b[0] == "img":
                out.append(f"![{b[2]}](figures/{b[1]})")
            out.append("")
        return "\n".join(out)

    def html(self, title: str) -> str:
        css = ("body{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:1100px;margin:2em auto;"
               "color:#191919;line-height:1.45;padding:0 1em}table{border-collapse:collapse;font-size:13px;"
               "margin:.5em 0 1.2em}th,td{border-bottom:1px solid #e7e7e7;padding:4px 8px;text-align:right}"
               "th{color:#666;font-weight:600}td:first-child,th:first-child{text-align:left}"
               "img{max-width:100%;border:1px solid #e7e7e7}code{background:#f4f4f4;padding:1px 4px}"
               ".warn{background:#fff4e0;border-left:4px solid #f2a600;padding:.6em 1em}")
        out = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
               f"<style>{css}</style></head><body>"]
        for b in self.blocks:
            if b[0] == "h":
                out.append(f"<h{b[1]}>{html.escape(b[2])}</h{b[1]}>")
            elif b[0] == "p":
                t = html.escape(b[1])
                cls = " class='warn'" if b[1].startswith("> ") else ""
                out.append(f"<p{cls}>{_inline(t.lstrip('&gt; '))}</p>")
            elif b[0] == "table":
                cols, rows = _table_rows(b[1], b[2])
                out.append("<table><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cols) + "</tr>")
                out += ["<tr>" + "".join(f"<td>{html.escape(v)}</td>" for v in r) + "</tr>" for r in rows]
                out.append("</table>")
            elif b[0] == "img":
                out.append(f"<p><img src='figures/{b[1]}' alt='{html.escape(b[2])}'></p>")
        out.append("</body></html>")
        return "\n".join(out)


def _inline(t: str) -> str:
    import re
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", t)


def write_report(st: Study, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    cfg, f = st.cfg, st.market.frame
    first = min(r.bars.index[0] for r in st.results.values())
    events = [(r.switch_time, f"duty → {r.total * 100:g}%") for r in st.market.duty.changes_between(f.index[0], f.index[-1])]
    guard_on = bool(cfg["risk"]["policy_guard"].get("enabled", True))

    d = Doc()
    d.h(1, f"Gold landed-parity spread: {cfg['run']['name']}")
    if cfg["data"]["source"] == "synthetic":
        d.p("> **SYNTHETIC DATA.** These numbers come from the built-in generator, whose basis is mean-reverting "
            "by construction. They test the machinery, not the strategy. Nothing here says the trade works on "
            "real MCX/COMEX prices.")
    d.p(f"Sample {f.index[0]:%Y-%m-%d} to {f.index[-1]:%Y-%m-%d}; {len(f):,} aligned "
        f"{cfg['alignment'].get('freq', 'daily')} snapshot bars (IST). Out-of-sample (walk-forward) from "
        f"{first:%Y-%m-%d}: {cfg['walk_forward']['train_months']}-month {cfg['walk_forward']['window']} training "
        f"windows, {cfg['walk_forward']['test_months']}-month test windows. Execution at the "
        f"{cfg['execution']['price'].replace('_', ' ')} after the signal bar. Policy guard as configured: "
        f"**{'on' if guard_on else 'off'}**.")
    dr = st.market.info.get("dropped_by_reason", {})
    d.p("Alignment dropped " + f"{st.market.info['dropped_bars']:,} of {st.market.info['grid_bars']:,} grid bars"
        + (": " + ", ".join(f"{k} {v:,}" for k, v in dr.items()) if dr else "") + ". Nothing is forward-filled "
        f"beyond the staleness limits {cfg['alignment']['max_staleness']}.")

    d.h(2, "1. Headline metrics")
    cols = ["model", "policy_guard", "net_pnl_inr", "costs_inr", "cagr", "ann_vol", "sharpe", "gross_sharpe",
            "sortino", "max_drawdown", "calmar", "n_trades", "hit_rate", "avg_hold_hours",
            "turnover_x_capital_pa", "cost_drag_pct_of_gross", "time_in_market"]
    d.table(st.metrics[cols])
    d.p("Sharpe/Sortino from daily returns on equity (rf = 0, 252 days). Capital "
        f"Rs {cfg['sizing']['initial_capital_inr']:,.0f}; {cfg['sizing']['mcx_lots']} × "
        f"{cfg['sizing']['mcx_contract']} lots per signal, hedged with {', '.join(cfg['sizing']['comex_contracts'])} "
        f"({cfg['sizing']['hedge_mode']} hedge){', plus USDINR futures' if cfg['sizing'].get('fx_hedge') else ''}. "
        "Cost drag = total costs / gross PnL.")
    d.table(st.bootstrap.rename(columns={"lo": "sharpe_95ci_lo", "hi": "sharpe_95ci_hi", "p_le_0": "P(sharpe<=0)"}))
    d.p(f"Moving-block bootstrap of daily returns ({cfg['evaluation']['bootstrap']['n']} resamples, "
        f"{cfg['evaluation']['bootstrap']['block_days']}-day blocks).")
    d.img(plots.equity_and_drawdown(st, figs, events), "equity and drawdown")
    d.img(plots.gross_vs_net(st, figs), "gross vs net")

    d.h(2, "2. PnL attribution (INR)")
    d.table(st.attribution, index=True)
    d.p("basis convergence = MCX leg + ideal (fractional) COMEX hedge, net of the FX and duty pieces; "
        "duty step = MCX notional × Δln(1+duty) at a duty change; FX = MCX notional × USDINR return "
        "(plus the USDINR hedge leg if enabled); lot-rounding residual = PnL of the gap between the integer-lot "
        "COMEX hedge and the ideal hedge; roll costs = fees + slippage of rolling open positions on both legs.")
    ds = st.attribution.loc["duty step"]
    if (ds.abs() > 0).any():
        parts = [f"{n}: duty step Rs {ds[n]:,.0f} = {ds[n] / st.attribution.loc['net PnL', n]:.0%} of net; "
                 f"net excluding it Rs {st.attribution.loc['net PnL', n] - ds[n]:,.0f}"
                 for n in st.attribution.columns if abs(st.attribution.loc['net PnL', n]) > 0]
        d.p("**Duty-step PnL is luck, not edge.** It comes from happening to hold MCX through a duty change "
            "(the hedge cannot cover a domestic tax change). " + "; ".join(parts) + ".")
    d.img(plots.attribution_bars(st, figs), "attribution")
    rr = []
    for name, res in st.results.items():
        t = res.trades
        if len(t):
            rr.append({"model": name, "trades": len(t), "mean |residual| oz": t["residual_oz"].abs().mean(),
                       "max |residual| oz": t["residual_oz"].abs().max(),
                       "mean |residual| MCX-g equiv": t["residual_grams"].abs().mean(),
                       "lot-rounding PnL": res.bars["attr_lot_rounding"].sum()})
    if rr:
        d.p("Unhedged residual from integer lots, per trade:")
        d.table(pd.DataFrame(rr))

    d.h(2, "3. Basis and model A")
    d.img(plots.basis_bands(st, figs, events), "basis with bands")
    if "A" in st.folds:
        d.p("Model A parameters chosen on each training window (in-sample quick simulation; never on test data):")
        d.table(st.folds["A"].drop(columns=["train_bars"], errors="ignore"))

    if "B" in st.folds:
        d.h(2, "4. Model B: Kalman filter")
        d.img(plots.kalman_states(st, figs, events), "kalman states")
        d.p("Noise variances estimated by MLE on the training window of each fold (normalised price units):")
        d.table(st.folds["B"])
    if "C" in st.folds:
        d.h(2, "5. Model C: HMM regime gate")
        d.img(plots.hmm_regime(st, figs), "hmm regime")
        sig = st.signals["C"]
        txt = f"Entry gate open {sig['regime_ok'].mean():.0%} of OOS bars."
        if st.market.truth is not None:
            tr = (st.market.truth["basis_regime"] == 0).reindex(sig.index, method="ffill")
            txt += (f" Agreement with the true synthetic regime: {(sig['regime_ok'] == tr).mean():.0%} "
                    f"(true mean-reverting share {tr.mean():.0%}).")
        d.p(txt)
        d.table(st.folds["C"])

    d.h(2, "6. Event study: duty changes")
    if st.events is not None and len(st.events):
        d.table(st.events.drop(columns=["time"]))
        d.p(f"Windows are ±{cfg['evaluation']['event_window_days']} days. `pnl_guard_cfg` uses the configured "
            "policy guard, `pnl_guard_toggled` the opposite setting. The naive model compares MCX with a "
            "constant-duty fair value, so a duty change looks like a huge, permanent dislocation to it.")
        for name in plots.event_panels(st, figs):
            d.img(name, "event study")
    else:
        d.p("No duty change inside the out-of-sample period.")

    d.h(2, "7. Robustness")
    if st.heatmap is not None:
        d.img(plots.heatmap(st, figs), "parameter heatmap")
        d.table(st.heatmap, index=True)
        d.p("Fixed parameters over the whole OOS period: this shows how sensitive the result is to the choice. "
            "It is not walk-forward and must not be used to pick parameters.")
    if st.cost_curve is not None:
        d.img(plots.cost_curve(st, figs), "cost sensitivity")
        d.table(st.cost_curve, index=True)

    d.h(2, "8. Risk events")
    ev = pd.concat([r.events.assign(model=n) for n, r in st.results.items()])
    if len(ev):
        d.table(ev.groupby(["model", "event"]).size().rename("count").reset_index())
    else:
        d.p("None.")

    d.h(2, "9. Inputs to verify")
    rows = [{"switch (IST)": r.switch_time, "effective": r.effective.date(), "total duty": f"{r.total:.2%}",
             "BCD": "–" if r.bcd is None else f"{r.bcd:.2%}", "AIDC": "–" if r.aidc is None else f"{r.aidc:.2%}",
             "verify": "yes" if r.verify else ""} for r in st.market.duty.rows]
    d.table(pd.DataFrame(rows))
    d.p("Every config value tagged `# verify` (fee rates, margins, session times, duty rows, Budget times) is a "
        "placeholder to check against exchange circulars, CBIC notifications and the broker's rate card.")

    (out / "report.md").write_text(d.markdown(), encoding="utf-8")
    (out / "report.html").write_text(d.html(cfg["run"]["name"]), encoding="utf-8")
    tables = out / "tables"
    tables.mkdir(exist_ok=True)
    st.metrics.to_csv(tables / "metrics.csv", index=False)
    st.attribution.to_csv(tables / "attribution.csv")
    st.bootstrap.to_csv(tables / "bootstrap_sharpe.csv", index=False)
    if st.events is not None:
        st.events.to_csv(tables / "event_study.csv", index=False)
    if st.heatmap is not None:
        st.heatmap.to_csv(tables / "heatmap.csv")
    if st.cost_curve is not None:
        st.cost_curve.to_csv(tables / "cost_sensitivity.csv")
    for name, res in st.results.items():
        res.trades.to_csv(tables / f"trades_{name}.csv", index=False)
        st.folds[name].to_csv(tables / f"folds_{name}.csv", index=False)
    st.market.dropped.to_csv(tables / "dropped_bars.csv")
    (out / "summary.json").write_text(json.dumps({
        "info": st.market.info, "timings_s": st.timings,
        "metrics": st.metrics.replace({np.nan: None}).to_dict(orient="records")}, indent=2, default=str))
    return out / "report.md"
