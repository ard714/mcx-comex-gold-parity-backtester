"""Generate LaTeX tables and number macros for docs/latex/report.tex from run outputs.

    python scripts/build_latex.py        # after the synthetic and real runs
    cd docs/latex && pdflatex report.tex && pdflatex report.tex

Every number quoted in the report body comes from a macro written here, so the
PDF cannot drift from the CSVs.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backtester.config import load_config  # noqa: E402

DOCS = ROOT / "docs"
GEN = DOCS / "latex" / "generated"
RUNS = {"syn": DOCS / "sample_report", "daily": DOCS / "real_daily", "hourly": DOCS / "real_hourly"}
MODEL_NAMES = {"A": "A rolling $z$", "B": "B Kalman", "C": "C HMM-gated", "A_naive": "A naive (const.\\ duty)"}
NUM = {}          # macro name -> text


def esc(s) -> str:
    s = str(s)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"),
                 ("_", "\\_"), ("{", "\\{"), ("}", "\\}"), ("~", "\\textasciitilde{}"), ("^", "\\^{}")):
        s = s.replace(a, b)
    return s


def money(v):
    if not np.isfinite(v):
        return "--"
    lakh = v / 1e5
    return f"{lakh:,.1f}"


def pct(v, d=1):
    return "--" if not np.isfinite(v) else f"{v * 100:.{d}f}\\%"


def num(v, d=2):
    return "--" if v is None or not np.isfinite(v) else f"{v:,.{d}f}"


def table(path: Path, header: list[str], rows: list[list[str]], caption: str, label: str,
          colspec: str | None = None, size: str = "\\small", note: str | None = None, long: bool = False):
    colspec = colspec or ("l" + "r" * (len(header) - 1))
    out = []
    if long:
        out += [f"{{{size}", f"\\begin{{longtable}}{{{colspec}}}", f"\\caption{{{caption}}}\\label{{{label}}}\\\\",
                "\\toprule", " & ".join(header) + " \\\\", "\\midrule", "\\endfirsthead",
                "\\toprule", " & ".join(header) + " \\\\", "\\midrule", "\\endhead"]
        out += [" & ".join(r) + " \\\\" for r in rows]
        out += ["\\bottomrule"]
        if note:
            out += [f"\\multicolumn{{{len(header)}}}{{p{{0.95\\textwidth}}}}{{\\footnotesize {note}}}\\\\"]
        out += ["\\end{longtable}", "}"]
    else:
        wide = len(header) >= 9
        out += ["\\begin{table}[H]", "\\centering", size, f"\\caption{{{caption}}}", f"\\label{{{label}}}",
                *(["\\resizebox{\\textwidth}{!}{%"] if wide else []),
                f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
        out += [" & ".join(r) + " \\\\" for r in rows]
        out += ["\\bottomrule", "\\end{tabular}" + ("}" if wide else "")]
        if note:
            out += [f"\\par\\smallskip\\parbox{{0.95\\textwidth}}{{\\footnotesize {note}}}"]
        out += ["\\end{table}"]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def macro(name: str, value: str):
    NUM[name] = value


# --------------------------------------------------------------------- static tables
def duty_table(cfg):
    rows = []
    for r in cfg["duty"]["table"]:
        bcd, aidc = float(r.get("bcd", 0)), float(r.get("aidc", 0))
        rows.append([str(r["date"]), esc(r.get("announced", "--")), pct(bcd, 1), pct(aidc, 1),
                     pct(round(bcd + aidc, 10), 1), "verify" if r.get("verify") else ""])
    table(GEN / "duty_table.tex", ["Effective", "Announced (IST)", "BCD", "AIDC", "Total", ""], rows,
          "Import duty table on gold (configuration). Total $=$ BCD $+$ AIDC; GST is excluded.",
          "tab:duty", "llrrrl")


def cost_table(cfg):
    c = cfg["costs"]
    m, x, u = c["mcx"], c["comex"], c["usdinr"]
    rows = [
        ["MCX", "Brokerage", f"min(Rs {m['brokerage_per_order']:.0f}, {m['brokerage_pct'] * 100:.2f}\\% of turnover) per order"],
        ["MCX", "Exchange transaction charge", f"{m['exchange_txn_pct'] * 100:.4f}\\% of turnover, both sides"],
        ["MCX", "Commodity transaction tax (CTT)", f"{m['ctt_sell_pct'] * 100:.2f}\\% of turnover, sell side only"],
        ["MCX", "Stamp duty", f"{m['stamp_buy_pct'] * 100:.3f}\\% of turnover, buy side only"],
        ["MCX", "SEBI fee", f"{m['sebi_fee_pct'] * 100:.4f}\\% of turnover (Rs 10/crore)"],
        ["MCX", "GST", f"{m['gst_pct'] * 100:.0f}\\% of (brokerage + exchange + SEBI)"],
        ["MCX", "Slippage", f"{m['slippage_ticks']:.0f} tick = Rs 1/10\\,g = Rs 100 per GOLD lot"],
        ["COMEX", "GC commission + fees", f"\\${x['GC']['commission']:.2f} + \\${x['GC']['exchange_fees']:.2f} per contract per side"],
        ["COMEX", "MGC commission + fees", f"\\${x['MGC']['commission']:.2f} + \\${x['MGC']['exchange_fees']:.2f} per contract per side"],
        ["COMEX", "Slippage", "1 tick = \\$0.10/oz (\\$10 per GC, \\$1 per MGC)"],
        ["NSE", "USD/INR futures", f"Rs {u['brokerage_per_order']:.0f}/order, {u['exchange_txn_pct'] * 100:.5f}\\% exchange, "
                                   f"stamp, SEBI, GST; 1 tick (Rs 0.0025) slippage"],
    ]
    table(GEN / "cost_table.tex", ["Leg", "Item", "Rate (configuration; all marked \\emph{verify})"], rows,
          "Cost model.", "tab:costs", "llp{0.55\\textwidth}")


def tests_table():
    try:
        out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT,
                             capture_output=True, text=True, timeout=300).stdout
    except Exception:
        out = ""
    import re
    by = {}
    for line in out.splitlines():
        m = re.match(r"^tests[/\\](\S+\.py): (\d+)$", line.strip())
        if m:
            by[m.group(1)] = int(m.group(2))
    desc = {
        "test_data.py": "roll and expiry calendars, DST-aware session, as-of alignment never using future prints, staleness, bar-start shift, contract parsing, continuous series/back-adjustment, synthetic properties, file-loader round trip",
        "test_fair_value.py": "hand-computed fair value (market and tariff base), basis sign, duty lookup with announcement times and CEPA scenario, constant-duty shift",
        "test_signals.py": "state machine: entry direction, take profit, stop with cool-down, time stop, regime/entry blocks; rolling $z$ excludes current bar; in-sample grid fit",
        "test_execution.py": "hand-computed MCX/COMEX/USDINR costs, cost multiplier, lot rounding incl.\\ ties, margin cap, $t+1$ execution, attribution identity, PnL through a roll",
        "test_risk.py": "policy guard windows (scheduled vs unscheduled), auto-added duty events, daily loss limit, kill switch, margin resize/reject, lot limits, guard flattening",
        "test_kalman.py": "filter recovers known $\\alpha_t,\\beta_t$; MLE recovers noise scale; causal scoring on market data",
        "test_hmm.py": "EM recovers states and variances; filtered probabilities causal; MR-state identification",
        "test_no_lookahead.py": "end-to-end perturbation of raw data after $T$ for all models + engine; negative control must fail",
    }
    rows = [[esc(f), str(n), desc.get(f, "")] for f, n in sorted(by.items())]
    rows.append(["\\textbf{Total}", f"\\textbf{{{sum(by.values())}}}", ""])
    macro("NTests", str(sum(by.values())))
    table(GEN / "tests_table.tex", ["File", "Tests", "What is checked"], rows,
          "Test suite (pytest).", "tab:tests", "lrp{0.68\\textwidth}")


# ------------------------------------------------------------------- run tables
def load_run(key):
    d = RUNS[key] / "tables"
    if not d.exists():
        return None
    r = {"metrics": pd.read_csv(d / "metrics.csv"), "attr": pd.read_csv(d / "attribution.csv", index_col=0),
         "boot": pd.read_csv(d / "bootstrap_sharpe.csv")}
    for k, f in (("events", "event_study.csv"), ("heat", "heatmap.csv"), ("cost", "cost_sensitivity.csv")):
        p = d / f
        if p.exists():
            r[k] = pd.read_csv(p, index_col=0 if k in ("heat", "cost") else None)
    r["folds"] = {m: pd.read_csv(d / f"folds_{m}.csv") for m in ("A", "B", "C", "A_naive") if (d / f"folds_{m}.csv").exists()}
    r["trades"] = {m: pd.read_csv(d / f"trades_{m}.csv") for m in ("A", "B", "C", "A_naive") if (d / f"trades_{m}.csv").exists()}
    import json
    r["summary"] = json.loads((RUNS[key] / "summary.json").read_text())
    return r


def run_tables(key: str, label: str):
    r = load_run(key)
    if r is None:
        return
    m = r["metrics"]
    rows = []
    for _, x in m.iterrows():
        rows.append([MODEL_NAMES[x["model"]], x["policy_guard"], money(x["net_pnl_inr"]), money(x["costs_inr"]),
                     pct(x["cagr"]), pct(x["ann_vol"]), num(x["sharpe"]), num(x["gross_sharpe"]), num(x["sortino"]),
                     pct(x["max_drawdown"]), num(x["calmar"]), f"{int(x['n_trades'])}", pct(x["hit_rate"], 0),
                     num(x["avg_hold_hours"], 0), num(x["turnover_x_capital_pa"], 1)])
        tag = f"{key}{x['model'].replace('_', '')}{'On' if x['policy_guard'] == 'on' else 'Off'}"
        macro(f"{tag}Sharpe".replace("_", ""), num(x["sharpe"]))
        macro(f"{tag}GrossSharpe".replace("_", ""), num(x["gross_sharpe"]))
        macro(f"{tag}PnL".replace("_", ""), money(x["net_pnl_inr"]))
        macro(f"{tag}Trades".replace("_", ""), f"{int(x['n_trades'])}")
        macro(f"{tag}Hit".replace("_", ""), pct(x["hit_rate"], 0))
        macro(f"{tag}DD".replace("_", ""), pct(x["max_drawdown"]))
        macro(f"{tag}Costs".replace("_", ""), money(x["costs_inr"]))
    table(GEN / f"{key}_metrics.tex",
          ["Model", "Guard", "Net PnL", "Costs", "CAGR", "Vol", "Sharpe", "Gross Sh.", "Sortino", "Max DD", "Calmar",
           "Trades", "Hit", "Hold (h)", "Turn."], rows,
          f"{label}: out-of-sample performance (walk-forward). PnL and costs in Rs lakh; turnover in multiples of "
          f"capital per year.", f"tab:{key}_metrics", "llrrrrrrrrrrrrr", "\\scriptsize")

    b = r["boot"]
    rows = [[MODEL_NAMES[x["model"]], num(x["sharpe"]), num(x["lo"]), num(x["hi"]), num(x["p_le_0"], 3)]
            for _, x in b.iterrows()]
    for _, x in b.iterrows():
        t = f"{key}{x['model'].replace('_', '')}"
        macro(f"{t}CIlo", num(x["lo"]))
        macro(f"{t}CIhi", num(x["hi"]))
        macro(f"{t}Pneg", num(x["p_le_0"], 3))
    table(GEN / f"{key}_bootstrap.tex", ["Model", "Sharpe", "95\\% lo", "95\\% hi", "$P(\\mathrm{SR}\\le 0)$"], rows,
          f"{label}: block-bootstrap confidence intervals for the net Sharpe ratio (guard as configured).",
          f"tab:{key}_boot")

    a = r["attr"]
    rows = [[esc(i)] + [money(a.loc[i, c]) for c in a.columns] for i in a.index]
    for c in a.columns:
        for i in a.index:
            macro(f"{key}{c.replace('_', '')}Attr{''.join(w.capitalize() for w in esc(i).replace('-', ' ').replace('(', '').replace(')', '').split())}"
                  .replace("\\", "").replace("{", "").replace("}", ""), money(a.loc[i, c]))
    table(GEN / f"{key}_attr.tex", ["Component"] + [MODEL_NAMES[c] for c in a.columns], rows,
          f"{label}: PnL attribution (Rs lakh, guard as configured). Lines sum exactly to net PnL.",
          f"tab:{key}_attr")

    if "events" in r and len(r["events"]):
        e = r["events"]
        rows = []
        for _, x in e.iterrows():
            rows.append([esc(x["event"].split(" (")[0]), MODEL_NAMES[x["model"]], num(x["basis_pre_5d_bp"], 0),
                         num(x["basis_post_5d_bp"], 0), num(x["naive_basis_pre_5d_bp"], 0),
                         num(x["naive_basis_post_5d_bp"], 0), num(x["max_abs_z"], 1), money(x["pnl_guard_cfg_inr"]),
                         money(x["pnl_guard_toggled_inr"]), f"{int(x['trades_entered'])}"])
        table(GEN / f"{key}_events.tex",
              ["Event", "Model", "$b$ pre", "$b$ post", "naive pre", "naive post", "max $|z|$", "PnL guard on",
               "PnL guard off", "Trades"], rows,
              f"{label}: event study around duty changes. Basis in bp, 5-day means before/after; PnL in Rs lakh "
              f"within the event window.", f"tab:{key}_events", "llrrrrrrrr", "\\scriptsize")

    if "heat" in r:
        h = r["heat"]
        rows = [[str(i)] + [num(v) for v in h.loc[i].values] for i in h.index]
        table(GEN / f"{key}_heat.tex", ["$L$ (bars) $\\backslash$ $z_{\\mathrm{in}}$"] + [str(c) for c in h.columns], rows,
              f"{label}: model A net Sharpe for fixed $(L, z_{{\\mathrm{{in}}}})$ over the out-of-sample period.",
              f"tab:{key}_heat")
        macro(f"{key}HeatMin", num(np.nanmin(h.values)))
        macro(f"{key}HeatMax", num(np.nanmax(h.values)))
        macro(f"{key}HeatPos", f"{int((h.values > 0).sum())}")
        macro(f"{key}HeatN", f"{int(np.isfinite(h.values).sum())}")
    if "cost" in r:
        c = r["cost"]
        rows = [[f"{i:g}$\\times$"] + [num(v) for v in c.loc[i].values] for i in c.index]
        table(GEN / f"{key}_cost.tex", ["Cost multiplier"] + [MODEL_NAMES[x] for x in c.columns], rows,
              f"{label}: net Sharpe vs cost multiplier.", f"tab:{key}_cost")

    fb = r["folds"].get("B")
    if fb is not None:
        rows = [[f"{int(x['fold'])}", str(x["train_start"])[:10], str(x["train_end"])[:10],
                 f"{x['R']:.2e}", f"{x['Qa']:.2e}", f"{x['Qb']:.2e}", "yes" if x["converged"] else "no"]
                for _, x in fb.iterrows()]
        table(GEN / f"{key}_foldsB.tex", ["Fold", "Train from", "Train to", "$R$", "$Q_\\alpha$", "$Q_\\beta$", "Conv."],
              rows, f"{label}: Kalman noise variances estimated by MLE per fold (normalised units).",
              f"tab:{key}_foldsB", "lllrrrl", "\\scriptsize", long=len(rows) > 14)
    fa = r["folds"].get("A")
    if fa is not None and "lookback" in fa:
        rows = [[f"{int(x['fold'])}", str(x["train_end"])[:10], str(x["test_end"])[:10], f"{int(x['lookback'])}",
                 num(x["z_in"], 1), num(x.get("in_sample_sharpe", np.nan))] for _, x in fa.iterrows()]
        table(GEN / f"{key}_foldsA.tex", ["Fold", "Test from", "Test to", "$L$", "$z_{\\mathrm{in}}$", "IS Sharpe"], rows,
              f"{label}: model A parameters chosen on each training window.", f"tab:{key}_foldsA",
              "lllrrr", "\\scriptsize", long=len(rows) > 14)
    fc = r["folds"].get("C")
    if fc is not None:
        rows = [[f"{int(x['fold'])}", str(x["train_end"])[:10], num(x["slope_mr"], 3), num(x["slope_other"], 3),
                 f"{x['vol_mr'] * 1e4:.1f}", f"{x['vol_other'] * 1e4:.1f}", num(x["p_stay_mr"], 3)] for _, x in fc.iterrows()]
        table(GEN / f"{key}_foldsC.tex", ["Fold", "Test from", "slope MR", "slope other", "vol MR (bp)",
                                          "vol other (bp)", "$P(\\mathrm{stay\\ MR})$"], rows,
              f"{label}: HMM per fold. Slope = weighted regression of basis change on lagged level.",
              f"tab:{key}_foldsC", "llrrrrr", "\\scriptsize", long=len(rows) > 14)

    tr = r["trades"].get("A")
    if tr is not None and len(tr):
        macro(f"{key}AResidOz", num(tr["residual_oz"].abs().mean(), 2))
        macro(f"{key}AResidG", num(tr["residual_grams"].abs().mean(), 0))
        macro(f"{key}AHoldH", num(tr["hours_held"].mean(), 0))
    info = r["summary"]["info"]
    macro(f"{key}Bars", f"{info['kept_bars']:,}")
    macro(f"{key}Dropped", f"{info['dropped_bars']:,}")
    macro(f"{key}Grid", f"{info['grid_bars']:,}")
    macro(f"{key}Start", info["start"][:10])
    macro(f"{key}End", info["end"][:10])
    if info.get("mcx_price_scale") is not None:
        macro(f"{key}Scale", num(float(info["mcx_price_scale"]), 1))
    drops = info.get("dropped_by_reason", {})
    rows = [[esc(k), f"{v:,}"] for k, v in drops.items()]
    table(GEN / f"{key}_drops.tex", ["Reason", "Bars dropped"], rows,
          f"{label}: grid bars dropped at alignment (of {info['grid_bars']:,}).", f"tab:{key}_drops", "lr")


def yearly_table(key: str, label: str):
    run = {"syn": "sample_report", "daily": "real_daily", "hourly": "real_hourly"}[key]
    t = DOCS / run / "tables"
    if not t.exists():
        return
    cols = {}
    for m in ("A", "B", "C", "A_naive"):
        p = t / f"trades_{m}.csv"
        if p.exists():
            tr = pd.read_csv(p)
            if len(tr):
                yr = pd.to_datetime(tr["exit_time"], utc=True).dt.tz_convert("Asia/Kolkata").dt.year
                cols[m] = tr.groupby(yr)["net_pnl"].sum()
                cols[m + "_n"] = tr.groupby(yr)["net_pnl"].size()
    if not cols:
        return
    df = pd.DataFrame(cols).fillna(0.0).sort_index()
    models = [m for m in ("A", "B", "C", "A_naive") if m in df]
    rows = [[str(y)] + [f"{money(r[m])} ({int(r[m + '_n'])})" for m in models] for y, r in df.iterrows()]
    rows.append(["Total"] + [f"{money(df[m].sum())} ({int(df[m + '_n'].sum())})" for m in models])
    if "A" in df:
        last2 = df["A"][df.index >= df.index.max() - 1].sum() / df["A"].sum() if df["A"].sum() else np.nan
        macro(f"{key}ALastTwoShare", pct(last2, 0))
    table(GEN / f"{key}_yearly.tex", ["Exit year"] + [esc(m) for m in models], rows,
          f"{label}: net PnL by year of trade exit (number of trades), policy guard on.",
          f"tab:{key}yearly", "l" + "r" * len(models), "\\small")


def concentration_table(key: str, label: str):
    run = {"syn": "sample_report", "daily": "real_daily", "hourly": "real_hourly"}[key]
    t = DOCS / run / "tables"
    rows = []
    for m in ("A", "B", "C", "A_naive"):
        p = t / f"trades_{m}.csv"
        if not p.exists():
            continue
        tr = pd.read_csv(p)
        if not len(tr):
            continue
        tot = tr["net_pnl"].sum()
        top = tr.sort_values("net_pnl", ascending=False)
        b1, b2 = top["net_pnl"].iloc[0], top["net_pnl"].iloc[:2].sum()
        best = top.iloc[0]
        when = str(best["entry_time"])[:10]
        rows.append([esc(m), f"{len(tr)}", money(tot), money(b1), when, money(b2), money(tot - b2),
                     pct(b2 / tot, 0) if tot > 0 else "--"])
        tag = f"{key}{m.replace('_', '')}"
        macro(f"{tag}ExTwo", money(tot - b2))
        macro(f"{tag}BestOne", money(b1))
        macro(f"{tag}TopTwoShare", pct(b2 / tot, 0) if tot > 0 else "--")
    if rows:
        table(GEN / f"{key}_concentration.tex",
              ["Model", "Trades", "Net PnL", "Best trade", "Best entered", "Best two", "Net ex best two",
               "Best two / net"], rows,
              f"{label}: concentration of net PnL in the largest trades (Rs lakh, policy guard on).",
              f"tab:{key}conc", "lrrrlrrr", "\\small")


def analysis_tables():
    d = DOCS / "real_analysis"
    if not d.exists():
        return
    s = pd.read_csv(d / "basis_stats.csv")
    rows = [[esc(x["dataset"]), f"{int(x['days'])}", num(x["std_bp"], 0), num(x["daily_change_std_bp"], 1),
             num(x["ar1_phi"], 3), num(x["half_life_days"], 1), num(x["lag1_autocorr_of_changes"], 3),
             num(x["variance_ratio_5d"], 2), num(x.get("adf_stat", np.nan), 2), num(x.get("adf_pvalue", np.nan), 3)]
            for _, x in s.iterrows()]
    for i, x in s.iterrows():
        ds = str(x["dataset"])
        k = "Syn" if ds.startswith("synthetic") else "Hourly" if "hourly" in ds else "Daily" if "daily" in ds else None
        if k is None:
            continue
        macro(f"bs{k}HL", num(x["half_life_days"], 1))
        macro(f"bs{k}Phi", num(x["ar1_phi"], 3))
        macro(f"bs{k}ADFp", num(x.get("adf_pvalue", np.nan), 3))
        macro(f"bs{k}VR", num(x["variance_ratio_5d"], 2))
        macro(f"bs{k}Std", num(x["std_bp"], 0))
        macro(f"bs{k}ChgStd", num(x["daily_change_std_bp"], 1))
        macro(f"bs{k}AC", num(x["lag1_autocorr_of_changes"], 3))
    table(GEN / "basis_stats.tex",
          ["Dataset", "Days", "Std (bp)", "$\\Delta$ std", "AR(1) $\\phi$", "Half-life (d)", "AC$_1(\\Delta b)$",
           "VR(5)", "ADF", "$p$"], rows,
          "Mean-reversion diagnostics of the daily basis (last snapshot per day, duty-aware). VR(5) $<1$ and "
          "negative AC$_1$ indicate short-horizon reversal.", "tab:basisstats", "lrrrrrrrrr", "\\scriptsize")

    for name, lab in (("duty_verification", "daily"), ("duty_verification_hourly", "hourly")):
        p = d / f"{name}.csv"
        if not p.exists():
            continue
        v = pd.read_csv(p)
        rows = [[x["event"], pct(x["old_duty"], 1), pct(x["new_duty"], 1), num(x["implied_jump_bp"], 0),
                 num(x["observed_jump_1bar_bp"], 0), num(x["observed_jump_5bar_avg_bp"], 0),
                 num(x["observed_jump_6_25bar_avg_bp"], 0), num(x["passthrough_5bar"], 2),
                 num(x["duty_aware_basis_change_5bar_bp"], 0)] for _, x in v.iterrows()]
        for _, x in v.iterrows():
            yw = {"2019": "Nineteen", "2020": "Twenty", "2021": "TwentyOne", "2022": "TwentyTwo",
                  "2023": "TwentyThree", "2024": "TwentyFour", "2025": "TwentyFive", "2026": "TwentySix"}
            t = f"dv{lab}{yw.get(x['event'][:4], 'X')}"
            macro(t + "Pass", num(x["passthrough_5bar"], 2))
            macro(t + "Obs", num(x["observed_jump_5bar_avg_bp"], 0))
            macro(t + "Imp", num(x["implied_jump_bp"], 0))
        table(GEN / f"{name}.tex",
              ["Event", "Old", "New", "Implied", "1-bar", "5-bar", "6--25-bar", "Pass-thr.", "Aware $\\Delta b$"], rows,
              f"Duty verification ({lab} real data): jump in the constant-duty basis across each duty change vs "
              f"the jump implied by the duty table, $\\ln\\frac{{1+d_{{new}}}}{{1+d_{{old}}}}$ (bp). Pass-through $=$ "
              f"5-bar observed / implied. Last column: change of the duty-aware basis (should be near 0).",
              f"tab:{name}", "lrrrrrrrr", "\\scriptsize")

    p = d / "asynchrony.csv"
    if p.exists():
        f = pd.read_csv(p)
        rows = [[esc(x["variant"]), f"{int(x['days'])}", num(x["basis_change_std_bp"], 1),
                 num(x["lag1_autocorr_of_changes"], 3), num(x["timing_error_std_bp"], 1),
                 num(x["sharpe_lb20"]), num(x["sharpe_lb40"]), num(x["sharpe_lb60"]),
                 f"{int(x['n_trades_lb40'])}", pct(x["hit_rate_lb40"], 0)] for _, x in f.iterrows()]
        for i, k in enumerate(["Async", "FxAl", "Al"]):
            x = f.iloc[i]
            macro(f"asy{k}Err", num(x["timing_error_std_bp"], 1))
            macro(f"asy{k}Chg", num(x["basis_change_std_bp"], 1))
            macro(f"asy{k}AC", num(x["lag1_autocorr_of_changes"], 3))
            macro(f"asy{k}ShA", num(x["sharpe_lb20"]))
            macro(f"asy{k}ShB", num(x["sharpe_lb40"]))
            macro(f"asy{k}ShC", num(x["sharpe_lb60"]))
            macro(f"asy{k}Days", f"{int(x['days'])}")
        macro("asyWindow", esc(f["window"].iloc[0]))
        table(GEN / "asynchrony.tex",
              ["Snapshot of the international legs", "Days", "$\\Delta b$ std", "AC$_1(\\Delta b)$",
               "Timing err.", "SR $L{=}20$", "SR $L{=}40$", "SR $L{=}60$", "Trades", "Hit"], rows,
              "Asynchrony study: the daily 15:30 IST strategy on the same window (" + esc(f["window"].iloc[0]) +
              "), domestic leg identical, international legs taken three ways. Timing error $=$ standard deviation "
              "(bp) of the demeaned difference to the fully aligned basis. Model A with fixed lookback $L$, "
              "$z_{\\mathrm{in}}=2$, full costs, no walk-forward fitting; trades and hit rate for $L=40$.",
              "tab:asynchrony", "lrrrrrrrrr", "\\scriptsize")
    p = d / "drift_check.csv"
    if p.exists():
        x = pd.read_csv(p, index_col=0).iloc[:, 0]
        macro("driftSlope", num(float(x["slope_bp_per_year"]), 0))
        macro("driftResid", num(float(x["resid_std_bp"]), 0))
        macro("driftRaw", num(float(x["raw_std_bp"]), 0))


def real_data_sources():
    rows = []
    for key in ("daily", "hourly"):
        p = DOCS / "real_analysis" / f"info_real_{key}.csv"
        if p.exists():
            info = pd.read_csv(p, index_col=0).iloc[:, 0]
            rows.append((key, info))
    lines = [r"""\begin{table}[H]
\centering\small
\caption{Real data sources. All downloaded by \texttt{scripts/fetch\_real\_data.py} from public endpoints, no login.}
\label{tab:realsources}
\begin{tabularx}{\textwidth}{llX}
\toprule
Leg & Series & Source, timing and treatment \\
\midrule
Domestic & GOLDBEES (NSE) & Nippon India ETF Gold BeES via Yahoo Finance. Daily close (NSE official close,
  stamped 15:30 IST) since 2009; hourly candles since Dec~2023 (Yahoo stamps them at bar \emph{start}; converted to
  bar end). \textbf{Proxy for MCX GOLD}, see text. \\
International (hourly) & XAU/USD spot & Dukascopy historical datafeed, hourly bid candles (start-stamped, UTC;
  converted to bar end), Feb~2024 onwards, downloaded month by month within the feed's rate limit. Stands in for
  COMEX GC (spot, no futures carry). \\
International (daily) & GLD (NYSE Arca) & SPDR Gold Shares daily close via Yahoo Finance (16:00 ET), 2004
  onwards, scaled to USD/oz with a constant 10.64 (1/0.094 oz per share). At 15:30 IST the latest close is the
  previous US session ($\approx$14\,h old, $\approx$62\,h on Mondays). \\
FX & USD/INR & Yahoo Finance \texttt{INR=X}: hourly since Feb~2024 (aligned with the grid); daily bars since 2003,
  whose latest close at 15:30 IST is the previous UTC day's ($\approx$10.5\,h stale, causal). \\
\bottomrule
\end{tabularx}
\end{table}"""]
    (GEN / "real_data_sources.tex").write_text("\n".join(lines) + "\n" + r"""
\paragraph{Why a proxy for MCX.} MCX GOLD futures prices are not freely downloadable: \texttt{mcxindia.com}
and \texttt{nseindia.com} block automated clients, and intraday history is otherwise available only through a
broker API with credentials. The domestic leg therefore uses GOLDBEES, an exchange-traded fund holding physical
gold in India. Its price is a real, traded domestic gold price that embeds the import duty and the local premium or
discount, but it differs from MCX GOLD futures in four ways: (i) it is a spot instrument, so there is no futures
carry and no roll; (ii) its price tracks its NAV, which follows domestic gold reference prices, plus a small
ETF premium/discount; (iii) the expense ratio makes the NAV drift down against gold by roughly its annual fee;
(iv) it trades only in the NSE session (09:15--15:30 IST), not in the MCX evening session. In the daily run GLD adds the mirror-image drift ($-0.40$\%/yr against spot gold), so with fixed
conversion constants the two expense ratios net to a slow downward trend of the basis of roughly $-40$ to
$-60$\,bp/yr; the measured trend since 2015 is \driftSlope\,bp/yr (Section~\ref{sec:realdiag}). One constant converts a
GOLDBEES unit into an MCX-equivalent price per 10\,g; it is fixed from the first 20 bars (inside the first training
window), so the \emph{level} of the real basis is relative and only its changes are meaningful. Costs are still
charged as if the trade were executed in MCX GOLD and COMEX GC/MGC. To run on actual MCX data, export candles
from a broker account and point \texttt{data.files.mcx} at them (Section~\ref{sec:swap}).

\paragraph{Cleaning.} Isolated bad prints (a close more than 25\% from the median of its five-bar neighbourhood
for GOLDBEES, 3\% for USD/INR, 10\% for XAU/USD) are removed and logged. This removed two GOLDBEES prints
(2019-12-19 and 2019-12-20 at Rs~0.34, a 100$\times$ error between two Rs~33 closes) and three USD/INR prints before
the sample period.
""", encoding="utf-8")


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs" / "gold_spread.yaml")
    duty_table(cfg)
    cost_table(cfg)
    tests_table()
    for key, lab in (("syn", "Synthetic"), ("daily", "Real daily"), ("hourly", "Real hourly")):
        run_tables(key, lab)
        yearly_table(key, lab)
        concentration_table(key, lab)
    analysis_tables()
    real_data_sources()
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(NUM.items()) if k.isalpha()]
    bad = [k for k in NUM if not k.isalpha()]
    if bad:
        print("skipped non-alpha macro names:", bad[:10])
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(list(GEN.glob('*.tex')))} files, {len(lines)} macros")


if __name__ == "__main__":
    main()
