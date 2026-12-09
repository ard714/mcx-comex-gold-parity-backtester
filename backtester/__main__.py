"""Command line.

    python -m backtester run   --config configs/gold_spread.yaml [--models A,B] [--out DIR] [--quick]
                               [--no-guard] [--data files] [--fx-hedge] [--scenario uae_cepa]
    python -m backtester synth --config configs/gold_spread.yaml --out data/synthetic
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import load_config


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="backtester", description="MCX vs COMEX gold landed-parity spread backtester")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="walk-forward backtest + report")
    r.add_argument("--config", required=True)
    r.add_argument("--models", help="comma list, e.g. A,B,C,A_naive (default: config run.models)")
    r.add_argument("--out", help="output directory (default: <run.output_dir>/<run.name>)")
    r.add_argument("--quick", action="store_true", help="skip heatmap and cost-sensitivity runs")
    r.add_argument("--no-guard", action="store_true", help="policy event guard off in the headline run")
    r.add_argument("--data", choices=["synthetic", "files"], help="override data.source")
    r.add_argument("--fx-hedge", action="store_true", help="add the NSE USDINR futures hedge leg")
    r.add_argument("--scenario", help="duty scenario, e.g. uae_cepa")
    r.add_argument("-v", "--verbose", action="store_true")
    s = sub.add_parser("synth", help="write synthetic data as CSVs (generic loader format)")
    s.add_argument("--config", required=True)
    s.add_argument("--out", required=True)
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO if getattr(a, "verbose", False) else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    if a.cmd == "synth":
        from .data.synthetic import generate_synthetic, write_synthetic_csvs
        cfg = load_config(a.config)
        for path in write_synthetic_csvs(generate_synthetic(cfg), a.out):
            print(path)
        return 0

    over: dict = {}
    if a.models:
        over.setdefault("run", {})["models"] = a.models.split(",")
    if a.no_guard:
        over.setdefault("risk", {})["policy_guard"] = {"enabled": False}
    if a.data:
        over.setdefault("data", {})["source"] = a.data
    if a.fx_hedge:
        over.setdefault("sizing", {})["fx_hedge"] = True
    if a.scenario:
        over.setdefault("duty", {})["scenario"] = a.scenario
    cfg = load_config(a.config, over)
    from .reports.evaluation import run_study
    from .reports.report import write_report

    print(f"running {cfg['run']['models']} on {cfg['data']['source']} data ...", flush=True)
    st = run_study(cfg, robustness=not a.quick)
    out = Path(a.out) if a.out else Path(cfg["run"]["output_dir"]) / cfg["run"]["name"]
    path = write_report(st, out)
    cols = ["model", "policy_guard", "net_pnl_inr", "sharpe", "gross_sharpe", "max_drawdown", "n_trades", "hit_rate"]
    print(st.metrics[cols].to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print(f"\nreport: {path}\nhtml:   {path.with_suffix('.html')}\n(took {st.timings['total']:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
