# MCX Gold vs COMEX Gold: landed-parity spread backtester

A research backtester for the **domestic premium/discount of MCX gold over its
landed (import-parity) value**, built for correctness, realistic Indian costs and
honest reporting. Everything runs offline on a synthetic data generator; real
data plugs in through loaders.

```bash
pip install -r requirements.txt
python -m backtester run --config configs/gold_spread.yaml          # ~2 min, writes output/gold_spread_demo/
python -m pytest                                                     # 55 tests
```

Reports committed in this repo:

* **Full technical report (PDF, 46 pages):** [`docs/latex/report.pdf`](docs/latex/report.pdf):
  method, validation, synthetic and real-data results, discussion, limitations.
* Synthetic run: [`docs/sample_report/report.md`](docs/sample_report/report.md)
* Real data: [`docs/real_hourly/report.md`](docs/real_hourly/report.md) (aligned, 2024–2026) and
  [`docs/real_daily/report.md`](docs/real_daily/report.md) (asynchronous, 2014–2026), plus
  diagnostics in [`docs/real_analysis/`](docs/real_analysis/).

> **Real-data verdict: no robust edge found.** See [Real-data results](#real-data-results).
> The synthetic headline numbers below come from data whose basis is
> mean-reverting by construction. They show that the machinery works and how the
> models behave around duty changes. They say nothing about whether the trade makes
> money on real MCX/COMEX prices. See [Results](#results-and-what-they-do-and-dont-show)
> and [Why this may not work on real data](#why-this-may-not-make-money-on-real-data).

---

## 1. Strategy rationale

Indian gold is imported. Ignoring frictions, a 10 g bar of 995 gold in India should
cost the international price, converted to rupees, plus import duty. MCX gold futures
trade at a **premium or discount** to that landed parity, driven by local supply and
demand (festival and wedding demand, bank/nominated-agency import flows, RBI and
duty policy, smuggling economics). If that premium mean-reverts faster than it
costs to trade it, a spread of **MCX vs COMEX (and optionally USDINR)** captures it:

* basis high (MCX rich): short MCX, long COMEX
* basis low (MCX cheap): long MCX, short COMEX

### Fair value

```
FV_t  = COMEX_t ($/troy oz) × USDINR_t × (10 / 31.1035) × purity × (1 + duty_t)
basis = ln(MCX_t) − ln(FV_t)
```

* `10 / 31.1035` converts USD per troy ounce to per 10 g; `purity = 0.995` (MCX GOLD is
  995 fineness; COMEX quotes per fine ounce).
* `duty_t = BCD + AIDC` comes from a **dated table** in the config, not a constant. It
  switches at the announcement time when known (markets reprice when the Budget
  speech is read, not when the notification takes effect).
* **GST (3%) is not added**: it is not in MCX futures prices.
* Both legs are futures with different expiries and carry rates, so both are converted
  to spot equivalents `F·e^(−r·τ)` before comparison. Without this the basis jumps at
  every roll.
* Optional `duty.base: tariff_value`: duty is assessed on the CBIC **tariff value**
  (a fortnightly notified price), not the market price:
  `FV = k·purity·(COMEX·FX + duty·TV·FX_customs)`. Real tariff values can be
  loaded from CSV; otherwise a lagged fortnightly-fix proxy is used.
* Optional `duty.scenario: uae_cepa`: the concessional India–UAE CEPA quota rate
  (seeded at 14% from 2026-05-13).

Duty table as configured (rows marked *verify* must be checked against CBIC notifications):

| effective | BCD | AIDC | total | |
|---|---|---|---|---|
| 2013-08-13 | 10% | – | 10% | verify |
| 2019-07-06 | 12.5% | – | 12.5% | verify |
| 2021-02-02 | 7.5% | 2.5% | 10% | verify |
| 2022-07-01 | 12.5% | 2.5% | 15% | verify |
| 2024-07-23 | 5% | 1% | 6% | announcement time verify |
| 2026-05-13 | 10% | 5% | 15% | |

## 2. Signal models (one interface)

Every model implements `fit(train)` and `score(data) → z` (plus optional hedge ratio
or regime gate); the engine applies the same entry/exit state machine to all of them:
enter at `z_in ≤ |z| < z_stop`, exit when `z` returns inside `z_out`, stop at
`|z| ≥ z_stop` (then cool down), time stop after `max_hold_bars`.

| Model | Signal | Fitted in-sample |
|---|---|---|
| **A** rolling z | `(basis − mean)/std` over the previous L bars (current bar excluded) | `(lookback, z_in)` chosen per training window by a quick cost-aware simulation |
| **B** Kalman | `MCX = α_t + β_t·(COMEX×USDINR) + ε`, α, β random walks; trades the standardised innovation `e_t/√F_t`; hedge ratio from β_t | noise variances (R, Qα, Qβ) by MLE on prediction errors, scipy L-BFGS-B, training window only |
| **C** HMM-gated | model A's z, entries only when P(mean-reverting regime \| data ≤ t) > 0.6 | 2-state Gaussian HMM (own Baum-Welch, no hmmlearn needed) on basis changes; the "mean-reverting" state is the one whose changes pull hardest back to the mean |
| **A_naive** | model A on a **constant-duty** fair value | for the event study |

## 3. What the backtester gets right (and how it's tested)

| Concern | How it's handled | Test |
|---|---|---|
| **Lookahead** | signals at bar t execute at t+1 (next snapshot, or first price after the decision); rolling windows exclude the current bar; Kalman/HMM run forward-only; walk-forward fits use training data only | `test_no_lookahead.py` perturbs **raw** data after T, re-runs the entire pipeline (alignment, rolls, FV, walk-forward fits, all four models, the engine) and asserts nothing at or before T changes. A negative control (a back-adjusted basis) is shown to **fail** the same check, so the test has teeth |
| **Time alignment** | one IST snapshot grid inside the MCX session (09:00–23:30/23:55 IST, close tracks US DST); each leg is as-of joined (last print ≤ t) within a per-leg staleness limit; bars beyond it are **dropped and counted by reason**, never filled. Broker candles stamped at bar *start* are shifted to bar end. MCX close is never compared with COMEX settlement | `test_data.py` |
| **Rolls** | explicit calendars: MCX expiry on the 5th (previous business day if not), roll N business days before; COMEX roll N days before first notice day. PnL is marked on the actual contract held; rolls are executed old→new with fees and slippage on both legs booked as `cost_roll`. Back-adjusted series (ratio/difference) exist for charts only, because back-adjustment rewrites history with future roll gaps | roll dates, held contract, PnL-through-roll = difference-adjusted series |
| **Fair value** | dated duty table, carry adjustment, optional tariff value | hand-computed example: $2400 × 83.50 × 10/31.1035 × 0.995 × 1.06 = ₹67,954.37 |
| **Costs** | per leg: brokerage, MCX transaction charge, CTT 0.01% sell side, stamp duty buy side, SEBI fee, GST on charges, COMEX commission + exchange fees, slippage in ticks; NSE USDINR fees. All rates in config, scalable | hand-computed MCX/COMEX/USDINR examples |
| **Integer lots** | MCX in whole GOLD lots; COMEX hedge rounded optimally over GC (100 oz) + MGC (10 oz); residual oz/grams reported per trade and its PnL attributed | lot rounding incl. ties |
| **Margin** | SPAN-like % of notional per leg, no cross-exchange offset; entries resized down or rejected above the cap | resize/reject |
| **Risk** | max lots per leg, max gross notional, z-stop, time stop, daily loss limit, max-drawdown kill switch, policy event guard | `test_risk.py` |
| **Kalman** | recovers known α/β on simulated data; MLE recovers the noise scale | `test_kalman.py` |

**Policy guard and lookahead.** Budget days are scheduled, so the guard may flatten
*before* them. Ad-hoc duty changes are not known in advance, so for those the guard
only acts from the announcement onwards. Flattening before an unscheduled change
would be a lookahead bug that makes the backtest look safer than it is.

## 4. Results, and what they do and don't show

Synthetic data, 2023-01 to 2026-11, 30-minute IST snapshots, walk-forward (12-month
rolling train, 3-month test), out-of-sample 2024-01 to 2026-11. Capital ₹2 crore,
3 GOLD lots per signal (about ₹3–5 crore notional per leg), policy guard on. Full
tables are in the [sample report](docs/sample_report/report.md).

| model | net Sharpe | gross Sharpe | 95% CI (block bootstrap) | max DD | trades | net PnL (₹) |
|---|---|---|---|---|---|---|
| A rolling z | 2.71 | 2.92 | 1.67 – 3.79 | −3% | 74 | 83.5 L |
| B Kalman | **−3.76** | −0.62 | −4.74 – −2.77 | −15% (kill switch) | 315 | −29.8 L |
| C HMM-gated | 1.38 | 1.52 | 0.70 – 2.48 | −5% | 88 | 82.3 L |
| A_naive (constant duty) | 1.34 | 1.50 | 0.59 – 2.39 | −5% | 107 | 81.5 L |

What to take from this:

* **A making money here is expected, not a discovery.** The generator's basis is a
  mean-reverting process with fat tails and regime switches; a z-score strategy
  should make money on it. That it does, **net of realistic costs, with t+1
  execution and no lookahead**, shows the plumbing is right, not that the trade works.
* **Duty-step PnL is luck.** For C and A_naive, about 44% of net PnL is one
  windfall: holding long MCX into the unscheduled 2026-05-13 duty hike. A COMEX hedge
  cannot cover a change in Indian tax. The attribution table shows this as its own
  line and the report states PnL excluding it.
* **Model B loses, before costs too.** A well-specified Kalman filter has white-noise
  innovations, so betting on their reversal has no edge unless the basis has
  short-horizon mean reversion the slowly-moving α/β don't absorb. It also trades 4×
  as often, so costs turn a small gross loss into a large net one and it hits the
  15% drawdown kill switch. At the 2024 duty cut the filter takes the jump into α
  rather than β, and innovations reach ~100σ around both duty changes.
* **The HMM gate doesn't find the regime.** On 30-minute bars its "mean-reverting"
  gate agrees with the true synthetic regime only ~40% of the time: a Gaussian HMM
  on basis changes mostly separates *volatility* states, not mean-reversion states.
  C therefore lags plain A. I report this rather than tuning until it looks good.
* **The naive constant-duty model** sees each duty change as a ~700–900 bp permanent
  "dislocation" (event study plots). Here it survives only because the policy guard
  and the rolling window absorb the step. With the guard off, its Sharpe falls from
  1.34 to 1.08.
* **The policy guard costs money on this data** (A: 3.02 → 2.71) because the
  generator's post-event dislocations revert. That is a property of the generator.
  On real data the guard is insurance against the unknown, and its cost is the
  premium.
* **Sensitivity:** Sharpe is ~0 at a 97-bar lookback, 0.6–0.8 at 145 bars and
  0.9–2.2 at 290+ bars: the edge depends on a lookback long enough to span the
  basis half-life. The heatmap is fixed-parameter, full OOS: a
  sensitivity check, not a parameter search.
* **Costs:** A's Sharpe falls only from 2.8 to 2.3 between 0.5× and 3× costs. It
  trades infrequently (~25 round trips a year), and CTT (1 bp on MCX sells) is the
  largest single fee.

## Real-data results

MCX futures history can't be downloaded freely, so the real runs use proxies:
**GOLDBEES** (NSE gold ETF) for the domestic leg, **XAU/USD spot** (Dukascopy, hourly) or
**GLD** (daily) for the international leg, and Yahoo **USD/INR**. Costs, lots and margin
are still those of MCX GOLD and COMEX GC/MGC. Fetch with
`python scripts/fetch_real_data.py`, run with `python scripts/real_data_analysis.py`.

| run | model A net Sharpe | 95% CI | what's behind it |
|---|---|---|---|
| daily 2014–2026, 15:30 IST, *asynchronous* | 0.50 | 0.07 – 0.86 | mostly a timing artefact (below) |
| hourly 2024–2026, all legs aligned | 0.87 | −0.17 – 1.57 | 78% of PnL from two trades |

What we found:

* **Asynchronous daily data fakes mean reversion.** GLD's last close is ~14 h older
  than GOLDBEES's at 15:30 IST. On the overlap window, ~86% of the variance of daily
  basis changes is timing error; with aligned prices for the same days, model A's
  Sharpe (L=40) drops from 1.13 to −0.09.
* **The hourly result rests on two trades.** One is a GOLDBEES premium spike and
  collapse (21–22 Jan 2026: +490 bp then −8.5% overnight, gold −1.3%). That is a
  feature of the ETF proxy, and the overnight fill only happened because NSE was
  closed. The other is being long into the May 2026 duty hike. Excluding the best two
  trades: A +₹13.7 L in 2.5 years, B and C negative.
* **The duty table is necessary and roughly right.** A constant-duty basis jumps
  ~800 bp at the 2024 cut and back at the 2026 hike. Domestic prices passed through
  only 40–60% of the two big changes in the first week, so the duty-aware basis
  shows a transient "dislocation" just after each change.
* **A guard bug found on real data.** With daily bars and t+1 execution, a 2-day
  pre-Budget window fills the flatten order *after* the 11:00 speech (it cost
  ₹4.2 L on 23 Jul 2024). The daily config now uses 4 days.
* **Proxy drift.** The daily basis drifts −58 bp/yr, matching the two ETFs'
  expense-ratio difference. Rolling z-scores absorb it.

Full discussion: sections 11–14 of [`docs/latex/report.pdf`](docs/latex/report.pdf).

## 5. Why this may not make money on real data

Written before the real-data runs; the real data confirmed points 1, 3 and 5. In rough
order of importance:

1. **The basis is not a free arbitrage.** Only RBI-nominated banks/agencies import
   gold. The domestic premium reflects import economics, quotas, festival demand and
   policy, and it can trend for months (e.g. discounts during weak demand or after
   duty changes). A z-score on a trending basis bleeds through stops.
2. **Access to COMEX.** Indian residents can't freely trade overseas futures on
   margin under LRS. The COMEX leg needs an offshore or IFSC (GIFT City) entity,
   with capital, margin and PnL in two currencies and no cross-margin.
3. **Asynchronous prints look like mean reversion.** Stale quotes on one leg create
   apparent dislocations that "revert" when the stale leg updates. Next-bar execution
   and staleness limits reduce this, but real tick-level fills would cut it further.
   Expect paper Sharpe to fall when you move from snapshots to executable quotes.
4. **Costs and liquidity.** CTT alone is 1 bp per MCX sell. MCX liquidity
   concentrates in the near contract and the evening session; slippage of 1 tick is
   optimistic for 3 kg in thin hours.
5. **Duty risk is unhedgeable** with COMEX and can move the basis 5–9% overnight.
   The guard limits exposure only to *scheduled* events.
6. **FX exposure.** Without the USDINR leg (`--fx-hedge`), long-MCX/short-COMEX is
   long USDINR by the MCX notional; the attribution table shows how big that line is.

## 6. Assumptions and limitations

* No live fills: execution at snapshot prices + configured slippage ticks; no queue
  position, partial fills or market impact.
* Duty is applied to market price by default; customs actually assesses it on the
  CBIC tariff value (`duty.base: tariff_value` models this, with a proxy unless you
  provide the notified values).
* Constant carry rates (`r_inr`, `r_usd`) for the spot-equivalent conversion; use
  MIBOR/T-bill and SOFR curves on real data.
* MGC is priced off GC (same contract months). The USDINR hedge leg is priced off
  spot as a proxy for the futures, with monthly roll costs booked.
* COMEX USD PnL is converted at each bar's USDINR; the FX translation of accumulated
  USD balances is ignored.
* Margin is a flat % of notional per leg (no SPAN scenarios, no cross-margin).
* No taxes on profits, no funding cost of margin, no interest on idle cash.
* Holiday calendars default to Mon–Fri; pass exchange holiday lists for exact expiries.
* Every rate, margin, session time and duty row tagged `# verify` in
  [`configs/gold_spread.yaml`](configs/gold_spread.yaml) is a placeholder to check
  against exchange circulars, CBIC notifications and the broker's rate card.

## 7. Swapping in real data

Set `data.source: files` and point the three legs at your files:

```yaml
data:
  source: files
  files:
    mcx:    {path: data/mcx/GOLD*.csv, format: zerodha, root: GOLD, tz: Asia/Kolkata,
             timestamp_convention: start, bar_minutes: 15}
    comex:  {path: data/comex/GC*.csv, format: generic, root: GC, tz: America/Chicago,
             timestamp_convention: start, bar_minutes: 15}
    usdinr: {path: data/usdinr/usdinr.csv, format: generic, tz: Asia/Kolkata,
             timestamp_convention: end, bar_minutes: 15}
```

* **Formats:** `zerodha` (Kite candles `date,open,high,low,close,volume`), `dhan`
  (`timestamp` epoch or datetime), `bhavcopy` (MCX daily, stamped at that day's
  session close), `generic` (`timestamp,open,high,low,close,volume[,contract,expiry]`).
  Column names can be remapped with `columns:`. Broker layouts change, so the presets
  are marked verify.
* **One file per contract is fine**; the contract and expiry are parsed from the
  file name (`GOLD25FEBFUT.csv`, `GCG25.csv`) if they aren't columns.
* **`timestamp_convention` matters.** Broker candles are stamped with their *open*
  time; treating that as the close time leaks a bar of future into every signal.
* `python -m backtester synth --config configs/gold_spread.yaml --out data/synthetic`
  writes the synthetic data in `generic` format, so you can see the expected schema and
  test the file path end to end.
* Daily-only data: set `alignment.mode: daily_snapshot` and a `snapshot_time` at which
  **both** markets have a print (e.g. 17:00 IST). Don't pair MCX closes with COMEX
  settlements.

## 8. Layout and CLI

```
backtester/
  data/       calendars, duty table, loaders, synthetic generator, alignment, continuous series, pipeline
  models/     fair value, base interface + state machine, A (zscore), B (kalman), C (hmm)
  execution/  costs, lot sizing, margin
  risk/       limits, daily loss, kill switch, policy guard
  backtest/   engine, walk-forward, metrics
  reports/    evaluation (event study, heatmap, cost curve, bootstrap), plots, report writer
configs/      gold_spread.yaml
tests/        53 pytest tests
docs/sample_report/   committed example output
```

```
python -m backtester run --config configs/gold_spread.yaml [--models A,B] [--quick] [--no-guard]
                         [--fx-hedge] [--scenario uae_cepa] [--data files] [--out DIR] [-v]
```

Dependencies: numpy, pandas, scipy, matplotlib, pyyaml (pytest for tests). No
statsmodels/hmmlearn needed.
