# Gold landed-parity spread: gold_spread_demo

> **SYNTHETIC DATA.** These numbers come from the built-in generator, whose basis is mean-reverting by construction. They test the machinery, not the strategy. Nothing here says the trade works on real MCX/COMEX prices.

Sample 2023-01-02 to 2026-11-30; 29,058 aligned 30min snapshot bars (IST). Out-of-sample (walk-forward) from 2024-01-02: 12-month rolling training windows, 3-month test windows. Execution at the next close after the signal bar. Policy guard as configured: **on**.

Alignment dropped 551 of 29,609 grid bars: mcx_stale_or_missing 551. Nothing is forward-filled beyond the staleness limits {'mcx': '30min', 'comex': '30min', 'usdinr': '60min'}.

## 1. Headline metrics

| model | policy_guard | net_pnl_inr | costs_inr | cagr | ann_vol | sharpe | gross_sharpe | sortino | max_drawdown | calmar | n_trades | hit_rate | avg_hold_hours | turnover_x_capital_pa | cost_drag_pct_of_gross | time_in_market |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | on | 8,347,561 | 692,890 | 12.5% | 4.4% | 2.71 | 2.92 | 5.08 | -3.4% | 3.71 | 74 | 79.7% | 107.84 | 167.96 | 7.7% | 30.8% |
| A | off | 10,275,941 | 757,871 | 15.1% | 4.7% | 3.02 | 3.22 | 6.06 | -3.3% | 4.60 | 81 | 80.2% | 104.20 | 182.41 | 6.9% | 32.5% |
| B | on | -2,977,349 | 2,526,929 | -5.3% | 1.4% | -3.76 | -0.62 | -4.02 | -14.9% | -0.36 | 315 | 31.1% | 0.99 | 630.04 | – | 2.3% |
| B | off | -3,002,401 | 2,499,359 | -5.4% | 1.6% | -3.52 | -0.63 | -3.85 | -15.0% | -0.36 | 316 | 30.7% | 1.03 | 615.81 | – | 2.3% |
| C | on | 8,225,251 | 798,837 | 12.4% | 8.7% | 1.38 | 1.52 | 4.01 | -5.2% | 2.38 | 88 | 67.0% | 90.60 | 198.06 | 8.9% | 31.6% |
| C | off | 9,918,679 | 856,185 | 14.6% | 8.6% | 1.63 | 1.78 | 4.76 | -5.0% | 2.91 | 95 | 68.4% | 87.89 | 212.31 | 7.9% | 32.9% |
| A_naive | on | 8,154,132 | 961,152 | 12.3% | 8.9% | 1.34 | 1.50 | 3.62 | -5.2% | 2.36 | 107 | 65.4% | 92.22 | 235.87 | 10.5% | 39.1% |
| A_naive | off | 6,628,358 | 1,063,298 | 10.2% | 9.4% | 1.08 | 1.25 | 2.59 | -7.7% | 1.32 | 117 | 64.1% | 92.10 | 257.01 | 13.8% | 42.9% |

Sharpe/Sortino from daily returns on equity (rf = 0, 252 days). Capital Rs 20,000,000; 3 × GOLD lots per signal, hedged with GC, MGC (value hedge). Cost drag = total costs / gross PnL.

| model | sharpe | sharpe_95ci_lo | sharpe_95ci_hi | P(sharpe<=0) |
|---|---|---|---|---|
| A | 2.71 | 1.67 | 3.79 | 0.00 |
| B | -3.76 | -4.74 | -2.77 | 1.00 |
| C | 1.38 | 0.70 | 2.48 | 0.00 |
| A_naive | 1.34 | 0.59 | 2.39 | 0.00 |

Moving-block bootstrap of daily returns (2000 resamples, 5-day blocks).

![equity and drawdown](figures/equity_drawdown.png)

![gross vs net](figures/gross_vs_net.png)

## 2. PnL attribution (INR)

| index | A | B | C | A_naive |
|---|---|---|---|---|
| basis convergence | 8,091,174 | -33,938 | 5,666,301 | 6,117,463 |
| duty step | 0.00 | 0.00 | 3,572,769 | 3,572,769 |
| FX (USDINR) | 956,385 | -411,262 | -326,305 | -728,273 |
| lot-rounding residual | -7,108 | -5,219 | 111,323 | 153,326 |
| trading costs | -642,549 | -2,518,111 | -761,036 | -909,932 |
| roll costs | -50,341 | -8,819 | -37,800 | -51,220 |
| net PnL | 8,347,561 | -2,977,349 | 8,225,251 | 8,154,132 |

basis convergence = MCX leg + ideal (fractional) COMEX hedge, net of the FX and duty pieces; duty step = MCX notional × Δln(1+duty) at a duty change; FX = MCX notional × USDINR return (plus the USDINR hedge leg if enabled); lot-rounding residual = PnL of the gap between the integer-lot COMEX hedge and the ideal hedge; roll costs = fees + slippage of rolling open positions on both legs.

**Duty-step PnL is luck, not edge.** It comes from happening to hold MCX through a duty change (the hedge cannot cover a domestic tax change). A: duty step Rs 0 = 0% of net; net excluding it Rs 8,347,561; B: duty step Rs 0 = -0% of net; net excluding it Rs -2,977,349; C: duty step Rs 3,572,769 = 43% of net; net excluding it Rs 4,652,482; A_naive: duty step Rs 3,572,769 = 44% of net; net excluding it Rs 4,581,364.

![attribution](figures/attribution.png)

Unhedged residual from integer lots, per trade:

| model | trades | mean |residual| oz | max |residual| oz | mean |residual| MCX-g equiv | lot-rounding PnL |
|---|---|---|---|---|---|
| A | 74 | 1.25 | 3.68 | 35.96 | -7,108 |
| B | 315 | 1.00 | 3.09 | 29.27 | -5,219 |
| C | 88 | 1.39 | 3.74 | 39.62 | 111,323 |
| A_naive | 107 | 1.35 | 3.74 | 38.57 | 153,326 |

## 3. Basis and model A

![basis with bands](figures/basis_bands.png)

Model A parameters chosen on each training window (in-sample quick simulation; never on test data):

| fold | train_start | train_end | test_end | test_bars | lookback | z_in | in_sample_sharpe |
|---|---|---|---|---|---|---|---|
| 0 | 2023-01-02 09:30 | 2024-01-02 09:30 | 2024-04-02 09:30 | 1885 | 580 | 1.50 | 2.40 |
| 1 | 2023-04-02 09:30 | 2024-04-02 09:30 | 2024-07-02 09:30 | 1856 | 580 | 2.00 | 2.08 |
| 2 | 2023-07-02 09:30 | 2024-07-02 09:30 | 2024-10-02 09:30 | 1885 | 580 | 2.00 | 2.71 |
| 3 | 2023-10-02 09:30 | 2024-10-02 09:30 | 2025-01-02 09:30 | 1914 | 580 | 2.00 | 2.79 |
| 4 | 2024-01-02 09:30 | 2025-01-02 09:30 | 2025-04-02 09:30 | 1711 | 580 | 2.00 | 2.64 |
| 5 | 2024-04-02 09:30 | 2025-04-02 09:30 | 2025-07-02 09:30 | 1885 | 580 | 2.00 | 2.05 |
| 6 | 2024-07-02 09:30 | 2025-07-02 09:30 | 2025-10-02 09:30 | 1827 | 580 | 1.50 | 1.92 |
| 7 | 2024-10-02 09:30 | 2025-10-02 09:30 | 2026-01-02 09:30 | 1856 | 580 | 1.50 | 1.80 |
| 8 | 2025-01-02 09:30 | 2026-01-02 09:30 | 2026-04-02 09:30 | 1769 | 580 | 1.50 | 2.00 |
| 9 | 2025-04-02 09:30 | 2026-04-02 09:30 | 2026-07-02 09:30 | 1885 | 580 | 2.00 | 2.43 |
| 10 | 2025-07-02 09:30 | 2026-07-02 09:30 | 2026-10-02 09:30 | 1914 | 580 | 2.00 | 3.20 |
| 11 | 2025-10-02 09:30 | 2026-10-02 09:30 | 2026-11-30 23:30 | 1218 | 580 | 2.00 | 3.91 |

## 4. Model B: Kalman filter

![kalman states](figures/kalman_states.png)

Noise variances estimated by MLE on the training window of each fold (normalised price units):

| fold | train_start | train_end | test_end | train_bars | test_bars | R | Qa | Qb | converged |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 2023-01-02 09:30 | 2024-01-02 09:30 | 2024-04-02 09:30 | 7453 | 1885 | 0.00 | 0.00 | 0.00 | True |
| 1 | 2023-04-02 09:30 | 2024-04-02 09:30 | 2024-07-02 09:30 | 7482 | 1856 | 0.00 | 0.00 | 0.00 | True |
| 2 | 2023-07-02 09:30 | 2024-07-02 09:30 | 2024-10-02 09:30 | 7482 | 1885 | 0.00 | 0.00 | 0.00 | True |
| 3 | 2023-10-02 09:30 | 2024-10-02 09:30 | 2025-01-02 09:30 | 7482 | 1914 | 0.00 | 0.00 | 0.00 | True |
| 4 | 2024-01-02 09:30 | 2025-01-02 09:30 | 2025-04-02 09:30 | 7540 | 1711 | 0.00 | 0.00 | 0.00 | True |
| 5 | 2024-04-02 09:30 | 2025-04-02 09:30 | 2025-07-02 09:30 | 7366 | 1885 | 0.00 | 0.00 | 0.00 | True |
| 6 | 2024-07-02 09:30 | 2025-07-02 09:30 | 2025-10-02 09:30 | 7395 | 1827 | 0.00 | 0.00 | 0.00 | True |
| 7 | 2024-10-02 09:30 | 2025-10-02 09:30 | 2026-01-02 09:30 | 7337 | 1856 | 0.00 | 0.00 | 0.00 | True |
| 8 | 2025-01-02 09:30 | 2026-01-02 09:30 | 2026-04-02 09:30 | 7279 | 1769 | 0.00 | 0.00 | 0.00 | True |
| 9 | 2025-04-02 09:30 | 2026-04-02 09:30 | 2026-07-02 09:30 | 7337 | 1885 | 0.00 | 0.00 | 0.00 | True |
| 10 | 2025-07-02 09:30 | 2026-07-02 09:30 | 2026-10-02 09:30 | 7337 | 1914 | 0.00 | 0.00 | 0.00 | True |
| 11 | 2025-10-02 09:30 | 2026-10-02 09:30 | 2026-11-30 23:30 | 7424 | 1218 | 0.00 | 0.00 | 0.00 | True |

## 5. Model C: HMM regime gate

![hmm regime](figures/hmm_regime.png)

Entry gate open 42% of OOS bars. Agreement with the true synthetic regime: 39% (true mean-reverting share 77%).

| fold | train_start | train_end | test_end | train_bars | test_bars | mr_state | slope_mr | slope_other | vol_mr | vol_other | p_stay_mr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2023-01-02 09:30 | 2024-01-02 09:30 | 2024-04-02 09:30 | 7453 | 1885 | 1 | -0.31 | -0.08 | 0.00 | 0.00 | 0.97 |
| 1 | 2023-04-02 09:30 | 2024-04-02 09:30 | 2024-07-02 09:30 | 7482 | 1856 | 0 | -0.10 | -0.05 | 0.00 | 0.00 | 0.98 |
| 2 | 2023-07-02 09:30 | 2024-07-02 09:30 | 2024-10-02 09:30 | 7482 | 1885 | 0 | -0.10 | -0.08 | 0.00 | 0.00 | 0.98 |
| 3 | 2023-10-02 09:30 | 2024-10-02 09:30 | 2025-01-02 09:30 | 7482 | 1914 | 1 | -0.25 | -0.08 | 0.00 | 0.00 | 0.97 |
| 4 | 2024-01-02 09:30 | 2025-01-02 09:30 | 2025-04-02 09:30 | 7540 | 1711 | 1 | -0.24 | -0.07 | 0.00 | 0.00 | 0.97 |
| 5 | 2024-04-02 09:30 | 2025-04-02 09:30 | 2025-07-02 09:30 | 7366 | 1885 | 1 | -0.21 | -0.06 | 0.00 | 0.00 | 0.97 |
| 6 | 2024-07-02 09:30 | 2025-07-02 09:30 | 2025-10-02 09:30 | 7395 | 1827 | 1 | -0.18 | -0.04 | 0.00 | 0.00 | 0.96 |
| 7 | 2024-10-02 09:30 | 2025-10-02 09:30 | 2026-01-02 09:30 | 7337 | 1856 | 1 | -0.18 | -0.03 | 0.00 | 0.00 | 0.97 |
| 8 | 2025-01-02 09:30 | 2026-01-02 09:30 | 2026-04-02 09:30 | 7279 | 1769 | 1 | -0.22 | -0.05 | 0.00 | 0.00 | 0.96 |
| 9 | 2025-04-02 09:30 | 2026-04-02 09:30 | 2026-07-02 09:30 | 7337 | 1885 | 1 | -0.23 | -0.04 | 0.00 | 0.00 | 0.97 |
| 10 | 2025-07-02 09:30 | 2026-07-02 09:30 | 2026-10-02 09:30 | 7337 | 1914 | 1 | -0.28 | -0.05 | 0.00 | 0.00 | 0.97 |
| 11 | 2025-10-02 09:30 | 2026-10-02 09:30 | 2026-11-30 23:30 | 7424 | 1218 | 1 | -0.31 | -0.09 | 0.00 | 0.00 | 0.96 |

## 6. Event study: duty changes

| event | basis_pre_5d_bp | basis_post_5d_bp | naive_basis_pre_5d_bp | naive_basis_post_5d_bp | model | max_abs_z | pnl_guard_cfg_inr | pnl_guard_toggled_inr | trades_entered |
|---|---|---|---|---|---|---|---|---|---|
| 2024-07-23 6.0% (BCD 5.0% + AIDC 1.0%) | 17.25 | 118.84 | 17.25 | -696.09 | A | 4.55 | 256,363 | 613,788 | 0 |
| 2024-07-23 6.0% (BCD 5.0% + AIDC 1.0%) | 17.25 | 118.84 | 17.25 | -696.09 | B | 117.76 | -79,534 | -231,455 | 11 |
| 2024-07-23 6.0% (BCD 5.0% + AIDC 1.0%) | 17.25 | 118.84 | 17.25 | -696.09 | C | 6.38 | 0.00 | 0.00 | 0 |
| 2024-07-23 6.0% (BCD 5.0% + AIDC 1.0%) | 17.25 | 118.84 | 17.25 | -696.09 | A_naive | 20.30 | 219,577 | -113,922 | 0 |
| 2026-05-13 15.0% (BCD 10.0% + AIDC 5.0%) | -58.79 | -235.03 | -873.72 | -235.03 | A | 7.82 | 0.00 | 981,513 | 0 |
| 2026-05-13 15.0% (BCD 10.0% + AIDC 5.0%) | -58.79 | -235.03 | -873.72 | -235.03 | B | 111.41 | 0.00 | 0.00 | 0 |
| 2026-05-13 15.0% (BCD 10.0% + AIDC 5.0%) | -58.79 | -235.03 | -873.72 | -235.03 | C | 9.27 | 2,928,226 | 3,855,656 | 2 |
| 2026-05-13 15.0% (BCD 10.0% + AIDC 5.0%) | -58.79 | -235.03 | -873.72 | -235.03 | A_naive | 24.31 | 2,940,123 | 1,969,683 | 2 |

Windows are ±10 days. `pnl_guard_cfg` uses the configured policy guard, `pnl_guard_toggled` the opposite setting. The naive model compares MCX with a constant-duty fair value, so a duty change looks like a huge, permanent dislocation to it.

![event study](figures/event_0_20240723.png)

![event study](figures/event_1_20260513.png)

## 7. Robustness

![parameter heatmap](figures/heatmap.png)

| lookback_bars | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|
| 97 | -0.04 | -0.08 | 0.10 | 0.30 |
| 145 | 0.58 | 0.68 | 0.67 | 0.79 |
| 290 | 1.18 | 1.34 | 0.88 | 1.77 |
| 580 | 2.07 | 2.24 | 1.72 | 2.14 |
| 870 | 2.05 | 1.50 | 1.59 | 1.03 |

Fixed parameters over the whole OOS period: this shows how sensitive the result is to the choice. It is not walk-forward and must not be used to pick parameters.

![cost sensitivity](figures/cost_sensitivity.png)

| cost_multiplier | A | B | C |
|---|---|---|---|
| 0.50 | 2.82 | -2.77 | 1.45 |
| 1.00 | 2.71 | -3.76 | 1.38 |
| 1.50 | 2.61 | -4.81 | 1.31 |
| 2.00 | 2.50 | -4.96 | 1.24 |
| 3.00 | 2.29 | -4.77 | 1.11 |

## 8. Risk events

| model | event | count |
|---|---|---|
| A | entry_resized | 8 |
| A | policy_guard | 2 |
| A_naive | entry_resized | 17 |
| A_naive | policy_guard | 3 |
| B | kill_switch | 2 |
| C | entry_resized | 14 |
| C | policy_guard | 3 |

## 9. Inputs to verify

| switch (IST) | effective | total duty | BCD | AIDC | verify |
|---|---|---|---|---|---|
| 2013-08-13 00:00 | 2013-08-13 | 10.00% | 10.00% | 0.00% | yes |
| 2019-07-05 11:00 | 2019-07-06 | 12.50% | 12.50% | 0.00% | yes |
| 2021-02-01 11:00 | 2021-02-02 | 10.00% | 7.50% | 2.50% | yes |
| 2022-07-01 00:00 | 2022-07-01 | 15.00% | 12.50% | 2.50% | yes |
| 2024-07-23 12:00 | 2024-07-23 | 6.00% | 5.00% | 1.00% |  |
| 2026-05-13 00:00 | 2026-05-13 | 15.00% | 10.00% | 5.00% |  |

Every config value tagged `# verify` (fee rates, margins, session times, duty rows, Budget times) is a placeholder to check against exchange circulars, CBIC notifications and the broker's rate card.
