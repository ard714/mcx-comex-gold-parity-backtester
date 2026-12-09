# Gold landed-parity spread: real_hourly

Sample 2024-02-22 to 2026-11-30; 4,054 aligned 60min snapshot bars (IST). Out-of-sample (walk-forward) from 2024-06-24: 4-month rolling training windows, 2-month test windows. Execution at the next close after the signal bar. Policy guard as configured: **on**.

Alignment dropped 578 of 4,632 grid bars: mcx_stale_or_missing 278, comex_stale_or_missing 204, usdinr_stale_or_missing 96. Nothing is forward-filled beyond the staleness limits {'mcx': '30min', 'comex': '30min', 'usdinr': '30min'}.

## 1. Headline metrics

| model | policy_guard | net_pnl_inr | costs_inr | cagr | ann_vol | sharpe | gross_sharpe | sortino | max_drawdown | calmar | n_trades | hit_rate | avg_hold_hours | turnover_x_capital_pa | cost_drag_pct_of_gross | time_in_market |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | on | 6,174,879 | 1,109,249 | 12.0% | 14.1% | 0.87 | 1.02 | 2.38 | -7.3% | 1.65 | 131 | 52.7% | 55.45 | 348.05 | 15.2% | 34.8% |
| A | off | 6,989,023 | 1,127,613 | 13.5% | 14.4% | 0.95 | 1.10 | 2.57 | -7.3% | 1.84 | 133 | 52.6% | 56.09 | 353.75 | 13.9% | 35.9% |
| B | on | 2,742,838 | 1,220,617 | 5.6% | 12.4% | 0.49 | 0.70 | 1.39 | -7.0% | 0.80 | 146 | 51.4% | 9.30 | 384.34 | 30.8% | 6.4% |
| B | off | 1,670,149 | 1,280,639 | 3.4% | 12.8% | 0.32 | 0.53 | 0.76 | -9.9% | 0.35 | 153 | 50.3% | 9.51 | 403.64 | 43.4% | 6.8% |
| C | on | 2,735,120 | 306,714 | 5.6% | 12.6% | 0.49 | 0.54 | 1.70 | -7.8% | 0.71 | 36 | 47.2% | 63.31 | 97.39 | 10.1% | 10.5% |
| C | off | 3,738,548 | 331,886 | 7.5% | 12.9% | 0.62 | 0.67 | 2.12 | -8.4% | 0.89 | 39 | 46.2% | 64.64 | 105.11 | 8.2% | 11.9% |
| A_naive | on | 8,102,989 | 894,063 | 15.4% | 14.9% | 1.03 | 1.15 | 3.10 | -6.8% | 2.27 | 105 | 56.2% | 66.55 | 281.17 | 9.9% | 33.2% |
| A_naive | off | 6,897,738 | 925,711 | 13.3% | 15.6% | 0.87 | 0.99 | 2.44 | -9.6% | 1.39 | 109 | 54.1% | 65.91 | 290.61 | 11.8% | 34.3% |

Sharpe/Sortino from daily returns on equity (rf = 0, 252 days). Capital Rs 20,000,000; 3 × GOLD lots per signal, hedged with GC, MGC (value hedge). Cost drag = total costs / gross PnL.

| model | sharpe | sharpe_95ci_lo | sharpe_95ci_hi | P(sharpe<=0) |
|---|---|---|---|---|
| A | 0.87 | -0.17 | 1.57 | 0.04 |
| B | 0.49 | -0.90 | 1.22 | 0.20 |
| C | 0.49 | -1.03 | 1.10 | 0.23 |
| A_naive | 1.03 | 0.11 | 1.77 | 0.01 |

Moving-block bootstrap of daily returns (2000 resamples, 5-day blocks).

![equity and drawdown](figures/equity_drawdown.png)

![gross vs net](figures/gross_vs_net.png)

## 2. PnL attribution (INR)

| index | A | B | C | A_naive |
|---|---|---|---|---|
| basis convergence | 3,349,961 | 3,578,328 | 3,618,192 | 3,336,733 |
| duty step | 3,577,105 | 0.00 | 0.00 | 3,577,105 |
| FX (USDINR) | 362,205 | 327,027 | -522,406 | 1,979,340 |
| lot-rounding residual | -5,143 | 58,100 | -53,952 | 103,875 |
| trading costs | -1,109,249 | -1,220,617 | -306,714 | -894,063 |
| roll costs | -0.00 | -0.00 | -0.00 | -0.00 |
| net PnL | 6,174,879 | 2,742,838 | 2,735,120 | 8,102,989 |

basis convergence = MCX leg + ideal (fractional) COMEX hedge, net of the FX and duty pieces; duty step = MCX notional × Δln(1+duty) at a duty change; FX = MCX notional × USDINR return (plus the USDINR hedge leg if enabled); lot-rounding residual = PnL of the gap between the integer-lot COMEX hedge and the ideal hedge; roll costs = fees + slippage of rolling open positions on both legs.

**Duty-step PnL is luck, not edge.** It comes from happening to hold MCX through a duty change (the hedge cannot cover a domestic tax change). A: duty step Rs 3,577,105 = 58% of net; net excluding it Rs 2,597,774; B: duty step Rs 0 = 0% of net; net excluding it Rs 2,742,838; C: duty step Rs 0 = 0% of net; net excluding it Rs 2,735,120; A_naive: duty step Rs 3,577,105 = 44% of net; net excluding it Rs 4,525,884.

![attribution](figures/attribution.png)

Unhedged residual from integer lots, per trade:

| model | trades | mean |residual| oz | max |residual| oz | mean |residual| MCX-g equiv | lot-rounding PnL |
|---|---|---|---|---|---|
| A | 131 | 1.16 | 5.00 | 33.80 | -5,143 |
| B | 146 | 0.89 | 4.92 | 26.18 | 58,100 |
| C | 36 | 0.73 | 5.00 | 21.46 | -53,952 |
| A_naive | 105 | 1.25 | 5.00 | 36.32 | 103,875 |

## 3. Basis and model A

![basis with bands](figures/basis_bands.png)

Model A parameters chosen on each training window (in-sample quick simulation; never on test data):

| fold | train_start | train_end | test_end | test_bars | lookback | z_in | in_sample_sharpe |
|---|---|---|---|---|---|---|---|
| 0 | 2024-02-22 10:30 | 2024-06-22 10:30 | 2024-08-22 10:30 | 246 | 60 | 1.50 | 1.36 |
| 1 | 2024-04-22 10:30 | 2024-08-22 10:30 | 2024-10-22 10:30 | 252 | 60 | 1.50 | 1.84 |
| 2 | 2024-06-22 10:30 | 2024-10-22 10:30 | 2024-12-22 10:30 | 246 | 60 | 2.50 | 1.51 |
| 3 | 2024-08-22 10:30 | 2024-12-22 10:30 | 2025-02-22 10:30 | 258 | 60 | 1.50 | 2.18 |
| 4 | 2024-10-22 10:30 | 2025-02-22 10:30 | 2025-04-22 10:30 | 210 | 120 | 1.50 | 1.63 |
| 5 | 2024-12-22 10:30 | 2025-04-22 10:30 | 2025-06-22 10:30 | 258 | 120 | 1.50 | 2.36 |
| 6 | 2025-02-22 10:30 | 2025-06-22 10:30 | 2025-08-22 10:30 | 258 | 120 | 1.50 | 2.35 |
| 7 | 2025-04-22 10:30 | 2025-08-22 10:30 | 2025-10-22 10:30 | 242 | 120 | 1.50 | 0.83 |
| 8 | 2025-06-22 10:30 | 2025-10-22 10:30 | 2025-12-22 10:30 | 246 | 60 | 2.50 | 0.36 |
| 9 | 2025-08-22 10:30 | 2025-12-22 10:30 | 2026-02-22 10:30 | 246 | 60 | 2.50 | 0.61 |
| 10 | 2025-10-22 10:30 | 2026-02-22 10:30 | 2026-04-22 10:30 | 218 | 60 | 1.50 | 2.06 |
| 11 | 2025-12-22 10:30 | 2026-04-22 10:30 | 2026-06-22 10:30 | 246 | 60 | 1.50 | 1.44 |
| 12 | 2026-02-22 10:30 | 2026-06-22 10:30 | 2026-08-22 10:30 | 264 | 30 | 2.50 | 0.95 |
| 13 | 2026-04-22 10:30 | 2026-08-22 10:30 | 2026-10-22 10:30 | 234 | 120 | 2.00 | 1.41 |
| 14 | 2026-06-22 10:30 | 2026-10-22 10:30 | 2026-11-30 15:30 | 156 | 120 | 2.00 | 2.24 |

## 4. Model B: Kalman filter

![kalman states](figures/kalman_states.png)

Noise variances estimated by MLE on the training window of each fold (normalised price units):

| fold | train_start | train_end | test_end | train_bars | test_bars | R | Qa | Qb | converged |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 2024-02-22 10:30 | 2024-06-22 10:30 | 2024-08-22 10:30 | 474 | 246 | 0.00 | 0.00 | 0.00 | True |
| 1 | 2024-04-22 10:30 | 2024-08-22 10:30 | 2024-10-22 10:30 | 498 | 252 | 0.00 | 0.00 | 0.00 | True |
| 2 | 2024-06-22 10:30 | 2024-10-22 10:30 | 2024-12-22 10:30 | 498 | 246 | 0.00 | 0.00 | 0.00 | True |
| 3 | 2024-08-22 10:30 | 2024-12-22 10:30 | 2025-02-22 10:30 | 498 | 258 | 0.00 | 0.00 | 0.00 | True |
| 4 | 2024-10-22 10:30 | 2025-02-22 10:30 | 2025-04-22 10:30 | 504 | 210 | 0.00 | 0.00 | 0.00 | True |
| 5 | 2024-12-22 10:30 | 2025-04-22 10:30 | 2025-06-22 10:30 | 468 | 258 | 0.00 | 0.00 | 0.00 | True |
| 6 | 2025-02-22 10:30 | 2025-06-22 10:30 | 2025-08-22 10:30 | 468 | 258 | 0.00 | 0.00 | 0.00 | True |
| 7 | 2025-04-22 10:30 | 2025-08-22 10:30 | 2025-10-22 10:30 | 516 | 242 | 0.00 | 0.00 | 0.00 | True |
| 8 | 2025-06-22 10:30 | 2025-10-22 10:30 | 2025-12-22 10:30 | 500 | 246 | 0.00 | 0.00 | 0.00 | True |
| 9 | 2025-08-22 10:30 | 2025-12-22 10:30 | 2026-02-22 10:30 | 488 | 246 | 0.00 | 0.00 | 0.00 | True |
| 10 | 2025-10-22 10:30 | 2026-02-22 10:30 | 2026-04-22 10:30 | 492 | 218 | 0.00 | 0.00 | 0.00 | True |
| 11 | 2025-12-22 10:30 | 2026-04-22 10:30 | 2026-06-22 10:30 | 464 | 246 | 0.00 | 0.00 | 0.00 | True |
| 12 | 2026-02-22 10:30 | 2026-06-22 10:30 | 2026-08-22 10:30 | 464 | 264 | 0.00 | 0.00 | 0.00 | True |
| 13 | 2026-04-22 10:30 | 2026-08-22 10:30 | 2026-10-22 10:30 | 510 | 234 | 0.00 | 0.00 | 0.00 | True |
| 14 | 2026-06-22 10:30 | 2026-10-22 10:30 | 2026-11-30 15:30 | 498 | 156 | 0.00 | 0.00 | 0.00 | True |

## 5. Model C: HMM regime gate

![hmm regime](figures/hmm_regime.png)

Entry gate open 26% of OOS bars.

| fold | train_start | train_end | test_end | train_bars | test_bars | mr_state | slope_mr | slope_other | vol_mr | vol_other | p_stay_mr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2024-02-22 10:30 | 2024-06-22 10:30 | 2024-08-22 10:30 | 474 | 246 | 1 | -0.28 | -0.05 | 0.00 | 0.00 | 0.93 |
| 1 | 2024-04-22 10:30 | 2024-08-22 10:30 | 2024-10-22 10:30 | 498 | 252 | 1 | -0.53 | -0.01 | 0.02 | 0.00 | 0.88 |
| 2 | 2024-06-22 10:30 | 2024-10-22 10:30 | 2024-12-22 10:30 | 498 | 246 | 1 | -0.59 | -0.05 | 0.02 | 0.00 | 0.94 |
| 3 | 2024-08-22 10:30 | 2024-12-22 10:30 | 2025-02-22 10:30 | 498 | 258 | 1 | -0.51 | -0.27 | 0.00 | 0.00 | 0.94 |
| 4 | 2024-10-22 10:30 | 2025-02-22 10:30 | 2025-04-22 10:30 | 504 | 210 | 1 | -0.26 | -0.09 | 0.00 | 0.00 | 0.91 |
| 5 | 2024-12-22 10:30 | 2025-04-22 10:30 | 2025-06-22 10:30 | 468 | 258 | 1 | -0.21 | -0.14 | 0.00 | 0.00 | 0.82 |
| 6 | 2025-02-22 10:30 | 2025-06-22 10:30 | 2025-08-22 10:30 | 468 | 258 | 1 | -0.29 | -0.11 | 0.00 | 0.00 | 0.93 |
| 7 | 2025-04-22 10:30 | 2025-08-22 10:30 | 2025-10-22 10:30 | 516 | 242 | 0 | -0.32 | -0.25 | 0.00 | 0.00 | 1.00 |
| 8 | 2025-06-22 10:30 | 2025-10-22 10:30 | 2025-12-22 10:30 | 500 | 246 | 0 | -0.61 | -0.37 | 0.00 | 0.01 | 0.99 |
| 9 | 2025-08-22 10:30 | 2025-12-22 10:30 | 2026-02-22 10:30 | 488 | 246 | 1 | -0.31 | -0.11 | 0.00 | 0.00 | 0.90 |
| 10 | 2025-10-22 10:30 | 2026-02-22 10:30 | 2026-04-22 10:30 | 492 | 218 | 1 | -1.00 | -0.30 | 0.03 | 0.00 | 0.91 |
| 11 | 2025-12-22 10:30 | 2026-04-22 10:30 | 2026-06-22 10:30 | 464 | 246 | 1 | -1.02 | -0.18 | 0.03 | 0.00 | 0.95 |
| 12 | 2026-02-22 10:30 | 2026-06-22 10:30 | 2026-08-22 10:30 | 464 | 264 | 1 | -0.95 | -0.17 | 0.02 | 0.00 | 0.86 |
| 13 | 2026-04-22 10:30 | 2026-08-22 10:30 | 2026-10-22 10:30 | 510 | 234 | 1 | -0.59 | -0.13 | 0.02 | 0.00 | 0.81 |
| 14 | 2026-06-22 10:30 | 2026-10-22 10:30 | 2026-11-30 15:30 | 498 | 156 | 1 | -0.42 | -0.12 | 0.01 | 0.00 | 0.91 |

## 6. Event study: duty changes

| event | basis_pre_5d_bp | basis_post_5d_bp | naive_basis_pre_5d_bp | naive_basis_post_5d_bp | model | max_abs_z | pnl_guard_cfg_inr | pnl_guard_toggled_inr | trades_entered |
|---|---|---|---|---|---|---|---|---|---|
| 2024-07-23 6.0% (BCD 5.0% + AIDC 1.0%) | -183.08 | 323.72 | -183.08 | -491.21 | A | 10.34 | 587,438 | 426,802 | 2 |
| 2024-07-23 6.0% (BCD 5.0% + AIDC 1.0%) | -183.08 | 323.72 | -183.08 | -491.21 | B | 14.34 | 129,073 | 188,085 | 5 |
| 2024-07-23 6.0% (BCD 5.0% + AIDC 1.0%) | -183.08 | 323.72 | -183.08 | -491.21 | C | 10.34 | 64,097 | -23,359 | 0 |
| 2024-07-23 6.0% (BCD 5.0% + AIDC 1.0%) | -183.08 | 323.72 | -183.08 | -491.21 | A_naive | 5.92 | -186,681 | -820,613 | 2 |
| 2026-05-13 15.0% (BCD 10.0% + AIDC 5.0%) | -365.05 | -636.52 | -1,180 | -636.52 | A | 8.67 | 1,865,177 | 2,850,830 | 3 |
| 2026-05-13 15.0% (BCD 10.0% + AIDC 5.0%) | -365.05 | -636.52 | -1,180 | -636.52 | B | 8.73 | 0.00 | 0.00 | 0 |
| 2026-05-13 15.0% (BCD 10.0% + AIDC 5.0%) | -365.05 | -636.52 | -1,180 | -636.52 | C | 8.67 | 0.00 | 1,117,503 | 0 |
| 2026-05-13 15.0% (BCD 10.0% + AIDC 5.0%) | -365.05 | -636.52 | -1,180 | -636.52 | A_naive | 7.57 | 2,004,710 | 1,460,009 | 1 |

Windows are ±10 days. `pnl_guard_cfg` uses the configured policy guard, `pnl_guard_toggled` the opposite setting. The naive model compares MCX with a constant-duty fair value, so a duty change looks like a huge, permanent dislocation to it.

![event study](figures/event_0_20240723.png)

![event study](figures/event_1_20260513.png)

## 7. Robustness

![parameter heatmap](figures/heatmap.png)

| lookback_bars | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|
| 30 | 0.31 | 0.12 | 0.56 | 0.47 |
| 60 | 0.98 | 1.05 | 0.86 | 0.70 |
| 120 | 1.36 | 1.55 | 1.06 | 0.98 |
| 240 | 0.63 | 1.24 | 0.73 | 0.22 |
| 480 | 1.76 | 1.13 | 0.87 | 0.69 |

Fixed parameters over the whole OOS period: this shows how sensitive the result is to the choice. It is not walk-forward and must not be used to pick parameters.

![cost sensitivity](figures/cost_sensitivity.png)

| cost_multiplier | A | B | C |
|---|---|---|---|
| 0.50 | 0.94 | -0.01 | 0.51 |
| 1.00 | 0.87 | 0.49 | 0.49 |
| 1.50 | 0.79 | 0.39 | 0.46 |
| 2.00 | 0.72 | 0.30 | 0.44 |
| 3.00 | 0.57 | 0.11 | 0.39 |

## 8. Risk events

| model | event | count |
|---|---|---|
| A | daily_loss_limit | 14 |
| A | policy_guard | 1 |
| A_naive | daily_loss_limit | 10 |
| A_naive | policy_guard | 1 |
| B | daily_loss_limit | 3 |
| B | policy_guard | 1 |
| C | daily_loss_limit | 7 |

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
