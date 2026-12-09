import numpy as np
import pandas as pd

from backtester.models.base import SignalRules
from backtester.models.kalman import KalmanModel, fit_mle, init_state, kalman_filter


def _simulate(n=4000, seed=1, R=1e-4, qa=1e-7, qb=4e-8):
    rng = np.random.default_rng(seed)
    # regressor with plenty of variation so alpha and beta are separately identified
    x = 3.0 + 1.0 * np.sin(np.arange(n) / 40) + np.cumsum(rng.normal(0, 0.01, n))
    alpha = 0.05 + np.cumsum(rng.normal(0, np.sqrt(qa), n))
    beta = 0.34 + np.cumsum(rng.normal(0, np.sqrt(qb), n))
    y = alpha + beta * x + rng.normal(0, np.sqrt(R), n)
    return y, x, alpha, beta


def test_filter_recovers_known_alpha_beta():
    y, x, alpha, beta = _simulate()
    a0, b0, pa0, pb0 = init_state(y, x, 200)
    kf = kalman_filter(y, x, 1e-4, 1e-7, 4e-8, a0, b0, pa0, pb0)
    tail = slice(1000, None)
    assert np.abs(kf["beta"][tail] - beta[tail]).mean() < 0.003     # ~1% of beta
    assert np.abs(kf["alpha"][tail] - alpha[tail]).mean() < 0.01
    z = kf["e"][tail] / np.sqrt(kf["F"][tail])
    assert abs(z.std() - 1.0) < 0.1                                  # well-calibrated innovations


def test_mle_recovers_noise_scale_and_states():
    y, x, alpha, beta = _simulate(seed=3)
    p = fit_mle(y, x, 200, 50)
    assert p["converged"]
    assert 0.5 < p["R"] / 1e-4 < 2.0
    a0, b0, pa0, pb0 = init_state(y, x, 200)
    kf = kalman_filter(y, x, p["R"], p["Qa"], p["Qb"], a0, b0, pa0, pb0)
    assert np.abs(kf["beta"][1000:] - beta[1000:]).mean() < 0.005


def test_model_b_on_market_is_causal_and_sane(cfg, market):
    f = market.frame
    m = KalmanModel(cfg["models"]["B"], SignalRules.from_config(cfg["signal_rules"])).fit(f.iloc[:1500])
    sc = m.score(f)
    assert sc["z"].iloc[300:].notna().all()
    # hedge ratio in COMEX oz per MCX gram: around purity*(1+duty)/31.1 ~ 0.034-0.037
    h = sc["hedge_oz_per_g"].iloc[300:]
    assert h.between(0.025, 0.045).all()
    z1 = m.score(f.iloc[:2000])["z"]
    assert np.allclose(z1.dropna(), sc["z"].iloc[:2000].dropna())
