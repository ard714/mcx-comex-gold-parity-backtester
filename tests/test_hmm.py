import numpy as np
import pandas as pd

from backtester.models.base import SignalRules
from backtester.models.hmm import GaussianHMM2, HMMGatedModel


def _two_state(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        s[t] = s[t - 1] if rng.random() > (0.01 if s[t - 1] == 0 else 0.02) else 1 - s[t - 1]
    x = np.where(s == 0, rng.normal(0, 1e-3, n), rng.normal(0, 4e-3, n))
    return x, s


def test_hmm_recovers_states_and_variances():
    x, s = _two_state()
    h = GaussianHMM2(n_iter=80).fit(x)
    lo = int(np.argmin(h.var))
    assert np.sqrt(h.var[lo]) == np.clip(np.sqrt(h.var[lo]), 0.8e-3, 1.25e-3)
    assert np.sqrt(h.var[1 - lo]) == np.clip(np.sqrt(h.var[1 - lo]), 3.2e-3, 5e-3)
    acc = ((h.gamma[lo] > 0.5) == (s == 0)).mean()
    assert acc > 0.9


def test_hmm_filter_is_causal():
    x, _ = _two_state(2000)
    h = GaussianHMM2(n_iter=30).fit(x)
    full = h.filter(x)
    part = h.filter(x[:1200])
    assert np.allclose(full[:1200], part)


def test_hmm_gated_model_identifies_mean_reverting_state(market):
    m = HMMGatedModel({"lookback": 150, "n_iter": 30, "p_threshold": 0.6},
                      SignalRules()).fit(market.frame.iloc[:2500])
    fp = m.fitted_params
    assert fp["slope_mr"] < fp["slope_other"]
    sc = m.score(market.frame)
    assert sc["regime_ok"].dtype == bool and sc["p_mr"].dropna().between(0, 1).all()
