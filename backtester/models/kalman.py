"""Model B: time-varying hedge regression via a Kalman filter.

    MCX_t   = alpha_t + beta_t * X_t + eps_t,        eps_t ~ N(0, R)
    alpha_t = alpha_{t-1} + eta_a,                   eta_a ~ N(0, Qa)
    beta_t  = beta_{t-1}  + eta_b,                   eta_b ~ N(0, Qb)

X_t is COMEX * USDINR (INR per oz, spec default) or the duty-aware fair value
(`regressor: fair_value`). Prices are carry-adjusted spot equivalents.

(R, Qa, Qb) are estimated by maximum likelihood on the one-step prediction
errors (prediction-error decomposition), with scipy L-BFGS-B, on the training
window only. The traded signal is the standardised innovation

    z_t = e_t / sqrt(F_t),  e_t = MCX_t - (alpha_{t|t-1} + beta_{t|t-1} X_t)

which uses only information up to t. Prices are divided by a scale fixed on the
training window so the variances are O(1) for the optimiser; beta is unchanged
by a common scale.

Caveat: when the filter is well specified its innovations are close to white
noise, so trading them only pays if the basis really has short-horizon mean
reversion that the slowly-moving alpha/beta do not absorb.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .base import SignalModel, SignalRules
from .fair_value import TROY_OZ_G


def kalman_filter(y, x, R, qa, qb, a0, b0, pa0, pb0, burn: int = 0):
    """Two-state random-walk regression filter. Returns predicted states,
    innovations, innovation variances and the Gaussian log-likelihood."""
    y = np.asarray(y, dtype=float).tolist()
    x = np.asarray(x, dtype=float).tolist()
    n = len(y)
    ap, bp, e_out, f_out = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n
    a, b = float(a0), float(b0)
    p00, p01, p11 = float(pa0), 0.0, float(pb0)
    ll = 0.0
    log2pi = math.log(2 * math.pi)
    for t in range(n):
        p00 += qa
        p11 += qb
        xt = x[t]
        e = y[t] - a - b * xt
        h0 = p00 + xt * p01
        h1 = p01 + xt * p11
        F = h0 + xt * h1 + R
        ap[t], bp[t], e_out[t], f_out[t] = a, b, e, F
        if t >= burn:
            ll += -0.5 * (log2pi + math.log(F) + e * e / F)
        k0, k1 = h0 / F, h1 / F
        a += k0 * e
        b += k1 * e
        p00 -= k0 * h0
        p01 -= k0 * h1
        p11 -= k1 * h1
    return {"alpha": np.array(ap), "beta": np.array(bp), "e": np.array(e_out),
            "F": np.array(f_out), "loglik": ll}


def init_state(y, x, n_init: int):
    """Prior: beta from the price ratio over the first bars, alpha 0, loose variances."""
    yy, xx = np.asarray(y[:n_init]), np.asarray(x[:n_init])
    b0 = float(yy.mean() / xx.mean())
    xm = float(xx.mean())
    return 0.0, b0, 0.1 ** 2, (0.1 / xm) ** 2


def fit_mle(y, x, n_init: int = 200, burn: int = 50):
    a0, b0, pa0, pb0 = init_state(y, x, n_init)
    r0 = float(np.var(np.asarray(y) - b0 * np.asarray(x))) * 0.1 + 1e-10
    xm2 = float(np.mean(x)) ** 2
    th0 = np.log([r0, r0 * 1e-2, r0 * 1e-2 / xm2])

    def nll(th):
        R, qa, qb = np.exp(th)
        return -kalman_filter(y, x, R, qa, qb, a0, b0, pa0, pb0, burn)["loglik"] / len(y)

    res = minimize(nll, th0, method="L-BFGS-B", bounds=[(-30.0, 2.0)] * 3,
                   options={"maxiter": 200})
    R, qa, qb = np.exp(res.x)
    return {"R": float(R), "Qa": float(qa), "Qb": float(qb), "nll": float(res.fun),
            "converged": bool(res.success), "n_obs": len(y)}


class KalmanModel(SignalModel):
    name = "B"

    def __init__(self, cfg: dict, rules: SignalRules, purity: float = 0.995):
        super().__init__(cfg, rules)
        self.regressor = cfg.get("regressor", "comex_fx")
        self.init_bars = int(cfg.get("init_bars", 200))
        self.burn = int(cfg.get("burn_in", 50))
        self.max_bars = int(cfg.get("mle_max_bars", 6000))
        self.purity = purity
        self.scale = None

    def _xy(self, d: pd.DataFrame):
        y = d["mcx_se"].to_numpy(float)
        x = d["fv"].to_numpy(float) if self.regressor == "fair_value" else (d["cmx_se"] * d["fx_close"]).to_numpy(float)
        return y, x

    def fit(self, train: pd.DataFrame) -> "KalmanModel":
        sub = train.iloc[-self.max_bars:]
        y, x = self._xy(sub)
        self.scale = float(np.mean(y))
        p = fit_mle(y / self.scale, x / self.scale, self.init_bars, self.burn)
        self.params = p
        self.fitted_params = {k: p[k] for k in ("R", "Qa", "Qb", "converged")}
        return self

    def score(self, data: pd.DataFrame) -> pd.DataFrame:
        if self.scale is None:
            raise RuntimeError("fit() first")
        y, x = self._xy(data)
        ys, xs = y / self.scale, x / self.scale
        a0, b0, pa0, pb0 = init_state(ys, xs, self.init_bars)
        p = self.params
        kf = kalman_filter(ys, xs, p["R"], p["Qa"], p["Qb"], a0, b0, pa0, pb0)
        z = kf["e"] / np.sqrt(kf["F"])
        z[: self.init_bars] = np.nan      # filter still converging
        beta = kf["beta"]
        if self.regressor == "fair_value":
            hedge = beta * self.purity * (1 + data["duty"].to_numpy()) / TROY_OZ_G
        else:
            hedge = beta / 10.0
        return pd.DataFrame({
            "z": z, "alpha": kf["alpha"] * self.scale, "beta": beta,
            "innovation": kf["e"] * self.scale, "hedge_oz_per_g": hedge,
            "z_in": self.rules.z_in, "z_out": self.rules.z_out, "z_stop": self.rules.z_stop,
        }, index=data.index)
