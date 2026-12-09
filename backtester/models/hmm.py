"""Model C: 2-state Gaussian HMM on basis changes, gating model A's z-score.

* Feature: x_t = basis_t - basis_{t-h} (h = feature_bars).
* A 2-state Gaussian HMM is fitted by EM (Baum-Welch) on the training window.
  (hmmlearn is optional; this implementation needs only numpy.)
* Which state is "mean-reverting" is decided on the training window: for each
  state, regress x_t on (basis_{t-h} - mean) weighted by the smoothed state
  probabilities; the state with the more negative slope (stronger pull back to
  the mean) is the mean-reverting one.
* Out of sample, only FILTERED probabilities are used (forward pass, data <= t).
  Smoothed probabilities use the future and would be lookahead.
* Entries are allowed only when P(mean-reverting | data <= t) > p_threshold.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .base import SignalModel, SignalRules
from .zscore import rolling_z


class GaussianHMM2:
    def __init__(self, n_iter: int = 60, tol: float = 1e-6, var_floor: float = 1e-12):
        self.n_iter, self.tol, self.var_floor = n_iter, tol, var_floor

    def _emis(self, x):
        out = []
        for s in range(2):
            v = self.var[s]
            out.append(np.exp(-0.5 * (x - self.mu[s]) ** 2 / v) / math.sqrt(2 * math.pi * v) + 1e-300)
        return out[0].tolist(), out[1].tolist()

    def _forward(self, b0, b1):
        a00, a01 = self.A[0]
        a10, a11 = self.A[1]
        n = len(b0)
        f0, f1, c = [0.0] * n, [0.0] * n, [0.0] * n
        p0, p1 = self.pi
        for t in range(n):
            if t:
                p0, p1 = f0[t - 1] * a00 + f1[t - 1] * a10, f0[t - 1] * a01 + f1[t - 1] * a11
            u0, u1 = p0 * b0[t], p1 * b1[t]
            s = u0 + u1
            f0[t], f1[t], c[t] = u0 / s, u1 / s, s
        return f0, f1, c

    def fit(self, x: np.ndarray) -> "GaussianHMM2":
        x = np.asarray(x, dtype=float)
        dev = np.abs(x - x.mean())
        q = np.quantile(dev, 0.7)
        lo, hi = x[dev <= q], x[dev > q]
        self.mu = [float(lo.mean()), float(hi.mean())]
        self.var = [float(lo.var()) + self.var_floor, float(hi.var()) + self.var_floor]
        self.A = [[0.99, 0.01], [0.02, 0.98]]
        self.pi = [0.5, 0.5]
        prev_ll = -np.inf
        n = len(x)
        for it in range(self.n_iter):
            b0, b1 = self._emis(x)
            f0, f1, c = self._forward(b0, b1)
            ll = float(np.sum(np.log(c)))
            a00, a01 = self.A[0]
            a10, a11 = self.A[1]
            g0, g1 = [0.0] * n, [0.0] * n
            r0, r1 = 1.0, 1.0
            x00 = x01 = x10 = x11 = 0.0
            g0[-1], g1[-1] = f0[-1], f1[-1]
            for t in range(n - 2, -1, -1):
                # backward variables (scaled), beta_t
                w0, w1 = r0 * b0[t + 1] / c[t + 1], r1 * b1[t + 1] / c[t + 1]
                x00 += f0[t] * a00 * w0
                x01 += f0[t] * a01 * w1
                x10 += f1[t] * a10 * w0
                x11 += f1[t] * a11 * w1
                r0, r1 = a00 * w0 + a01 * w1, a10 * w0 + a11 * w1
                g0[t], g1[t] = f0[t] * r0, f1[t] * r1
            G = np.vstack([g0, g1])
            G /= G.sum(axis=0, keepdims=True)
            self.pi = G[:, 0].tolist()
            s0, s1 = x00 + x01, x10 + x11
            self.A = [[x00 / s0, x01 / s0], [x10 / s1, x11 / s1]]
            for s in range(2):
                w = G[s]
                self.mu[s] = float((w * x).sum() / w.sum())
                self.var[s] = float((w * (x - self.mu[s]) ** 2).sum() / w.sum()) + self.var_floor
            self.gamma = G
            if abs(ll - prev_ll) < self.tol * abs(ll):
                break
            prev_ll = ll
        self.loglik = ll
        self.n_iter_run = it + 1
        return self

    def filter(self, x: np.ndarray) -> np.ndarray:
        """P(state | x_1..x_t) for every t: causal."""
        b0, b1 = self._emis(np.asarray(x, dtype=float))
        f0, f1, _ = self._forward(b0, b1)
        return np.vstack([f0, f1]).T


class HMMGatedModel(SignalModel):
    name = "C"

    def __init__(self, cfg: dict, rules: SignalRules, basis_col: str = "basis"):
        super().__init__(cfg, rules)
        self.lookback = int(cfg.get("lookback", 290))
        self.h = int(cfg.get("feature_bars", 1))
        self.p_threshold = float(cfg.get("p_threshold", 0.6))
        self.n_iter = int(cfg.get("n_iter", 60))
        self.basis_col = basis_col

    def _feature(self, b: pd.Series) -> pd.Series:
        return b.diff(self.h)

    def fit(self, train: pd.DataFrame) -> "HMMGatedModel":
        b = train[self.basis_col]
        x = self._feature(b)
        ok = x.notna()
        self.hmm = GaussianHMM2(self.n_iter).fit(x[ok].to_numpy())
        G = self.hmm.gamma
        lag = (b.shift(self.h) - b.mean())[ok].to_numpy()   # level at the start of the change
        y = x[ok].to_numpy()
        slopes = []
        for s in range(2):
            w = G[s]
            mask = np.isfinite(lag)
            ww, xx, yy = w[mask], lag[mask], y[mask]
            xm, ym = (ww * xx).sum() / ww.sum(), (ww * yy).sum() / ww.sum()
            slopes.append(float((ww * (xx - xm) * (yy - ym)).sum() / (ww * (xx - xm) ** 2).sum()))
        self.mr_state = int(np.argmin(slopes))
        self.fitted_params = {"mr_state": self.mr_state, "slope_mr": slopes[self.mr_state],
                              "slope_other": slopes[1 - self.mr_state],
                              "vol_mr": math.sqrt(self.hmm.var[self.mr_state]),
                              "vol_other": math.sqrt(self.hmm.var[1 - self.mr_state]),
                              "p_stay_mr": self.hmm.A[self.mr_state][self.mr_state]}
        return self

    def score(self, data: pd.DataFrame) -> pd.DataFrame:
        b = data[self.basis_col]
        out = rolling_z(b, self.lookback)
        x = self._feature(b)
        ok = x.notna().to_numpy()
        p = np.full(len(b), np.nan)
        p[ok] = self.hmm.filter(x[ok].to_numpy())[:, self.mr_state]
        out["p_mr"] = p
        out["regime_ok"] = np.nan_to_num(p, nan=0.0) > self.p_threshold
        out["basis"] = b
        out["z_in"], out["z_out"], out["z_stop"] = self.rules.z_in, self.rules.z_out, self.rules.z_stop
        return out
