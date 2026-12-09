"""Walk-forward: fit on a training window, trade the following test window, roll.

For each fold the model is fitted on [train_start, train_end) only, then scored
on [train_start, test_end) so rolling windows / the filter are warm, and only
the [train_end, test_end) rows are kept. The kept rows are stitched into one
out-of-sample signal and the engine runs once over the whole OOS period, so
positions can carry across fold boundaries exactly as they would live.
"""
from __future__ import annotations

import pandas as pd

from ..models.base import SignalModel, SignalRules
from ..models.hmm import HMMGatedModel
from ..models.kalman import KalmanModel
from ..models.zscore import ZScoreModel


def make_model(name: str, cfg: dict) -> SignalModel:
    rules = SignalRules.from_config(cfg["signal_rules"])
    mc = cfg["models"]
    if name == "A":
        return ZScoreModel(mc["A"], rules, "basis")
    if name == "A_naive":
        m = ZScoreModel(mc.get("A_naive", mc["A"]), rules, "basis_naive")
        m.name = "A_naive"
        return m
    if name == "B":
        return KalmanModel(mc["B"], rules, float(cfg["fair_value"]["purity"]))
    if name == "C":
        return HMMGatedModel(mc["C"], rules)
    raise ValueError(f"unknown model {name!r}")


def make_folds(index: pd.DatetimeIndex, train_months: int, test_months: int, window: str = "rolling"):
    start, end = index[0], index[-1]
    folds = []
    first_train = start
    train_end = start + pd.DateOffset(months=train_months)
    while train_end < end:
        test_end = min(train_end + pd.DateOffset(months=test_months), end + pd.Timedelta(seconds=1))
        train_start = first_train if window == "expanding" else train_end - pd.DateOffset(months=train_months)
        folds.append((train_start, train_end, test_end))
        train_end = test_end
    return folds


def walk_forward(frame: pd.DataFrame, name: str, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    wf = cfg["walk_forward"]
    folds = make_folds(frame.index, int(wf["train_months"]), int(wf["test_months"]), wf.get("window", "rolling"))
    if not folds:
        raise ValueError("not enough data for one walk-forward fold")
    parts, info = [], []
    for k, (a, b, c) in enumerate(folds):
        train = frame[(frame.index >= a) & (frame.index < b)]
        window = frame[(frame.index >= a) & (frame.index < c)]
        model = make_model(name, cfg).fit(train)
        sc = model.score(window)
        test = sc[sc.index >= b]
        test = test.assign(fold=k)
        parts.append(test)
        info.append({"fold": k, "train_start": a, "train_end": b, "test_end": c,
                     "train_bars": len(train), "test_bars": len(test), **model.fitted_params})
    return pd.concat(parts), pd.DataFrame(info)
