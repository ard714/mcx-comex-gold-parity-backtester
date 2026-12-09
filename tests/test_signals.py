import numpy as np
import pandas as pd

from backtester.models.base import PositionStateMachine, SignalRules
from backtester.models.zscore import ZScoreModel, rolling_z

R = SignalRules(z_in=2.0, z_out=0.5, z_stop=4.0, max_hold_bars=5, cooldown_bars=2)


def run(zs, **kw):
    sm = PositionStateMachine(R)
    return [sm.step(z, **kw) for z in zs]


def test_entry_direction_and_take_profit():
    out = run([0.0, 2.5, 1.0, 0.4])
    assert [d for d, _ in out] == [0, -1, -1, 0]          # MCX rich -> short basis
    assert out[1][1] == "entry" and out[3][1] == "exit"
    out = run([-2.5, -0.4])
    assert [d for d, _ in out] == [1, 0]


def test_no_entry_beyond_stop_and_stop_loss_with_cooldown():
    assert run([4.5])[0] == (0, None)                      # too far: no entry
    out = run([2.5, 4.1, 2.5, 2.5, 2.5])
    assert out[1] == (0, "stop")
    assert [d for d, _ in out[2:]] == [0, 0, -1]           # 2-bar cooldown


def test_time_stop():
    out = run([2.5, 2.5, 2.5, 2.5, 2.5, 2.5])
    assert out[5] == (0, "time")


def test_regime_and_entry_blocks():
    assert run([2.5], regime_ok=False)[0] == (0, None)
    assert run([2.5], entries_allowed=False)[0] == (0, None)


def test_rolling_z_excludes_current_bar():
    x = pd.Series(np.r_[np.zeros(10) + np.random.default_rng(0).normal(0, 1, 10), 50.0])
    z = rolling_z(x, 10)["z"]
    past = x.iloc[:10]
    assert np.isclose(z.iloc[-1], (50 - past.mean()) / past.std())
    assert z.iloc[:10].isna().all()


def test_model_a_fit_picks_from_grid(market):
    cfg = {"lookback": 100, "optimize": True, "grid": {"lookback": [50, 100], "z_in": [1.5, 2.5]},
           "quick_sim_cost_bps": 3.0}
    m = ZScoreModel(cfg, R.with_(max_hold_bars=100)).fit(market.frame.iloc[:2000])
    assert m.lookback in (50, 100) and m.rules.z_in in (1.5, 2.5)
    sc = m.score(market.frame)
    assert set(["z", "z_in", "roll_mean", "roll_std"]) <= set(sc.columns)
