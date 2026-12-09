import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtester.config import load_config  # noqa: E402
from backtester.data.pipeline import build_market  # noqa: E402


def small_config(**overrides):
    """Full config with a shorter synthetic sample so tests run fast."""
    base = {
        "data": {"synthetic": {"start": "2024-01-01", "end": "2024-12-31"}},
        "alignment": {"freq": "60min", "max_staleness": {"mcx": "60min", "comex": "60min", "usdinr": "60min"}},
        "walk_forward": {"train_months": 4, "test_months": 2},
        "signal_rules": {"max_hold_bars": 150, "cooldown_bars": 15},
        "models": {"A": {"lookback": 150, "optimize": False}, "C": {"lookback": 150, "n_iter": 25, "feature_bars": 15},
                   "B": {"mle_max_bars": 1500}},
    }
    from backtester.config import deep_merge
    return load_config(ROOT / "configs" / "gold_spread.yaml", deep_merge(base, overrides))


@pytest.fixture(scope="session")
def cfg():
    return small_config()


@pytest.fixture(scope="session")
def market(cfg):
    return build_market(cfg)
