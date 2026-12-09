import numpy as np
import pandas as pd
import pytest

from backtester.data.calendars import IST
from backtester.data.duty import DutyTable
from backtester.models.fair_value import landed_fair_value, log_basis


def test_fair_value_hand_computed():
    # COMEX $2400/oz, USDINR 83.50, 995 purity, 6% duty (5% BCD + 1% AIDC)
    #   2400 * 83.5                = 200,400.00   INR per fine troy oz
    #   * 10 / 31.1035             =  64,430.048  INR per 10 g fine
    #   * 0.995                    =  64,107.898  INR per 10 g of 995 gold
    #   * 1.06                     =  67,954.372  landed, duty paid (no GST)
    fv = landed_fair_value(2400.0, 83.5, 0.06, purity=0.995)
    assert fv == pytest.approx(67954.372, abs=0.01)
    assert landed_fair_value(2400.0, 83.5, 0.15) == pytest.approx(73724.082, abs=0.01)


def test_fair_value_on_tariff_value():
    # duty charged on tariff value $2350/oz at customs FX 83.20 instead of market
    #   k * purity * (2400*83.5 + 0.06*2350*83.2) = 0.3215 * 0.995 * 212,131.2
    fv = landed_fair_value(2400.0, 83.5, 0.06, purity=0.995, tariff_usd_oz=2350.0, customs_fx=83.2)
    assert fv == pytest.approx(67860.705, abs=0.01)
    # tariff value equal to the market price reproduces the market-base formula
    same = landed_fair_value(2400.0, 83.5, 0.06, tariff_usd_oz=2400.0, customs_fx=83.5)
    assert same == pytest.approx(landed_fair_value(2400.0, 83.5, 0.06))


def test_log_basis_sign():
    assert log_basis(101.0, 100.0) > 0          # MCX rich
    assert log_basis(100.0, 100.0) == 0.0


def test_duty_table_lookup_and_announcement_time():
    cfg = {"use_announcement_time": True, "table": [
        {"date": "2022-07-01", "bcd": 0.125, "aidc": 0.025},
        {"date": "2024-07-23", "bcd": 0.05, "aidc": 0.01, "announced": "2024-07-23 12:00"},
        {"date": "2026-05-13", "bcd": 0.10, "aidc": 0.05}],
        "scenarios": {"uae_cepa": [{"date": "2026-05-13", "total": 0.14}]}}
    t = pd.DatetimeIndex(["2024-07-23 11:30", "2024-07-23 12:00", "2026-05-12 23:00",
                          "2026-05-13 09:30"]).tz_localize(IST)
    rates = DutyTable.from_config(cfg).rate_at(t)
    assert np.allclose(rates, [0.15, 0.06, 0.06, 0.15])
    cepa = DutyTable.from_config(cfg, scenario="uae_cepa").rate_at(t)
    assert np.allclose(cepa, [0.15, 0.06, 0.06, 0.14])
    no_ann = DutyTable.from_config({**cfg, "use_announcement_time": False}).rate_at(t)
    assert np.allclose(no_ann[:2], [0.06, 0.06])   # effective from 00:00 IST


def test_market_basis_uses_duty_table(market):
    f = market.frame
    pre = f.loc[:"2024-07-22", "duty"].unique()
    post = f.loc["2024-07-24":, "duty"].unique()
    assert list(pre) == [0.15] and list(post) == [0.06]
    # naive constant-duty basis is shifted by ln(1.06/1.15) after the cut
    shift = (f.loc["2024-08":, "basis_naive"] - f.loc["2024-08":, "basis"]).mean()
    assert shift == pytest.approx(np.log(1.06 / 1.15), abs=1e-9)
