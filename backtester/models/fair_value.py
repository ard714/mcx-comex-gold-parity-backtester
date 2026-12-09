"""Landed-parity fair value of MCX gold.

    FV_t = COMEX_t ($/troy oz) * USDINR_t * (10 / 31.1035) * purity * (1 + duty_t)

COMEX GC quotes USD per fine troy ounce; MCX GOLD quotes INR per 10 g of 995 gold.
With `tariff_value` given, duty is charged on the CBIC tariff value instead of the
market price (this is how customs actually assesses it):

    FV_t = k * purity * (COMEX_t * USDINR_t + duty_t * TV_t * FX_customs_t)

GST (3%) is not part of MCX futures prices and is not added.
"""
from __future__ import annotations

import numpy as np

TROY_OZ_G = 31.1035


def landed_fair_value(comex_usd_oz, usdinr, duty, purity: float = 0.995, quote_grams: float = 10.0,
                      tariff_usd_oz=None, customs_fx=None):
    k = quote_grams / TROY_OZ_G
    comex_usd_oz = np.asarray(comex_usd_oz, dtype=float)
    usdinr = np.asarray(usdinr, dtype=float)
    duty = np.asarray(duty, dtype=float)
    if tariff_usd_oz is None:
        return comex_usd_oz * usdinr * k * purity * (1.0 + duty)
    fx_c = usdinr if customs_fx is None else np.asarray(customs_fx, dtype=float)
    return k * purity * (comex_usd_oz * usdinr + duty * np.asarray(tariff_usd_oz) * fx_c)


def log_basis(mcx_price, fair_value):
    """basis_t = ln(MCX_t) - ln(FV_t). Positive = MCX rich vs landed parity."""
    return np.log(np.asarray(mcx_price, dtype=float)) - np.log(np.asarray(fair_value, dtype=float))
