"""Hedge sizing with integer lots.

The MCX leg is sized in whole lots. The ideal COMEX hedge (in troy oz) follows
from the hedge ratio; it is then rounded to whole GC (100 oz) and MGC (10 oz)
contracts. The difference is an unhedged gold position whose PnL is reported
as the `lot_rounding` attribution line.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..models.fair_value import TROY_OZ_G


@dataclass
class LotFill:
    lots: dict              # contract code -> signed lots
    oz: float               # signed oz actually hedged
    target_oz: float
    residual_oz: float      # target - actual (unhedged, signed)


def round_comex_lots(target_oz: float, contracts: dict, codes: list[str], max_lots: int = 10**6) -> LotFill:
    """Closest whole-lot combination to `target_oz` (ties -> fewer contracts).

    contracts: config `contracts.comex` block, e.g. {"GC": {"oz": 100}, "MGC": {"oz": 10}}.
    Exhaustive over the big contract, nearest for the small one, so the result is
    optimal for up to two contract sizes.
    """
    sign = -1.0 if target_oz < 0 else 1.0
    t = abs(target_oz)
    sizes = sorted(((contracts[c]["oz"], c) for c in codes), reverse=True)
    if len(sizes) == 1:
        oz, code = sizes[0]
        n = min(int(round(t / oz)), max_lots)
        return LotFill({code: sign * n}, sign * n * oz, target_oz, target_oz - sign * n * oz)
    (big, bc), (small, sc) = sizes[0], sizes[1]
    best = None
    for nb in range(0, min(int(math.ceil(t / big)), max_lots) + 1):
        rem = t - nb * big
        for ns in {math.floor(rem / small), math.ceil(rem / small)}:
            ns = max(0, min(ns, max_lots))
            resid = abs(t - nb * big - ns * small)
            key = (round(resid, 9), nb + ns)
            if best is None or key < best[0]:
                best = (key, nb, ns)
    _, nb, ns = best
    oz = sign * (nb * big + ns * small)
    return LotFill({bc: sign * nb, sc: sign * ns}, oz, target_oz, target_oz - oz)


def mcx_grams(lots: float, spec: dict) -> float:
    return lots * spec["lot_grams"]


def residual_grams(residual_oz: float, hedge_oz_per_g: float) -> float:
    """MCX grams left unhedged by the rounding (in MCX-gram equivalents)."""
    return residual_oz / hedge_oz_per_g if hedge_oz_per_g else float("nan")


def fx_hedge_lots(mcx_notional_inr: float, usdinr: float, lot_usd: float) -> int:
    """Long MCX / short COMEX leaves you long USD vs INR by the MCX notional.
    The hedge sells that many USD in NSE USDINR futures (sign: opposite of MCX)."""
    usd = mcx_notional_inr / usdinr
    return -int(round(usd / lot_usd))


def quantity_hedge_oz_per_g(purity: float) -> float:
    return purity / TROY_OZ_G
