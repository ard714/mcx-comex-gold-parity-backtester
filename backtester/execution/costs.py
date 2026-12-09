"""Transaction costs per leg, all returned in INR as a breakdown dict.

Fills are recorded at the mid/snapshot price; slippage is charged here as a
separate cost (ticks * tick value) so PnL attribution can show it on its own line.

MCX (non-agri commodity futures), per order:
    brokerage   min(flat per order, pct * turnover)
    exchange    MCX transaction charge * turnover (both sides)
    CTT         0.01% of turnover, SELL side only
    stamp       pct of turnover, BUY side only
    SEBI fee    pct of turnover
    GST         18% on (brokerage + exchange + SEBI)
COMEX: USD per contract per side (commission + exchange/clearing/NFA), plus
slippage; converted at the bar's USDINR.
NSE USDINR futures: brokerage, exchange, stamp (buy), SEBI, GST. No CTT/STT.

Every rate is in the config and scaled by `multiplier` for cost-sensitivity runs.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CostModel:
    cfg: dict                 # the `costs` config block
    contracts: dict           # the `contracts` config block
    mcx_contract: str
    multiplier: float = 1.0

    # ------------------------------------------------------------------ MCX
    def mcx(self, lots: float, price_10g: float, side: str) -> dict:
        if lots == 0:
            return _zero()
        c = self.cfg["mcx"]
        spec = self.contracts["mcx"][self.mcx_contract]
        mult = spec["lot_grams"] / spec["quote_grams"]
        lots = abs(lots)
        turnover = lots * mult * price_10g
        brokerage = min(c["brokerage_per_order"], c["brokerage_pct"] * turnover)
        exchange = c["exchange_txn_pct"] * turnover
        sebi = c["sebi_fee_pct"] * turnover
        ctt = c["ctt_sell_pct"] * turnover if side == "sell" else 0.0
        stamp = c["stamp_buy_pct"] * turnover if side == "buy" else 0.0
        gst = c["gst_pct"] * (brokerage + exchange + sebi)
        fees = brokerage + exchange + sebi + ctt + stamp + gst
        slip = c["slippage_ticks"] * spec["tick"] * mult * lots
        return self._out(fees, slip, brokerage=brokerage, exchange=exchange, ctt=ctt,
                         stamp=stamp, sebi=sebi, gst=gst)

    # ---------------------------------------------------------------- COMEX
    def comex(self, lots_by_code: dict, usdinr: float) -> dict:
        fees_usd = slip_usd = 0.0
        for code, lots in lots_by_code.items():
            if lots == 0:
                continue
            c = self.cfg["comex"][code]
            spec = self.contracts["comex"][code]
            n = abs(lots)
            fees_usd += n * (c["commission"] + c["exchange_fees"])
            slip_usd += n * c["slippage_ticks"] * spec["tick"] * spec["oz"]
        return self._out(fees_usd * usdinr, slip_usd * usdinr, fees_usd=fees_usd, slippage_usd=slip_usd)

    # ---------------------------------------------------------------- USDINR
    def usdinr(self, lots: float, price: float, side: str) -> dict:
        if lots == 0:
            return _zero()
        c = self.cfg["usdinr"]
        spec = self.contracts["usdinr"]
        lots = abs(lots)
        turnover = lots * spec["lot_usd"] * price
        brokerage = c["brokerage_per_order"]
        exchange = c["exchange_txn_pct"] * turnover
        sebi = c["sebi_fee_pct"] * turnover
        stamp = c["stamp_buy_pct"] * turnover if side == "buy" else 0.0
        gst = c["gst_pct"] * (brokerage + exchange + sebi)
        slip = c["slippage_ticks"] * spec["tick"] * spec["lot_usd"] * lots
        return self._out(brokerage + exchange + sebi + stamp + gst, slip,
                         brokerage=brokerage, exchange=exchange, stamp=stamp, sebi=sebi, gst=gst)

    def _out(self, fees: float, slippage: float, **detail) -> dict:
        m = self.multiplier
        d = {k: v * m for k, v in detail.items()}
        d.update(fees=fees * m, slippage=slippage * m, total=(fees + slippage) * m)
        return d


def _zero() -> dict:
    return {"fees": 0.0, "slippage": 0.0, "total": 0.0}
