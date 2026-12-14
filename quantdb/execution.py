"""Fill, slippage and commission models.

Defaults (GUESS, change per broker):
* Options fill at mid plus ``slippage`` of the half-spread toward the bad side
  (0 = mid, 1 = cross the full spread to the bid/ask). Default 0.5.
* Equities fill at the bar close plus ``equity_slippage_bps``.
* Commissions: Charles Schwab / thinkorswim schedule (``CommissionModel.schwab()``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .data.models import OptionQuote, Slice
from .instruments import OptionContract, Symbol


@dataclass
class CommissionModel:
    """Broker commission plus pass-through regulatory fees, per fill.

    Regulatory fees (checked December 2026, approximate; they change several times a year):
    * ORF (Options Regulatory Fee): ~$0.002 per contract, buys and sells.
    * FINRA TAF: ~$0.00279 per option contract, sells only.
    * SEC Section 31 fee: $20.60 per $1M of sale proceeds (since 2026-04-04), sells only.
    * OCC clearing: ~$0.055 per contract where the broker passes it through (GUESS: Schwab does not).
    """
    per_contract: float = 0.65
    per_share: float = 0.0
    min_per_order: float = 0.0
    exercise_fee: float = 0.0
    btc_waiver_price: float = 0.0  # buy-to-close at or below this price pays no commission
    orf_per_contract: float = 0.0
    finra_taf_per_contract: float = 0.0
    sec_fee_per_million: float = 0.0
    occ_per_contract: float = 0.0
    name: str = "custom"

    @classmethod
    def schwab(cls) -> "CommissionModel":
        """Charles Schwab / thinkorswim: $0.65 per contract, $0 stock trades, $0 exercise/assignment,
        no commission on buy-to-close at $0.05 or less, plus pass-through regulatory fees."""
        return cls(0.65, 0.0, 0.0, 0.0, 0.05, 0.002, 0.00279, 20.60, 0.0, "schwab")

    @classmethod
    def ibkr(cls) -> "CommissionModel":
        """Interactive Brokers Pro fixed: $0.65/contract, $1 order minimum (premium-based tiers not modeled)."""
        return cls(0.65, 0.005, 1.0, 0.0, 0.0, 0.002, 0.00279, 20.60, 0.0, "ibkr")

    @classmethod
    def tastytrade(cls) -> "CommissionModel":
        """tastytrade: $1/contract to open (cap $10/leg not modeled), $0 to close, + clearing $0.10."""
        return cls(1.0, 0.0, 0.0, 0.0, math.inf, 0.002, 0.00279, 20.60, 0.10, "tastytrade")

    @classmethod
    def zero(cls) -> "CommissionModel":
        return cls(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "zero")

    def fee(self, symbol: Symbol, quantity: int, price: float = 0.0, closing: bool = False) -> float:
        n = abs(quantity)
        if not isinstance(symbol, OptionContract):
            fee = n * self.per_share
            if quantity < 0:
                fee += n * price * self.sec_fee_per_million / 1e6
            return fee
        commission = n * self.per_contract
        if closing and quantity > 0 and price <= self.btc_waiver_price:
            commission = 0.0  # buy-to-close waiver (tastytrade uses inf: every close is free)
        if closing and quantity < 0 and self.btc_waiver_price == math.inf:
            commission = 0.0  # sell-to-close free as well on brokers that do not charge to close
        reg = n * (self.orf_per_contract + self.occ_per_contract)
        if quantity < 0:
            reg += n * self.finra_taf_per_contract
            reg += n * price * symbol.multiplier * self.sec_fee_per_million / 1e6
        return round(commission + reg, 4)


@dataclass
class FillModel:
    slippage: float = 0.5
    equity_slippage_bps: float = 1.0
    max_volume_pct: float | None = None  # GUESS: no volume cap by default; chains often lack volume

    def option_price(self, quote: OptionQuote, quantity: int) -> float | None:
        if quote.ask <= 0 and quote.bid <= 0:
            return None
        mid = quote.mid
        half = 0.5 * quote.spread
        if quantity > 0:
            return min(mid + self.slippage * half, quote.ask if quote.ask > 0 else mid + half)
        return max(mid - self.slippage * half, quote.bid if quote.bid > 0 else 0.0)

    def equity_price(self, price: float, quantity: int) -> float:
        adj = price * self.equity_slippage_bps / 10_000
        return price + adj if quantity > 0 else price - adj

    def price(self, symbol: Symbol, quantity: int, data: Slice) -> float | None:
        if isinstance(symbol, OptionContract):
            q = data.option_quote(symbol)
            return self.option_price(q, quantity) if q else None
        bar = data.bars.get(symbol)
        return self.equity_price(bar.close, quantity) if bar else None
