"""Fill, slippage and commission models.

Defaults (GUESS, change per broker):
* Options fill at mid plus ``slippage`` of the half-spread toward the bad side
  (0 = mid, 1 = cross the full spread to the bid/ask). Default 0.5.
* Equities fill at the bar close plus ``equity_slippage_bps``.
* Commissions: $0.65 per option contract, $0 per share (typical US retail broker).
"""
from __future__ import annotations

from dataclasses import dataclass

from .data.models import OptionQuote, Slice
from .instruments import OptionContract, Symbol


@dataclass
class CommissionModel:
    per_contract: float = 0.65
    per_share: float = 0.0
    min_per_order: float = 0.0
    exercise_fee: float = 0.0

    def fee(self, symbol: Symbol, quantity: int) -> float:
        if isinstance(symbol, OptionContract):
            return abs(quantity) * self.per_contract
        return abs(quantity) * self.per_share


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
