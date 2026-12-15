"""Market data objects delivered to algorithms."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Callable, Iterable, Iterator

from ..greeks import Greeks, bs_greeks, implied_vol
from ..instruments import OptionContract, OptionRight


@dataclass(frozen=True)
class Bar:
    time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    @property
    def price(self) -> float:
        return self.close


@dataclass
class OptionQuote:
    contract: OptionContract
    bid: float
    ask: float
    underlying_price: float
    time: datetime
    last: float | None = None
    volume: float = 0.0
    open_interest: float = 0.0
    iv: float | None = None
    greeks: Greeks | None = None

    @property
    def mid(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return 0.5 * (self.bid + self.ask)
        return self.ask or self.bid or (self.last or 0.0)

    @property
    def spread(self) -> float:
        return max(self.ask - self.bid, 0.0)

    @property
    def dte(self) -> int:
        return (self.contract.expiry - self.time.date()).days

    # convenience accessors so strategies read like QuantConnect code
    @property
    def strike(self) -> float:
        return self.contract.strike

    @property
    def expiry(self) -> date:
        return self.contract.expiry

    @property
    def right(self) -> OptionRight:
        return self.contract.right

    @property
    def delta(self) -> float:
        return self.greeks.delta if self.greeks else 0.0

    @property
    def gamma(self) -> float:
        return self.greeks.gamma if self.greeks else 0.0

    @property
    def theta(self) -> float:
        return self.greeks.theta if self.greeks else 0.0

    @property
    def vega(self) -> float:
        return self.greeks.vega if self.greeks else 0.0

    @property
    def symbol(self) -> str:
        return self.contract.symbol

    def ensure_greeks(self, rate: float, div_yield: float = 0.0) -> None:
        """Fill in IV and Greeks from the mid price when the source did not supply them."""
        if self.greeks is not None and self.iv is not None:
            return
        t = max(self.dte, 0) / 365.0
        c = self.contract
        if self.iv is None:
            self.iv = implied_vol(self.mid, self.underlying_price, c.strike, t, rate, c.is_call, div_yield)
        if self.greeks is None and self.iv is not None:
            self.greeks = bs_greeks(self.underlying_price, c.strike, t, rate, self.iv, c.is_call, div_yield)


@dataclass
class OptionChain:
    underlying: str
    underlying_price: float
    time: datetime
    quotes: list[OptionQuote] = field(default_factory=list)

    def __iter__(self) -> Iterator[OptionQuote]:
        return iter(self.quotes)

    def __len__(self) -> int:
        return len(self.quotes)

    def _new(self, quotes: Iterable[OptionQuote]) -> "OptionChain":
        return OptionChain(self.underlying, self.underlying_price, self.time, list(quotes))

    def filter(self, pred: Callable[[OptionQuote], bool]) -> "OptionChain":
        return self._new(q for q in self.quotes if pred(q))

    def calls(self) -> "OptionChain":
        return self.filter(lambda q: q.contract.is_call)

    def puts(self) -> "OptionChain":
        return self.filter(lambda q: not q.contract.is_call)

    def dte_between(self, lo: int, hi: int) -> "OptionChain":
        return self.filter(lambda q: lo <= q.dte <= hi)

    def strikes_around(self, n: int) -> "OptionChain":
        """Keep the n strikes on each side of the at-the-money strike."""
        strikes = sorted({q.strike for q in self.quotes})
        if not strikes:
            return self._new([])
        atm = min(range(len(strikes)), key=lambda i: abs(strikes[i] - self.underlying_price))
        keep = set(strikes[max(0, atm - n): atm + n + 1])
        return self.filter(lambda q: q.strike in keep)

    def expiries(self) -> list[date]:
        return sorted({q.expiry for q in self.quotes})

    def strikes(self) -> list[float]:
        return sorted({q.strike for q in self.quotes})

    def expiry_nearest_dte(self, target_dte: int) -> date | None:
        exps = self.expiries()
        if not exps:
            return None
        today = self.time.date()
        return min(exps, key=lambda e: abs((e - today).days - target_dte))

    def for_expiry(self, expiry: date) -> "OptionChain":
        return self.filter(lambda q: q.expiry == expiry)

    def nearest_strike(self, strike: float, right: OptionRight, expiry: date | None = None) -> OptionQuote | None:
        cands = [q for q in self.quotes if q.right == right and (expiry is None or q.expiry == expiry)]
        return min(cands, key=lambda q: abs(q.strike - strike), default=None)

    def nearest_delta(self, delta: float, right: OptionRight, expiry: date | None = None) -> OptionQuote | None:
        """Contract whose delta is closest to `delta` (use negative values for puts)."""
        cands = [q for q in self.quotes if q.right == right and q.greeks is not None
                 and (expiry is None or q.expiry == expiry)]
        return min(cands, key=lambda q: abs(q.delta - delta), default=None)

    def atm(self, right: OptionRight, expiry: date | None = None) -> OptionQuote | None:
        return self.nearest_strike(self.underlying_price, right, expiry)

    def get(self, contract: OptionContract) -> OptionQuote | None:
        for q in self.quotes:
            if q.contract == contract:
                return q
        return None


@dataclass
class Slice:
    """Everything known at one time step."""
    time: datetime
    bars: dict[str, Bar] = field(default_factory=dict)
    chains: dict[str, OptionChain] = field(default_factory=dict)
    # every quote the engine knows about this step (unfiltered chains + held contracts)
    quotes: dict[OptionContract, OptionQuote] = field(default_factory=dict, repr=False)
    # "close" (the normal end-of-day step) or "open" (an extra step at the open, only for
    # algorithms that set ``trade_at_open``; its bars hold the open price only, nothing later)
    session: str = "close"

    def option_quote(self, contract: OptionContract) -> OptionQuote | None:
        q = self.quotes.get(contract)
        if q is not None:
            return q
        chain = self.chains.get(contract.underlying)
        return chain.get(contract) if chain else None

    def price(self, symbol) -> float | None:
        if isinstance(symbol, OptionContract):
            q = self.option_quote(symbol)
            return q.mid if q else None
        bar = self.bars.get(symbol)
        return bar.close if bar else None
