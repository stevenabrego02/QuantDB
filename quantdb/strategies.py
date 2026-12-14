"""Multi-leg option strategy builders.

Every builder returns an ``OptionStrategy`` whose legs are per one unit. ``algo.buy(strategy, n)``
trades the legs as written; ``algo.sell(strategy, n)`` trades the opposite of every leg.
Convention follows QuantConnect: legs are written the way the strategy is usually traded, so
``buy(iron_condor(...))`` and ``buy(iron_butterfly(...))`` open the credit (short-volatility)
versions, and ``buy(straddle(...))`` is a long straddle.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .data.models import OptionChain, OptionQuote
from .instruments import OptionContract, OptionRight
from .orders import Leg


@dataclass
class OptionStrategy:
    name: str
    legs: list[Leg]

    def contracts(self) -> list[OptionContract]:
        return [leg.symbol for leg in self.legs if isinstance(leg.symbol, OptionContract)]


def _q(chain: OptionChain, right: OptionRight, expiry: date, strike: float | None = None,
       delta: float | None = None) -> OptionQuote:
    if delta is not None:
        q = chain.nearest_delta(delta, right, expiry)
    else:
        q = chain.nearest_strike(strike, right, expiry)
    if q is None:
        raise ValueError(f"no {right.name} contract for {expiry} near strike={strike} delta={delta}")
    return q


def _pick(chain, right, expiry, strike=None, delta=None) -> OptionContract:
    return _q(chain, right, expiry, strike, delta).contract


class OptionStrategies:
    @staticmethod
    def single(contract: OptionContract) -> OptionStrategy:
        return OptionStrategy("single", [Leg(contract, 1)])

    @staticmethod
    def covered_call(chain: OptionChain, expiry: date, strike: float | None = None,
                     delta: float | None = None) -> OptionStrategy:
        """Long 100 shares + short 1 call."""
        c = _pick(chain, OptionRight.CALL, expiry, strike, delta)
        return OptionStrategy("covered_call", [Leg(chain.underlying, c.multiplier), Leg(c, -1)])

    @staticmethod
    def protective_put(chain: OptionChain, expiry: date, strike: float | None = None,
                       delta: float | None = None) -> OptionStrategy:
        p = _pick(chain, OptionRight.PUT, expiry, strike, delta)
        return OptionStrategy("protective_put", [Leg(chain.underlying, p.multiplier), Leg(p, 1)])

    @staticmethod
    def straddle(chain: OptionChain, expiry: date, strike: float | None = None) -> OptionStrategy:
        k = _pick(chain, OptionRight.CALL, expiry, strike if strike is not None else chain.underlying_price).strike
        return OptionStrategy("straddle", [Leg(_pick(chain, OptionRight.CALL, expiry, k), 1),
                                           Leg(_pick(chain, OptionRight.PUT, expiry, k), 1)])

    @staticmethod
    def strangle(chain: OptionChain, expiry: date, put_strike: float | None = None, call_strike: float | None = None,
                 put_delta: float | None = None, call_delta: float | None = None) -> OptionStrategy:
        p = _pick(chain, OptionRight.PUT, expiry, put_strike, put_delta)
        c = _pick(chain, OptionRight.CALL, expiry, call_strike, call_delta)
        return OptionStrategy("strangle", [Leg(c, 1), Leg(p, 1)])

    @staticmethod
    def bull_call_spread(chain: OptionChain, expiry: date, long_strike: float, short_strike: float) -> OptionStrategy:
        return OptionStrategy("bull_call_spread", [Leg(_pick(chain, OptionRight.CALL, expiry, long_strike), 1),
                                                   Leg(_pick(chain, OptionRight.CALL, expiry, short_strike), -1)])

    @staticmethod
    def bear_put_spread(chain: OptionChain, expiry: date, long_strike: float, short_strike: float) -> OptionStrategy:
        return OptionStrategy("bear_put_spread", [Leg(_pick(chain, OptionRight.PUT, expiry, long_strike), 1),
                                                  Leg(_pick(chain, OptionRight.PUT, expiry, short_strike), -1)])

    @staticmethod
    def bull_put_spread(chain: OptionChain, expiry: date, short_strike: float, long_strike: float) -> OptionStrategy:
        """Credit spread: buy it with ``algo.buy`` to sell the higher put and buy the lower one."""
        return OptionStrategy("bull_put_spread", [Leg(_pick(chain, OptionRight.PUT, expiry, short_strike), -1),
                                                  Leg(_pick(chain, OptionRight.PUT, expiry, long_strike), 1)])

    @staticmethod
    def bear_call_spread(chain: OptionChain, expiry: date, short_strike: float, long_strike: float) -> OptionStrategy:
        return OptionStrategy("bear_call_spread", [Leg(_pick(chain, OptionRight.CALL, expiry, short_strike), -1),
                                                   Leg(_pick(chain, OptionRight.CALL, expiry, long_strike), 1)])

    @staticmethod
    def iron_condor(chain: OptionChain, expiry: date, put_strike: float | None = None,
                    call_strike: float | None = None, wing: float = 5.0,
                    put_delta: float | None = None, call_delta: float | None = None) -> OptionStrategy:
        """Credit iron condor when bought: short put at put_strike/put_delta, short call at
        call_strike/call_delta, long wings ``wing`` further out."""
        sp = _pick(chain, OptionRight.PUT, expiry, put_strike, put_delta)
        sc = _pick(chain, OptionRight.CALL, expiry, call_strike, call_delta)
        lp = _pick(chain, OptionRight.PUT, expiry, sp.strike - wing)
        lc = _pick(chain, OptionRight.CALL, expiry, sc.strike + wing)
        return OptionStrategy("iron_condor", [Leg(lp, 1), Leg(sp, -1), Leg(sc, -1), Leg(lc, 1)])

    @staticmethod
    def iron_butterfly(chain: OptionChain, expiry: date, wing: float = 10.0, strike: float | None = None) -> OptionStrategy:
        k = _pick(chain, OptionRight.CALL, expiry, strike if strike is not None else chain.underlying_price).strike
        return OptionStrategy("iron_butterfly", [
            Leg(_pick(chain, OptionRight.PUT, expiry, k - wing), 1), Leg(_pick(chain, OptionRight.PUT, expiry, k), -1),
            Leg(_pick(chain, OptionRight.CALL, expiry, k), -1), Leg(_pick(chain, OptionRight.CALL, expiry, k + wing), 1)])

    @staticmethod
    def call_butterfly(chain: OptionChain, expiry: date, center: float, wing: float = 5.0) -> OptionStrategy:
        return OptionStrategy("call_butterfly", [
            Leg(_pick(chain, OptionRight.CALL, expiry, center - wing), 1),
            Leg(_pick(chain, OptionRight.CALL, expiry, center), -2),
            Leg(_pick(chain, OptionRight.CALL, expiry, center + wing), 1)])

    @staticmethod
    def put_butterfly(chain: OptionChain, expiry: date, center: float, wing: float = 5.0) -> OptionStrategy:
        return OptionStrategy("put_butterfly", [
            Leg(_pick(chain, OptionRight.PUT, expiry, center + wing), 1),
            Leg(_pick(chain, OptionRight.PUT, expiry, center), -2),
            Leg(_pick(chain, OptionRight.PUT, expiry, center - wing), 1)])

    @staticmethod
    def calendar_spread(chain: OptionChain, near_expiry: date, far_expiry: date, strike: float,
                        right: OptionRight = OptionRight.CALL) -> OptionStrategy:
        """Long calendar: sell near, buy far at the same strike."""
        return OptionStrategy("calendar_spread", [Leg(_pick(chain, right, near_expiry, strike), -1),
                                                  Leg(_pick(chain, right, far_expiry, strike), 1)])

    @staticmethod
    def custom(name: str, legs: list[tuple[OptionContract | str, int]]) -> OptionStrategy:
        return OptionStrategy(name, [Leg(s, q) for s, q in legs])
