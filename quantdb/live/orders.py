"""Turn option legs into Schwab order JSON (single and multi-leg).

Prices are per unit of the combo, per share (Schwab's convention: 1.25 means $125 per contract).
``limit_price`` is signed: positive = net debit you pay, negative = net credit you receive.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum

from ..instruments import OptionContract, OptionRight
from ..strategies import OptionStrategy


class PositionEffect(str, Enum):
    OPEN = "OPEN"
    CLOSE = "CLOSE"


@dataclass(frozen=True)
class LiveLeg:
    contract: OptionContract
    quantity: int  # signed per unit: + buy, - sell
    effect: PositionEffect = PositionEffect.OPEN

    @property
    def instruction(self) -> str:
        side = "BUY" if self.quantity > 0 else "SELL"
        return f"{side}_TO_{self.effect.value}"


@dataclass
class LiveOrder:
    legs: list[LiveLeg]
    quantity: int = 1                  # units of the combo
    limit_price: float | None = None   # None = market order
    duration: str = "DAY"              # DAY or GOOD_TILL_CANCEL
    session: str = "NORMAL"
    tag: str = ""                      # free text kept in the local journal, never sent
    created: datetime = field(default_factory=datetime.now)

    @property
    def is_market(self) -> bool:
        return self.limit_price is None

    @property
    def is_combo(self) -> bool:
        return len(self.legs) > 1

    @property
    def is_opening(self) -> bool:
        return any(leg.effect == PositionEffect.OPEN for leg in self.legs)

    def total_contracts(self) -> int:
        return sum(abs(leg.quantity) for leg in self.legs) * self.quantity

    def leg_quantities(self) -> list[tuple[OptionContract, int]]:
        return [(leg.contract, leg.quantity * self.quantity) for leg in self.legs]

    def underlyings(self) -> set[str]:
        return {leg.contract.underlying for leg in self.legs}

    def describe(self) -> str:
        legs = ", ".join(f"{leg.instruction} {abs(leg.quantity) * self.quantity} {leg.contract}" for leg in self.legs)
        px = "MKT" if self.is_market else (f"{abs(self.limit_price):.2f} {'debit' if self.limit_price >= 0 else 'credit'}")
        return f"{legs} @ {px}"


def parse_occ(symbol: str) -> OptionContract:
    """'SPY   250117C00500000' (or without padding) -> OptionContract."""
    s = symbol.strip()
    root, rest = s[:-15].strip(), s[-15:]
    exp = datetime.strptime(rest[:6], "%y%m%d").date()
    return OptionContract(root, exp, int(rest[7:]) / 1000.0, OptionRight(rest[6]))


def _complex_type(legs: list[LiveLeg]) -> str:
    """GUESS: Schwab also accepts CUSTOM for any combo; named types are used where they clearly fit."""
    if len(legs) == 1:
        return "NONE"
    c = [leg.contract for leg in legs]
    q = [leg.quantity for leg in legs]
    same_exp = len({x.expiry for x in c}) == 1
    rights = {x.right for x in c}
    if len(legs) == 2:
        a, b = c
        if same_exp and a.right == b.right and a.strike != b.strike and q[0] == -q[1]:
            return "VERTICAL"
        if a.right == b.right and a.strike == b.strike and a.expiry != b.expiry and q[0] == -q[1]:
            return "CALENDAR"
        if same_exp and rights == {OptionRight.CALL, OptionRight.PUT} and q[0] == q[1]:
            return "STRADDLE" if a.strike == b.strike else "STRANGLE"
        if same_exp and a.right != b.right and q[0] == -q[1]:
            return "COMBO"
    if len(legs) == 4 and same_exp and rights == {OptionRight.CALL, OptionRight.PUT} and sorted(map(abs, q)) == [1, 1, 1, 1]:
        strikes = sorted(x.strike for x in c)
        return "IRON_CONDOR" if len(set(strikes)) == 4 else "CUSTOM"
    if len(legs) == 3 and same_exp and len(rights) == 1 and sorted(map(abs, q)) == [1, 1, 2]:
        return "BUTTERFLY"
    return "CUSTOM"


def build_order_json(order: LiveOrder) -> dict:
    if not order.legs:
        raise ValueError("order has no legs")
    if order.quantity <= 0:
        raise ValueError("quantity must be positive; put the direction on the legs")
    body: dict = {"session": order.session, "duration": order.duration, "orderStrategyType": "SINGLE",
                  "orderLegCollection": [{
                      "instruction": leg.instruction,
                      "quantity": abs(leg.quantity) * order.quantity,
                      "instrument": {"symbol": leg.contract.symbol, "assetType": "OPTION"},
                  } for leg in order.legs]}
    if order.is_market:
        body["orderType"] = "MARKET"
    elif not order.is_combo:
        body["orderType"] = "LIMIT"
        body["price"] = f"{abs(order.limit_price):.2f}"
    else:
        p = round(order.limit_price, 2)
        body["orderType"] = "NET_DEBIT" if p > 0 else "NET_CREDIT" if p < 0 else "NET_ZERO"
        if p != 0:
            body["price"] = f"{abs(p):.2f}"
    if order.is_combo:
        body["complexOrderStrategyType"] = _complex_type(order.legs)
    return body


def from_strategy(strategy: OptionStrategy, quantity: int = 1, limit_price: float | None = None,
                  effect: PositionEffect = PositionEffect.OPEN, reverse: bool = False, tag: str = "") -> LiveOrder:
    """Use the backtester's OptionStrategies builders live. ``reverse=True`` flips every leg (the
    equivalent of ``algo.sell(strategy)``)."""
    sign = -1 if reverse else 1
    legs = [LiveLeg(leg.symbol, sign * leg.quantity, effect) for leg in strategy.legs
            if isinstance(leg.symbol, OptionContract)]
    if len(legs) != len(strategy.legs):
        raise ValueError("live module trades options only; stock legs are not supported yet")
    return LiveOrder(legs, quantity, limit_price, tag=tag or strategy.name)


def single(contract: OptionContract | str, quantity: int, limit_price: float | None = None,
           effect: PositionEffect = PositionEffect.OPEN) -> LiveOrder:
    """single(contract, +2, 1.35) buys 2 to open at 1.35; single(contract, -2, 2.10, CLOSE) sells 2 to close."""
    if isinstance(contract, str):
        contract = parse_occ(contract)
    if quantity == 0:
        raise ValueError("quantity must be non-zero")
    price = None if limit_price is None else abs(limit_price) * (1 if quantity > 0 else -1)
    return LiveOrder([LiveLeg(contract, 1 if quantity > 0 else -1, effect)], abs(quantity), price)


def days_to_expiry(contract: OptionContract, today: date) -> int:
    return (contract.expiry - today).days
