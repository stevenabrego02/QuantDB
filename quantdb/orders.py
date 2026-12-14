"""Orders, legs and fills."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from .instruments import Symbol

_ids = itertools.count(1)


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    COMBO_MARKET = "combo_market"
    COMBO_LIMIT = "combo_limit"


class OrderStatus(str, Enum):
    SUBMITTED = "submitted"
    FILLED = "filled"
    CANCELED = "canceled"
    INVALID = "invalid"


@dataclass(frozen=True)
class Leg:
    symbol: Symbol
    quantity: int  # signed: + buy, - sell (contracts or shares) per 1 unit of the combo


@dataclass
class Fill:
    time: datetime
    symbol: Symbol
    quantity: int
    price: float
    fee: float
    order_id: int
    tag: str = ""


@dataclass
class Order:
    legs: list[Leg]
    quantity: int  # signed number of units; each leg trades leg.quantity * quantity
    type: OrderType
    time: datetime
    limit_price: float | None = None  # per combo unit, net debit (+) / credit (-)
    tag: str = ""
    id: int = field(default_factory=lambda: next(_ids))
    status: OrderStatus = OrderStatus.SUBMITTED
    fills: list[Fill] = field(default_factory=list)
    message: str = ""

    @property
    def is_combo(self) -> bool:
        return self.type in (OrderType.COMBO_MARKET, OrderType.COMBO_LIMIT)

    def leg_quantities(self) -> list[tuple[Symbol, int]]:
        return [(leg.symbol, leg.quantity * self.quantity) for leg in self.legs]

    @property
    def fee(self) -> float:
        return sum(f.fee for f in self.fills)
