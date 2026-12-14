"""Security identifiers."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum


class OptionRight(str, Enum):
    CALL = "C"
    PUT = "P"


class SecurityType(str, Enum):
    EQUITY = "equity"
    OPTION = "option"


@dataclass(frozen=True, order=True)
class OptionContract:
    underlying: str
    expiry: date
    strike: float
    right: OptionRight
    multiplier: int = 100

    @property
    def is_call(self) -> bool:
        return self.right == OptionRight.CALL

    @property
    def symbol(self) -> str:
        """OCC-style symbol, e.g. SPY   240119C00470000."""
        return f"{self.underlying:<6}{self.expiry:%y%m%d}{self.right.value}{int(round(self.strike * 1000)):08d}"

    def intrinsic(self, spot: float) -> float:
        return max(spot - self.strike, 0.0) if self.is_call else max(self.strike - spot, 0.0)

    def __str__(self) -> str:
        return f"{self.underlying} {self.expiry:%Y-%m-%d} {self.strike:g}{self.right.value}"


Symbol = str | OptionContract
"""An equity is identified by its ticker string, an option by its OptionContract."""


def multiplier_of(symbol: Symbol) -> int:
    return symbol.multiplier if isinstance(symbol, OptionContract) else 1
