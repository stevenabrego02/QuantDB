"""QuantDB strategy library: institutional-style options strategies on EOD data.

    from quantdb.library import REGISTRY, list_strategies, get_strategy
    cls = get_strategy("vol_risk_premium").with_params(put_delta=-0.2)
    result = quantdb.run_backtest(cls, start=..., end=..., dataset="dolthub")

Every class exposes ``param_space()`` (JSON-able search space) and
``with_params(**overrides)`` (a subclass the engine instantiates with no args).
"""
from __future__ import annotations

from .base import LibraryStrategy, Position
from .params import Param, Tunable
from .strategies.classic import CoveredCall, CreditSpread, IronButterfly, IronCondor, Wheel
from .strategies.cross_asset import Dispersion, EarningsVol
from .strategies.relative_value import ImpliedVsRealized, SkewTrade, TermStructure
from .strategies.vol_premium import DeltaHedgedStraddle, VolRiskPremium

_ALL = [VolRiskPremium, DeltaHedgedStraddle, ImpliedVsRealized, TermStructure, SkewTrade,
        Dispersion, EarningsVol, IronCondor, IronButterfly, CreditSpread, CoveredCall, Wheel]

REGISTRY: dict[str, type[LibraryStrategy]] = {c.NAME: c for c in _ALL}


def get_strategy(name: str) -> type[LibraryStrategy]:
    return REGISTRY[name]


def list_strategies() -> list[dict]:
    return [{"name": c.NAME, "class": c.__name__, "style": c.STYLE, "description": c.DESCRIPTION,
             "feasibility": c.FEASIBILITY, "params": c.param_space()} for c in _ALL]


__all__ = ["REGISTRY", "get_strategy", "list_strategies", "LibraryStrategy", "Position", "Param",
           "Tunable"] + [c.__name__ for c in _ALL]
