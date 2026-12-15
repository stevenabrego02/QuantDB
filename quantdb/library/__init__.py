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
from .strategies.long_premium import DebitSpread, LongStraddle, PreEarningsRunup
from .strategies.relative_value import ImpliedVsRealized, SkewTrade, TermStructure
from .strategies.systematic import (CalendarSpread, DealerGamma, MeanReversion, OvernightDrift, Seasonality,
                                    SpyQqqStatArb, TailHedge, TimeSeriesMomentum, VixRegime)
from .strategies.vol_premium import DeltaHedgedStraddle, VolRiskPremium

_ALL = [VolRiskPremium, DeltaHedgedStraddle, ImpliedVsRealized, TermStructure, SkewTrade,
        Dispersion, EarningsVol, IronCondor, IronButterfly, CreditSpread, CoveredCall, Wheel,
        LongStraddle, DebitSpread, PreEarningsRunup,
        TimeSeriesMomentum, MeanReversion, OvernightDrift, CalendarSpread, DealerGamma, TailHedge, VixRegime,
        Seasonality, SpyQqqStatArb]

UNIVERSE = ("SPY", "QQQ")

#: Strategies for the project's SPY/QQQ universe (what the optimizer treats as sleeves).
REGISTRY: dict[str, type[LibraryStrategy]] = {c.NAME: c for c in _ALL if c.IN_SCOPE}
#: Everything, including strategies parked because they need single stocks
#: (dispersion, earnings_vol, pre_earnings_runup). They still work if you pass tickers.
ALL_STRATEGIES: dict[str, type[LibraryStrategy]] = {c.NAME: c for c in _ALL}


def get_strategy(name: str) -> type[LibraryStrategy]:
    return ALL_STRATEGIES[name]


def small_account(cls: type[LibraryStrategy], mode: str = "debit_only", **overrides) -> type[LibraryStrategy]:
    """Variant for a small buy-to-open account: premium guard rail on, no stock hedges,
    and one contract allowed when it costs at most 35% of equity."""
    params = cls.all_params()
    base = {"premium_mode": mode, "allow_hedge": False}
    if "min_one_max_pct" in params:
        base["min_one_max_pct"] = 0.35
    if "risk_per_trade" in params and cls.PREMIUM != "long":
        base["risk_per_trade"] = min(params["risk_per_trade"].high or 0.1, 0.10)
    return cls.with_params(**{**base, **overrides})


def list_strategies(premium: str | None = None, include_out_of_scope: bool = False) -> list[dict]:
    return [{"name": c.NAME, "class": c.__name__, "style": c.STYLE, "premium": c.PREMIUM, "in_scope": c.IN_SCOPE, "description": c.DESCRIPTION,
             "feasibility": c.FEASIBILITY, "params": c.param_space()} for c in _ALL
            if (premium is None or c.PREMIUM == premium) and (c.IN_SCOPE or include_out_of_scope)]


__all__ = ["REGISTRY", "ALL_STRATEGIES", "UNIVERSE", "get_strategy", "list_strategies", "small_account", "LibraryStrategy", "Position", "Param",
           "Tunable"] + [c.__name__ for c in _ALL]
