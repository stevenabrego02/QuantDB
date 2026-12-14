"""How the optimizer runs one backtest.

Everything in this package talks to a ``Runner``: given a strategy, a dict
of parameters and a date window, return a ``BacktestResult`` with a daily
return series. Two runners ship:

- ``EngineRunner`` calls the QuantDB event-driven engine in-process.
- ``FunctionRunner`` wraps any ``f(params, start, end) -> returns`` callable,
  for fast vectorized research strategies and for tests.

Engine entry point (confirmed with the engine thread):
``quantdb.run_backtest(algorithm, start, end, cash, dataset, parameters,
fees, slippage, data=, chains=)`` returning a result with ``.stats``,
``.times`` and ``.equity``. Library strategies support ``with_params(**p)``
(proposed by the strategy-library thread). Only ``EngineRunner._call_engine``
and ``_to_result`` need to change if names move.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import pandas as pd

from . import metrics as M

DateLike = str | dt.date | pd.Timestamp


@dataclass
class BacktestResult:
    returns: pd.Series  # daily simple returns, DatetimeIndex
    stats: dict = field(default_factory=dict)
    trades: int | None = None
    fees: float | None = None
    raw: Any = None  # whatever the engine returned

    def __post_init__(self):
        self.returns = pd.Series(self.returns, dtype=float).sort_index()
        if not self.stats:
            self.stats = M.summarize(self.returns)

    def score(self, objective: str = "sharpe") -> float:
        return float(M.objective(objective)(self.returns))


class Runner(Protocol):
    def run(self, strategy: Any, params: dict, start: DateLike, end: DateLike) -> BacktestResult: ...


@dataclass
class CostModel:
    """Realistic friction defaults for US equity options (GUESS, tune to your broker).

    commission_per_contract: Schwab charges $0.65 per contract.
    slippage_frac_of_half_spread: fraction of the half-spread paid beyond
        mid per fill (0 = mid, 1 = at the bid/ask). 0.5 is the engine default;
        raise it for illiquid strikes.
    turnover_bps: cost per unit of portfolio turnover, used by the RL
        allocator and FunctionRunner strategies that do not model fills.
    """

    commission_per_contract: float = 0.65
    slippage_frac_of_half_spread: float = 0.5
    turnover_bps: float = 10.0

    def engine_kwargs(self) -> dict:
        # Engine format: fees = $ per contract per fill, slippage = 0..1.
        return {"fees": self.commission_per_contract, "slippage": self.slippage_frac_of_half_spread}


class FunctionRunner:
    """Wrap ``fn(params, start, end) -> pd.Series of daily returns``.

    ``strategy`` passed to ``run`` is ignored, so any search code that
    expects a strategy can pass ``None``.
    """

    def __init__(self, fn: Callable[[dict, pd.Timestamp, pd.Timestamp], pd.Series], name: str = "fn"):
        self.fn = fn
        self.name = name

    def run(self, strategy, params, start, end) -> BacktestResult:
        r = self.fn(dict(params), pd.Timestamp(start), pd.Timestamp(end))
        return BacktestResult(returns=r)


class EngineRunner:
    """Run QuantDB engine backtests in-process."""

    def __init__(self, cash: float = 100_000, dataset: str = "synthetic", costs: CostModel | None = None, **engine_kwargs):
        """``engine_kwargs`` pass straight to run_backtest: fees=, slippage=,
        data_dir=, and data=/chains= (build sources once and reuse them so a
        sweep does not reload data every trial)."""
        self.cash = cash
        self.dataset = dataset
        self.costs = costs or CostModel()
        self.engine_kwargs = engine_kwargs

    def run(self, strategy, params, start, end) -> BacktestResult:
        res = self._call_engine(strategy, params, start, end)
        return self._to_result(res)

    # -- adapter seams --------------------------------------------------
    def _call_engine(self, strategy, params, start, end):
        try:
            from quantdb import run_backtest  # type: ignore
        except ImportError as e:  # engine not merged yet
            raise RuntimeError(
                "quantdb.run_backtest is not available yet. Use FunctionRunner, "
                "or update EngineRunner._call_engine to the engine's entry point."
            ) from e
        cls = strategy.with_params(**params) if hasattr(strategy, "with_params") else strategy
        kw = dict(self.costs.engine_kwargs())
        kw.update(self.engine_kwargs)
        return run_backtest(
            cls,
            start=pd.Timestamp(start).date(),
            end=pd.Timestamp(end).date(),
            cash=self.cash,
            dataset=self.dataset,
            parameters=dict(params),
            **kw,
        )

    @staticmethod
    def _to_result(res) -> BacktestResult:
        eq = getattr(res, "equity", None)
        times = getattr(res, "times", None)
        if eq is None and isinstance(res, dict):
            eq = res.get("equity")
        if isinstance(eq, pd.Series):
            equity = eq
        elif times is not None:  # engine BacktestResult: parallel lists
            equity = pd.Series(list(eq), index=pd.to_datetime(list(times)), dtype=float)
        else:  # to_dict() form: list of {t, equity, ...}
            df = pd.DataFrame(list(eq))
            equity = pd.Series(df["equity"].values, index=pd.to_datetime(df["t"]))
        equity = equity.groupby(equity.index.normalize()).last()  # daily
        stats = getattr(res, "stats", None) or (res.get("stats") if isinstance(res, dict) else None) or {}
        r = M.to_returns(equity)
        out = BacktestResult(returns=r, raw=res)
        out.stats.update({f"engine_{k}": v for k, v in dict(stats).items()})
        out.trades = stats.get("trades") if isinstance(stats, dict) else None
        out.fees = stats.get("fees") if isinstance(stats, dict) else None
        return out
