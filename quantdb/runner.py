"""Load a strategy from source code or a file and run it with a named dataset."""
from __future__ import annotations

import inspect
import types
from datetime import date
from pathlib import Path
from typing import Callable

from .algorithm import Algorithm
from .data.sources import (ChainSource, CSVChainSource, CSVSource, DataSource, DoltHubOptionsSource, GBMSource,
                           SyntheticChainSource, YahooSource)
from .engine import BacktestEngine, EngineConfig
from .results import BacktestResult

DATASETS = {
    "synthetic": "GBM prices with Black-Scholes-modeled chains (offline, for testing)",
    "yahoo": "Yahoo Finance daily prices (yfinance) with Black-Scholes-modeled chains",
    "dolthub": "Yahoo Finance prices with real end-of-day chains from DoltHub post-no-preference/options",
    "csv": "Your own CSV files for prices and chains (data_dir)",
}


def load_algorithm_class(code: str, name: str = "strategy") -> type[Algorithm]:
    """Execute user code and return the (last defined) Algorithm subclass in it.

    WARNING: this runs arbitrary Python. Only run code you trust; the server is meant for
    local, single-user use.
    """
    module = types.ModuleType(name)
    exec(compile(code, f"<{name}>", "exec"), module.__dict__)
    classes = [obj for obj in module.__dict__.values()
               if inspect.isclass(obj) and issubclass(obj, Algorithm) and obj is not Algorithm
               and obj.__module__ == name]
    if not classes:
        raise ValueError("no Algorithm subclass found in the strategy code")
    return classes[-1]


def make_sources(dataset: str, data_dir: str | None = None, rate: float = 0.04) -> tuple[DataSource, ChainSource]:
    if dataset == "synthetic":
        return GBMSource(s0=400, sigma=0.18), SyntheticChainSource(rate=rate)
    if dataset == "yahoo":
        return YahooSource(), SyntheticChainSource(rate=rate)
    if dataset == "dolthub":
        return YahooSource(), DoltHubOptionsSource(rate=rate)
    if dataset == "csv":
        if not data_dir:
            raise ValueError("csv dataset needs data_dir")
        return CSVSource(data_dir), CSVChainSource(data_dir, rate=rate)
    raise ValueError(f"unknown dataset {dataset!r}; choose from {', '.join(DATASETS)}")


def run_backtest(algorithm: type[Algorithm] | str | Path | None = None, start: date | None = None,
                 end: date | None = None, cash: float | None = None, dataset: str = "synthetic",
                 parameters: dict | None = None, fees: float | None = None, slippage: float | None = None,
                 data_dir: str | None = None, progress: Callable[[float], None] | None = None,
                 data: DataSource | None = None, chains: ChainSource | None = None,
                 should_stop: Callable[[], bool] | None = None, broker: str | None = None,
                 settlement: str | None = None, margin: str | None = None, signals=None, signal_features=None, *,
                 code: str | None = None, path: str | Path | None = None) -> BacktestResult:
    """Run one backtest in-process.

    ``algorithm`` is an Algorithm subclass, a path to a .py file, or (via ``code=``) source text.
    ``broker`` picks a fee preset (schwab, ibkr, tastytrade, zero); ``settlement`` is
    close | physical | cash (see Algorithm.settlement); ``margin`` is cash | portfolio.
    ``start``/``end``/``cash`` override what ``initialize`` sets. ``parameters`` are readable
    with ``Algorithm.get_parameter``. Pass ``data``/``chains`` to use custom sources instead of
    a named ``dataset``. ``signals`` is a ``quantdb.signals.SignalStore`` exposed to the strategy as
    ``self.signals`` (point-in-time), ``signal_features`` an optional ``FeatureBuilder`` DataFrame.
    """
    if isinstance(algorithm, type):
        cls = algorithm
    else:
        if code is None:
            code = Path(path or algorithm).read_text()
        cls = load_algorithm_class(code)
    algo = cls()
    algo.parameters = dict(parameters or {})
    if signals is not None:
        algo.add_signals(signals, signal_features)
    overrides = {"broker": broker, "settlement": settlement, "margin": margin}
    if data is None or chains is None:
        d, c = make_sources(dataset, data_dir, algo.risk_free_rate)
        data, chains = data or d, chains or c
    engine = BacktestEngine(algo, data, chains, progress=progress, should_stop=should_stop, config=EngineConfig(start, end, cash, fees, slippage, **overrides))
    return engine.run()
