"""Base class for user strategies (QuantConnect-style API, snake_case)."""
from __future__ import annotations

from datetime import date, datetime
from typing import TYPE_CHECKING, Callable

from .data.models import OptionChain, Slice
from .execution import CommissionModel, FillModel
from .instruments import OptionContract, Symbol
from .orders import Leg, Order, OrderType
from .portfolio import Portfolio
from .strategies import OptionStrategy

if TYPE_CHECKING:
    from .engine import BacktestEngine

ChainFilter = Callable[[OptionChain], OptionChain]


class Algorithm:
    """Subclass and override ``initialize`` and ``on_data``."""

    def __init__(self) -> None:
        self.start_date: date | None = None
        self.end_date: date | None = None
        self.starting_cash = 100_000.0
        self.equities: list[str] = []
        self.option_filters: dict[str, ChainFilter] = {}
        self.benchmark: str | None = None
        self.fill_model = FillModel()
        self.commission_model = CommissionModel.schwab()
        self.risk_free_rate = 0.04
        self.margin_check = True
        # what happens to options still held at expiry:
        #   "close"    - sell/buy them back at market `close_days_before_expiry` days before expiry
        #                (default: never exercise or get assigned; matches trading the contract only)
        #   "physical" - ITM options are exercised/assigned into shares (OCC auto-exercise)
        #   "cash"     - ITM options settle for intrinsic value
        self.settlement = "close"
        self.close_days_before_expiry = 0
        # True: the engine also calls on_data at each day's open (``data.session == "open"``),
        # with open prices only, so strategies can trade overnight or open-to-close (0DTE) holds
        self.trade_at_open = False
        self.portfolio = Portfolio(self.starting_cash)
        self.time: datetime | None = None
        self.parameters: dict = {}
        self.signal_store = None  # quantdb.signals.SignalStore, see add_signals
        self.signal_features = None
        self._engine: BacktestEngine | None = None

    # ------------------------------------------------------------------ lifecycle hooks
    def initialize(self) -> None:
        ...

    def on_data(self, data: Slice) -> None:
        ...

    def on_order_event(self, order: Order) -> None:
        ...

    def on_assignment(self, contract: OptionContract, quantity: int) -> None:
        """Called when an option position is exercised or assigned at expiry."""

    def on_end(self) -> None:
        ...

    # ------------------------------------------------------------------ setup
    def set_start_date(self, y: int | date, m: int = 1, d: int = 1) -> None:
        self.start_date = y if isinstance(y, date) else date(y, m, d)

    def set_end_date(self, y: int | date, m: int = 1, d: int = 1) -> None:
        self.end_date = y if isinstance(y, date) else date(y, m, d)

    def set_cash(self, cash: float) -> None:
        self.starting_cash = float(cash)
        self.portfolio.cash = float(cash)

    def set_benchmark(self, symbol: str) -> None:
        self.benchmark = symbol

    def set_fill_model(self, model: FillModel) -> None:
        self.fill_model = model

    def set_commission_model(self, model: CommissionModel) -> None:
        self.commission_model = model

    def set_settlement(self, mode: str, close_days_before_expiry: int = 0) -> None:
        if mode not in ("close", "physical", "cash"):
            raise ValueError("settlement must be 'close', 'physical' or 'cash'")
        self.settlement = mode
        self.close_days_before_expiry = close_days_before_expiry

    def set_margin_model(self, mode: str, move: float = 0.15) -> None:
        """"cash" (default): no leverage, short options secured by their worst case at expiry.
        "portfolio": approximate portfolio margin, largest loss over a +/- ``move`` price shock."""
        if mode not in ("cash", "portfolio"):
            raise ValueError("margin model must be 'cash' or 'portfolio'")
        self.portfolio.margin_mode = mode
        self.portfolio.pm_move = move

    def set_risk_free_rate(self, rate: float) -> None:
        self.risk_free_rate = rate

    def add_equity(self, symbol: str) -> str:
        symbol = symbol.upper()
        if symbol not in self.equities:
            self.equities.append(symbol)
        if self.benchmark is None:
            self.benchmark = symbol
        return symbol

    def add_option(self, underlying: str, chain_filter: ChainFilter | None = None) -> str:
        underlying = self.add_equity(underlying)
        self.option_filters[underlying] = chain_filter or (lambda c: c)
        return underlying

    def add_signals(self, store, features=None) -> None:
        """Attach news/event/regime signals (``quantdb.signals``). Read them in ``on_data`` through
        ``self.signals``, which only shows what was known at the current time. ``features`` is an
        optional ``FeatureBuilder.build`` DataFrame for ``self.signals.feature(name)``."""
        self.signal_store = store
        self.signal_features = features

    @property
    def signals(self):
        from .signals.features import SignalView
        from .signals.store import SignalStore

        if self.time is None:
            raise RuntimeError("signals are only available while the backtest runs")
        return SignalView(self.signal_store if self.signal_store is not None else SignalStore(), self.time,
                          self.signal_features)

    # ------------------------------------------------------------------ trading
    def _submit(self, order: Order) -> Order:
        if self._engine is None:
            raise RuntimeError("orders can only be placed while the backtest runs")
        return self._engine.submit(order)

    def market_order(self, symbol: Symbol, quantity: int, tag: str = "") -> Order:
        return self._submit(Order([Leg(symbol, 1)], int(quantity), OrderType.MARKET, self.time, tag=tag))

    def limit_order(self, symbol: Symbol, quantity: int, limit_price: float, tag: str = "") -> Order:
        return self._submit(Order([Leg(symbol, 1)], int(quantity), OrderType.LIMIT, self.time, limit_price, tag))

    def combo_market_order(self, legs: list[Leg], quantity: int, tag: str = "") -> Order:
        return self._submit(Order(list(legs), int(quantity), OrderType.COMBO_MARKET, self.time, tag=tag))

    def combo_limit_order(self, legs: list[Leg], quantity: int, limit_price: float, tag: str = "") -> Order:
        """``limit_price`` is the net price per unit: positive = max debit, negative = min credit."""
        return self._submit(Order(list(legs), int(quantity), OrderType.COMBO_LIMIT, self.time, limit_price, tag))

    def buy(self, strategy: OptionStrategy, quantity: int = 1, limit_price: float | None = None, tag: str = "") -> Order:
        tag = tag or strategy.name
        if limit_price is None:
            return self.combo_market_order(strategy.legs, quantity, tag)
        return self.combo_limit_order(strategy.legs, quantity, limit_price, tag)

    def sell(self, strategy: OptionStrategy, quantity: int = 1, limit_price: float | None = None, tag: str = "") -> Order:
        return self.buy(strategy, -quantity, limit_price, tag)

    def liquidate(self, symbol: Symbol | None = None, tag: str = "liquidate") -> list[Order]:
        """Close positions (all, one symbol, or every contract on an underlying). Positions opened
        together are closed with one combo order so they stay one trade."""
        targets = [p for p in self.portfolio.positions.values() if p.quantity and (
            symbol is None or p.symbol == symbol or
            (isinstance(symbol, str) and isinstance(p.symbol, OptionContract) and p.symbol.underlying == symbol))]
        by_group: dict[int, list] = {}
        for p in targets:
            by_group.setdefault(p.group, []).append(p)
        orders = []
        for legs in by_group.values():
            if len(legs) == 1:
                orders.append(self.market_order(legs[0].symbol, -legs[0].quantity, tag))
            else:
                orders.append(self.combo_market_order([Leg(p.symbol, -p.quantity) for p in legs], 1, tag))
        return orders

    def cancel_order(self, order_id: int) -> None:
        if self._engine:
            self._engine.cancel(order_id)

    @property
    def open_orders(self) -> list[Order]:
        return list(self._engine.open_orders) if self._engine else []

    # ------------------------------------------------------------------ utilities
    def get_parameter(self, name: str, default=None):
        """Value injected by an optimizer or the API (``parameters={...}``), else ``default``.
        Converted to the type of ``default`` when one is given."""
        if name not in self.parameters:
            return default
        v = self.parameters[name]
        if default is not None and not isinstance(v, type(default)):
            try:
                return type(default)(v)
            except (TypeError, ValueError):
                return v
        return v

    def log(self, message: str) -> None:
        if self._engine:
            self._engine.log(message)

    debug = log

    def plot(self, chart: str, series: str, value: float) -> None:
        if self._engine:
            self._engine.plot(chart, series, value)

    def portfolio_greeks(self) -> dict[str, float]:
        return self.portfolio.portfolio_greeks()
