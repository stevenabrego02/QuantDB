"""Event-driven backtest loop.

Each step (one trading day by default):
 1. build the Slice: underlying bars + option chains (filtered for the algorithm,
    unfiltered for fills and marks),
 2. try resting limit orders against the new quotes,
 3. call ``algorithm.on_data`` - market orders fill immediately at this step's quotes,
 4. settle options that expire today (exercise / assignment / worthless),
 5. mark to market and record equity, drawdown and portfolio Greeks.

GUESS: decisions and fills both use end-of-day quotes, which is the usual EOD backtest
convention. Intraday data can be fed through the same loop later.
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Callable

from .algorithm import Algorithm
from .data.models import Bar, OptionChain, OptionQuote, Slice
from .data.sources import ChainSource, DataSource, GBMSource, SyntheticChainSource
from .execution import CommissionModel
from .greeks import bs_greeks
from .instruments import OptionContract, Symbol, multiplier_of
from .orders import Fill, Leg, Order, OrderStatus, OrderType
from .results import BacktestResult


@dataclass
class EngineConfig:
    start: date | None = None
    end: date | None = None
    cash: float | None = None
    fees: float | None = None  # per option contract; overrides the algorithm's commission model
    slippage: float | None = None  # overrides the algorithm's fill model slippage
    broker: str | None = None  # commission preset: schwab, ibkr, tastytrade, zero
    settlement: str | None = None  # close, physical or cash
    margin: str | None = None  # cash or portfolio


class BacktestCancelled(Exception):
    """Raised by ``run`` when ``should_stop`` returns true."""


class BacktestEngine:
    def __init__(self, algorithm: Algorithm, data: DataSource | None = None, chains: ChainSource | None = None,
                 progress: Callable[[float], None] | None = None, config: EngineConfig | None = None,
                 should_stop: Callable[[], bool] | None = None):
        self.algo = algorithm
        self.data = data or GBMSource()
        self.chains = chains if chains is not None else SyntheticChainSource()
        self.progress = progress
        self.should_stop = should_stop
        self.config = config or EngineConfig()
        self.open_orders: list[Order] = []
        self.orders: list[Order] = []
        self.logs: list[dict] = []
        self.charts: dict[str, dict[str, list]] = {}
        self._slice: Slice | None = None
        self._last_iv: dict[OptionContract, float] = {}

    # ------------------------------------------------------------------ public
    def run(self) -> BacktestResult:
        algo = self.algo
        algo._engine = self
        algo.initialize()
        cfg = self.config
        if cfg.start:
            algo.start_date = cfg.start
        if cfg.end:
            algo.end_date = cfg.end
        if cfg.cash is not None:
            algo.set_cash(cfg.cash)
        if cfg.broker:
            preset = getattr(CommissionModel, cfg.broker.lower(), None)
            if preset is None or cfg.broker.startswith("_") or cfg.broker == "fee":
                raise ValueError(f"unknown broker {cfg.broker!r}")
            algo.commission_model = preset()
        if cfg.margin:
            algo.set_margin_model(cfg.margin)
        if cfg.settlement:
            algo.set_settlement(cfg.settlement, algo.close_days_before_expiry)
        if cfg.fees is not None:
            algo.commission_model.per_contract = cfg.fees
        if cfg.slippage is not None:
            algo.fill_model.slippage = cfg.slippage
        if not algo.start_date or not algo.end_date:
            raise ValueError("set_start_date and set_end_date are required")
        if not algo.equities:
            raise ValueError("add at least one equity or option with add_equity/add_option")

        t0 = _time.time()
        bars: dict[str, dict[date, Bar]] = {}
        for sym in algo.equities:
            series = self.data.underlying_bars(sym, algo.start_date, algo.end_date)
            if self.chains is not None and sym in algo.option_filters:
                # extra history lets models (e.g. realized vol) warm up
                self.chains.prepare(sym, series)
            bars[sym] = {b.time.date(): b for b in series}
        days = sorted(set().union(*[set(b) for b in bars.values()]))
        days = [d for d in days if algo.start_date <= d <= algo.end_date]
        if not days:
            raise ValueError("no market data in the requested range")

        equity_curve, greeks_curve = [], []
        bench = algo.benchmark
        bench_start = None
        for i, d in enumerate(days):
            if self.should_stop and self.should_stop():
                algo._engine = None
                raise BacktestCancelled(f"cancelled at {d}")
            if getattr(algo, "trade_at_open", False):
                self._open_session(d, bars)
            sl = self._build_slice(d, bars)
            self._slice = sl
            algo.time = sl.time
            self._update_marks(sl)
            self._process_open_orders(sl)
            try:
                algo.on_data(sl)
            except Exception as e:  # keep the run alive; surface the error in the log
                self.log(f"on_data error: {type(e).__name__}: {e}", level="error")
                raise
            self._close_expiring(sl)
            self._settle_expirations(sl)
            self._update_marks(sl)
            pf = algo.portfolio
            bench_px = sl.bars[bench].close if bench in sl.bars else None
            if bench_px and bench_start is None:
                bench_start = bench_px
            equity_curve.append((sl.time, pf.total_value, pf.cash,
                                 (bench_px / bench_start * algo.starting_cash) if bench_px and bench_start else None))
            g = pf.portfolio_greeks()
            greeks_curve.append((sl.time, g["delta"], g["gamma"], g["theta"], g["vega"]))
            if self.progress and (i % 5 == 0 or i == len(days) - 1):
                self.progress((i + 1) / len(days))
        algo.on_end()
        algo._engine = None
        return BacktestResult(algo, equity_curve, greeks_curve, self.orders, list(algo.portfolio.trades),
                              self.logs, self.charts, runtime=_time.time() - t0)

    def submit(self, order: Order) -> Order:
        self.orders.append(order)
        order.time = self.algo.time
        if order.quantity == 0 or not order.legs:
            return self._reject(order, "zero quantity")
        if order.type in (OrderType.MARKET, OrderType.COMBO_MARKET):
            self._try_fill(order, self._slice)
            if order.status == OrderStatus.SUBMITTED:
                self._reject(order, "no quote available for one or more legs")
        else:
            self._try_fill(order, self._slice)
            if order.status == OrderStatus.SUBMITTED:
                self.open_orders.append(order)
        return order

    def cancel(self, order_id: int) -> None:
        for o in list(self.open_orders):
            if o.id == order_id:
                o.status = OrderStatus.CANCELED
                self.open_orders.remove(o)
                self.algo.on_order_event(o)

    def log(self, message: str, level: str = "info") -> None:
        t = self.algo.time.isoformat() if self.algo.time else ""
        self.logs.append({"time": t, "level": level, "message": str(message)})

    def plot(self, chart: str, series: str, value: float) -> None:
        self.charts.setdefault(chart, {}).setdefault(series, []).append(
            (self.algo.time.isoformat() if self.algo.time else "", float(value)))

    # ------------------------------------------------------------------ internals
    def _open_session(self, d: date, bars: dict[str, dict[date, Bar]]) -> None:
        """Extra step at the open for algorithms with ``trade_at_open``: on_data sees a slice whose
        bars carry only the open price and whose chains are priced at the open, and orders fill
        there. Nothing from later in the day leaks in; no expiry handling or equity point here."""
        algo = self.algo
        sl = self._build_slice(d, bars, session="open")
        self._slice = sl
        algo.time = sl.time
        self._update_marks(sl)
        self._process_open_orders(sl)
        algo.on_data(sl)

    def _build_slice(self, d: date, bars: dict[str, dict[date, Bar]], session: str = "close") -> Slice:
        day_bars = {s: b[d] for s, b in bars.items() if d in b}
        if session == "open":
            t_open = datetime.combine(d, time(9, 30))
            day_bars = {s: Bar(t_open, b.open, b.open, b.open, b.open, 0.0) for s, b in day_bars.items()}
        t = max(b.time for b in day_bars.values())
        sl = Slice(t, day_bars, session=session)
        for und, flt in self.algo.option_filters.items():
            if und not in day_bars or self.chains is None:
                continue
            spot = day_bars[und].close
            full = self.chains.option_chain(und, t, spot)
            if full is None:
                continue
            for q in full.quotes:
                q.ensure_greeks(self.algo.risk_free_rate)
                sl.quotes[q.contract] = q
                if q.iv:
                    self._last_iv[q.contract] = q.iv
            try:
                sl.chains[und] = flt(full)
            except Exception as e:
                self.log(f"option filter error: {e}", level="error")
                sl.chains[und] = full
        # held contracts must always be priceable
        for s in list(self.algo.portfolio.positions):
            if isinstance(s, OptionContract) and s not in sl.quotes and s.underlying in day_bars:
                q = self._model_quote(s, t, day_bars[s.underlying].close)
                if q:
                    sl.quotes[s] = q
        return sl

    def _model_quote(self, c: OptionContract, t: datetime, spot: float) -> OptionQuote | None:
        if isinstance(self.chains, SyntheticChainSource) or callable(getattr(self.chains, "quote", None)):
            q = self.chains.quote(c, t, spot)
            if q is not None:
                return q
        iv = self._last_iv.get(c, 0.25)
        tt = max((c.expiry - t.date()).days, 0) / 365
        g = bs_greeks(spot, c.strike, tt, self.algo.risk_free_rate, iv, c.is_call)
        half = max(0.02, 0.05 * g.price) / 2
        return OptionQuote(c, max(g.price - half, 0.0), g.price + half, spot, t, iv=iv, greeks=g)

    def _update_marks(self, sl: Slice) -> None:
        pf = self.algo.portfolio
        pf.as_of, pf.rate = sl.time, self.algo.risk_free_rate
        for c, q in sl.quotes.items():
            if q.iv:
                pf.ivs[c] = q.iv
        for s, b in sl.bars.items():
            pf.marks[s] = b.close
        for s in pf.positions:
            if isinstance(s, OptionContract):
                q = sl.quotes.get(s)
                if q:
                    pf.marks[s] = q.mid
                    if q.greeks:
                        pf.greeks[s] = q.greeks
                    if q.iv:
                        pf.ivs[s] = q.iv

    def _process_open_orders(self, sl: Slice) -> None:
        for o in list(self.open_orders):
            self._try_fill(o, sl)
            if o.status != OrderStatus.SUBMITTED:
                self.open_orders.remove(o)

    def _try_fill(self, order: Order, sl: Slice | None) -> None:
        if sl is None:
            return
        algo = self.algo
        legs = order.leg_quantities()
        prices = []
        for sym, qty in legs:
            px = algo.fill_model.price(sym, qty, sl)
            if px is None:
                return
            prices.append(px)
        # net price per unit (debit +, credit -) for limit checks
        net = sum(px * leg.quantity * multiplier_of(leg.symbol) for px, leg in zip(prices, order.legs))
        net_per_unit = net / 100 if any(isinstance(l.symbol, OptionContract) for l in order.legs) else net
        if order.limit_price is not None:
            sign = 1 if order.quantity > 0 else -1
            if sign * net_per_unit > sign * order.limit_price + 1e-9:
                return
        if algo.margin_check and not self._has_buying_power(legs, prices):
            self._reject(order, "insufficient buying power")
            return
        fills = []
        for (sym, qty), px in zip(legs, prices):
            pos = algo.portfolio.positions.get(sym)
            closing = bool(pos and pos.quantity and (pos.quantity > 0) != (qty > 0))
            fee = algo.commission_model.fee(sym, qty, px, closing)
            fills.append(Fill(sl.time, sym, qty, px, fee, order.id, order.tag))
        if algo.commission_model.min_per_order:
            total = sum(f.fee for f in fills)
            if total < algo.commission_model.min_per_order:
                fills[0].fee += algo.commission_model.min_per_order - total
        for f in fills:
            pos = algo.portfolio.positions.get(f.symbol)
            # a fill that adds to/closes an existing position keeps that position's group
            group = pos.group if pos and pos.quantity else order.id
            algo.portfolio.apply_fill(f, group, order.tag)
        order.fills = fills
        order.status = OrderStatus.FILLED
        self._update_marks(sl)
        algo.on_order_event(order)

    def _has_buying_power(self, legs: list[tuple[Symbol, int]], prices: list[float]) -> bool:
        pf = self.algo.portfolio
        cost = sum(q * px * multiplier_of(s) for (s, q), px in zip(legs, prices))
        fees = sum(self.algo.commission_model.fee(s, q, px) for (s, q), px in zip(legs, prices))
        before = pf.margin_requirement()
        after = pf.margin_requirement(extra=legs)
        if pf.margin_mode == "portfolio":
            # equity-based: what you pay above mark (spread, fees) comes out of equity
            mark_value = sum(q * pf.marks.get(s, px) * multiplier_of(s) for (s, q), px in zip(legs, prices))
            old_excess = pf.total_value - before
            new_excess = pf.total_value - fees - (cost - mark_value) - after
        else:
            old_excess = pf.cash - before
            new_excess = pf.cash - cost - fees - after
        # allowed if it stays within buying power, or at least does not make things worse
        return new_excess >= -1e-6 or new_excess >= old_excess

    def _reject(self, order: Order, why: str) -> Order:
        order.status = OrderStatus.INVALID
        order.message = why
        self.log(f"order {order.id} rejected: {why}", level="warning")
        self.algo.on_order_event(order)
        return order

    def _close_expiring(self, sl: Slice) -> None:
        """settlement == "close": trade out of options before expiry instead of exercising."""
        algo = self.algo
        if algo.settlement != "close":
            return
        today = sl.time.date()
        expiring = [p for s, p in algo.portfolio.positions.items() if isinstance(s, OptionContract)
                    and (s.expiry - today).days <= algo.close_days_before_expiry]
        by_group: dict[int, list] = {}
        for p in expiring:
            by_group.setdefault(p.group, []).append(p)
        for legs in by_group.values():
            if len(legs) == 1:
                order = Order([Leg(legs[0].symbol, 1)], -legs[0].quantity, OrderType.MARKET, sl.time, tag="close before expiry")
            else:
                order = Order([Leg(p.symbol, -p.quantity) for p in legs], 1, OrderType.COMBO_MARKET, sl.time,
                              tag="close before expiry")
            self.submit(order)

    def _settle_expirations(self, sl: Slice) -> None:
        algo, pf = self.algo, self.algo.portfolio
        today = sl.time.date()
        for s, pos in list(pf.positions.items()):
            if not isinstance(s, OptionContract) or s.expiry > today:
                continue
            bar = sl.bars.get(s.underlying)
            spot = bar.close if bar else pf.marks.get(s.underlying, 0.0)
            value = s.intrinsic(spot)
            q = pos.quantity
            oid = -pos.group  # synthetic fills carry the negative group id
            # GUESS: anything ITM by at least $0.01 is exercised/assigned (OCC auto-exercise).
            exercised = value >= 0.01
            pf.apply_fill(Fill(sl.time, s, -q, value, 0.0, oid, "expiry"), pos.group)
            if exercised and algo.settlement == "physical":
                shares = q * s.multiplier * (1 if s.is_call else -1)
                fee = algo.commission_model.exercise_fee
                pf.apply_fill(Fill(sl.time, s.underlying, shares, spot, fee, oid,
                                   "exercise" if q > 0 else "assignment"))
                self.log(f"{'exercised' if q > 0 else 'assigned'} {q} {s}: {shares:+d} {s.underlying} (strike {s.strike:g})")
                algo.on_assignment(s, q)
            elif exercised:
                self.log(f"cash-settled {q} {s} at {value:.2f}")
            pf.greeks.pop(s, None)
