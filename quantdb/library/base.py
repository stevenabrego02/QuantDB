"""Shared machinery for library strategies: book-keeping, leg selection,
sizing, exits and delta hedging. Subclasses implement :meth:`signal_update`
(optional) and :meth:`maybe_enter`.
"""
from __future__ import annotations

import datetime as dt
import itertools
import math
from dataclasses import dataclass, field
from typing import Any

from . import compat as C
from . import signals as S
from .params import Param, Tunable

_ids = itertools.count(1)


@dataclass
class Leg:
    contract: Any          # engine OptionContract (or quote in the test harness)
    symbol: str            # string key
    qty: int               # signed, per structure unit already multiplied out
    entry_px: float
    is_call: bool
    strike: float
    expiry: dt.date
    mark: float = 0.0


@dataclass
class Position:
    tag: str
    underlying: str
    legs: list[Leg]
    entry_date: dt.date
    hedged: bool = False
    max_loss: float | None = None   # dollars, for defined-risk structures
    meta: dict = field(default_factory=dict)
    id: int = field(default_factory=lambda: next(_ids))
    delta: float = 0.0              # share-equivalent, refreshed daily
    vega: float = 0.0               # $ per vol point

    @property
    def premium(self) -> float:
        """Net premium paid (+) or received (-) in dollars."""
        return sum(l.qty * l.entry_px * C.MULTIPLIER for l in self.legs)

    @property
    def value(self) -> float:
        return sum(l.qty * l.mark * C.MULTIPLIER for l in self.legs)

    @property
    def pnl(self) -> float:
        return self.value - self.premium

    @property
    def min_expiry(self) -> dt.date:
        return min(l.expiry for l in self.legs)


class LibraryStrategy(C.Algorithm, Tunable):
    """Base class. Subclasses set NAME, DESCRIPTION, PARAMS, FEASIBILITY."""

    NAME = "base"
    DESCRIPTION = ""
    FEASIBILITY = ""   # what EOD data can and cannot capture for this idea
    STYLE = ""         # short label, e.g. "short vol", "relative value"
    PREMIUM = "short"  # short | long | mixed: whether it mainly sells or buys options
    IN_SCOPE = True    # False: needs single stocks, outside the SPY/QQQ universe for now
    TRADE_AT_OPEN = False  # True: also get an on_open() step at each day's open (overnight, 0DTE)

    PARAMS = {
        "symbol": Param("SPY", kind="choice", choices=["SPY", "QQQ"], tunable=False,
                         description="Underlying: SPY or QQQ (the project's data universe)"),
        "cash": Param(100_000.0, kind="float", tunable=False, description="Starting cash (engine body overrides)"),
        "risk_per_trade": Param(0.02, 0.0025, 0.10, log_scale=True,
                                description="Fraction of equity risked per new position (max loss, or margin proxy for undefined risk)"),
        "max_positions": Param(3, 1, 10, kind="int", step=1, description="Concurrent open positions"),
        "entry_every_days": Param(5, 1, 30, kind="int", step=1, description="Minimum calendar days between new entries"),
        "exit_dte": Param(7, 0, 30, kind="int", step=1, description="Close when nearest leg reaches this DTE"),
        "profit_take": Param(0.5, 0.1, 2.0, description="Close at this fraction of initial premium as profit"),
        "stop_loss": Param(2.0, 0.5, 5.0, description="Close when loss reaches this multiple of initial premium"),
        "max_spread_pct": Param(0.15, 0.02, 0.5, description="Skip contracts whose bid/ask spread exceeds this fraction of mid"),
        "hedge_band": Param(0.10, 0.0, 0.5, description="Re-hedge when hedge error exceeds this fraction of gross option delta"),
        "margin_per_trade": Param(0.10, 0.02, 0.50,
                                  description="Fraction of equity committed as margin per undefined-risk position (short straddles, strangles, naked puts)"),
        "premium_mode": Param("any", kind="choice", choices=["any", "debit_only", "long_only"], tunable=False,
                              description="any: all structures. debit_only: net-debit trades whose short legs are covered "
                                          "(debit spreads, calendars, long options). long_only: buy options only"),
        "margin_model": Param("engine", kind="choice", choices=["engine", "cash", "portfolio"], tunable=False,
                              description="engine: leave the engine/API setting. cash or portfolio: set it (portfolio = approximate portfolio margin, suits delta-hedged books)"),
        "allow_hedge": Param(True, kind="bool", tunable=False,
                             description="Allow stock delta hedges (turn off for small accounts that cannot fund them)"),
        "min_one_max_pct": Param(0.0, 0.0, 0.6, tunable=False,
                                 description="Small accounts: if sizing gives 0 units, still take 1 when one unit's risk is at most this fraction of equity (0 = off)"),
        "max_contracts": Param(50, 1, 500, kind="int", tunable=False, description="Hard cap on contracts per position"),
        "margin_proxy": Param(0.20, 0.05, 1.0, tunable=False, description="Margin per short option as a fraction of underlying notional (Reg-T style approximation)"),
    }

    # ---------------------------------------------------------------- lifecycle
    def underlyings(self) -> list[str]:
        return C.iter_symbols(self.p.symbol)

    def option_window(self) -> tuple[int, int]:
        return (0, 120)

    def initialize(self) -> None:
        self.p = self.resolve_params()
        try:
            self.set_cash(self.p.cash)
        except Exception:
            pass
        if self.TRADE_AT_OPEN:
            self.trade_at_open = True
        if self.p.margin_model != "engine" and callable(getattr(self, "set_margin_model", None)):
            self.set_margin_model(self.p.margin_model)
        lo, hi = self.option_window()
        for sym in self.underlyings():
            self.add_equity(sym)
            try:
                self.add_option(sym, lambda c, lo=lo, hi=hi: c.dte_between(lo, hi))
            except TypeError:
                self.add_option(sym)
        self.book: list[Position] = []
        self.hist: dict[str, S.PriceHistory] = {s: S.PriceHistory() for s in self.underlyings()}
        self.hedge_shares: dict[str, int] = {s: 0 for s in self.underlyings()}
        self.last_entry: dt.date | None = None
        self.today: dt.date | None = None
        self.setup()

    def setup(self) -> None:
        """Subclass hook for extra state."""

    def on_data(self, data) -> None:
        if not hasattr(self, "p"):
            self.initialize()
        self.today = C.current_date(self, data)
        self.data = data
        if getattr(data, "session", "close") == "open":
            # extra open step (TRADE_AT_OPEN strategies): open prices only, no history update
            self._mark_book(data)
            self.on_open(data)
            return
        for sym in self.underlyings():
            ohlc = C.bar_ohlc(data, sym)
            if ohlc:
                self.hist[sym].update(self.today, ohlc)
        self.signal_update(data)
        self._mark_book(data)
        self._manage_exits(data)
        if self._can_enter():
            if self.maybe_enter(data):
                self.last_entry = self.today
        self._rehedge(data)

    # ------------------------------------------------------------- subclass API
    def on_open(self, data) -> None:
        """Called at each day's open when TRADE_AT_OPEN is set (bars hold open prices only)."""
    def signal_update(self, data) -> None:
        """Update rolling signals. Called once per day before exits/entries."""

    def maybe_enter(self, data) -> bool:
        """Open a position if the signal says so. Return True if one was opened."""
        raise NotImplementedError

    def should_exit(self, pos: Position) -> str | None:
        """Signal-driven exit; return a reason string to close."""
        return None

    # ------------------------------------------------------------------ helpers
    def chain(self, sym: str | None = None):
        return C.get_chain(self.data, sym or self.underlyings()[0])

    def spot(self, sym: str | None = None) -> float | None:
        sym = sym or self.underlyings()[0]
        return C.chain_underlying(self.chain(sym), self.data, sym) or C.bar_close(self.data, sym)

    def equity(self) -> float:
        return C.portfolio_value(self) or float(self.p.cash)

    def liquid(self, q) -> bool:
        b, a = C.c_bid(q), C.c_ask(q)
        if a <= 0:
            return False
        mid = 0.5 * (a + b)
        return b > 0 and (a - b) / mid <= self.p.max_spread_pct

    def pick_expiry(self, chain, target_dte: int, lo: int | None = None, hi: int | None = None) -> dt.date | None:
        exps = [e for e in C.chain_expiries(chain) if (e - self.today).days > 0]
        if lo is not None:
            exps = [e for e in exps if (e - self.today).days >= lo]
        if hi is not None:
            exps = [e for e in exps if (e - self.today).days <= hi]
        if not exps:
            return None
        return min(exps, key=lambda e: abs((e - self.today).days - target_dte))

    def quotes(self, chain, expiry: dt.date, call: bool | None = None) -> list:
        return [q for q in C.chain_contracts(chain)
                if C.c_expiry(q) == expiry and (call is None or C.c_is_call(q) == call)]

    def by_delta(self, chain, expiry, delta: float, require_liquid: bool = True):
        call = delta > 0
        S_ = self.spot()
        cs = [q for q in self.quotes(chain, expiry, call) if not require_liquid or self.liquid(q)]
        if not cs:
            return None
        return min(cs, key=lambda q: abs(S.contract_delta(q, S_, self.today) - delta))

    def by_strike(self, chain, expiry, strike: float, call: bool, require_liquid: bool = True):
        cs = [q for q in self.quotes(chain, expiry, call) if not require_liquid or self.liquid(q)]
        if not cs:
            return None
        return min(cs, key=lambda q: abs(C.c_strike(q) - strike))

    def atm(self, chain, expiry, call: bool, sym: str | None = None):
        return self.by_strike(chain, expiry, self.spot(sym), call)

    def contracts_for(self, risk_per_unit: float, undefined: bool = False) -> int:
        """Units affordable: max loss vs risk_per_trade, or margin vs margin_per_trade."""
        if risk_per_unit <= 0:
            return 0
        budget = self.p.margin_per_trade if undefined else self.p.risk_per_trade
        eq = self.equity()
        n = int(eq * budget // risk_per_unit)
        if n == 0 and self.p.min_one_max_pct > 0 and risk_per_unit <= eq * self.p.min_one_max_pct:
            n = 1
        return max(0, min(n, int(self.p.max_contracts)))

    def allowed_structure(self, legs: list[tuple[Any, int]]) -> str | None:
        """Why `legs` breaks premium_mode, or None if allowed."""
        mode = self.p.premium_mode
        if mode == "any":
            return None
        if mode == "long_only":
            return None if all(n > 0 for _, n in legs) else "long_only allows bought options only"
        debit = sum(n * C.c_mid(q) for q, n in legs)
        if debit <= 0:
            return "debit_only needs a net debit"
        for call in (True, False):
            shorts = -sum(n for q, n in legs if n < 0 and C.c_is_call(q) == call)
            longs = sum(n for q, n in legs if n > 0 and C.c_is_call(q) == call)
            if shorts > longs:
                return "debit_only does not allow uncovered short options"
        return None

    def naked_risk(self, sym: str | None = None, short_legs: int = 1) -> float:
        return (self.spot(sym) or 0.0) * C.MULTIPLIER * self.p.margin_proxy * short_legs

    def open_position(self, tag: str, legs: list[tuple[Any, int]], units: int, *,
                      hedged: bool = False, max_loss_per_unit: float | None = None,
                      underlying: str | None = None, meta: dict | None = None) -> Position | None:
        """legs: [(quote, signed qty per unit)]. Sends one market order per leg."""
        if units <= 0 or any(q is None for q, _ in legs):
            return None
        why = self.allowed_structure(legs)
        if why:
            self.log(f"{self.today} SKIP {tag}: {why}")
            return None
        hedged = hedged and self.p.allow_hedge
        # cap by the engine's own margin model so orders are not rejected
        per_unit = C.marginal_margin(self, [(C.c_tradable(q), per) for q, per in legs])
        bp = C.buying_power(self)
        if per_unit and per_unit > 0 and bp is not None:
            premium = sum(-per * C.c_mid(q) for q, per in legs) * C.MULTIPLIER
            # hedged books keep half the buying power free for the stock hedge
            usable = max(bp, 0.0) * (0.5 if hedged else 0.95)
            fit = int(usable // max(per_unit - max(premium, 0.0), 1.0))
            if fit < units:
                units = fit
                if units <= 0:
                    return None
        if bp is not None:
            debit = sum(per * (C.c_ask(q) if per > 0 else C.c_bid(q)) for q, per in legs) * C.MULTIPLIER
            if debit > 0:   # cash needed to pay for a debit trade
                units = min(units, int(max(bp, 0.0) * 0.95 // debit))
                if units <= 0:
                    return None
        order_legs = [(C.c_tradable(q), per * units) for q, per in legs]
        ok, fills = self._send(order_legs, tag)
        if not ok:
            self.log(f"{self.today} SKIP {tag}: order not filled (buying power or no quote)")
            return None
        out = []
        for q, per in legs:
            qty = per * units
            px = fills.get(C.c_symbol(q), C.c_mid(q))
            out.append(Leg(C.c_tradable(q), C.c_symbol(q), qty, px, C.c_is_call(q),
                           C.c_strike(q), C.c_expiry(q), mark=C.c_mid(q)))
        pos = Position(tag, underlying or self.underlyings()[0], out, self.today, hedged=hedged,
                       max_loss=(max_loss_per_unit * units if max_loss_per_unit else None),
                       meta=meta or {})
        self.book.append(pos)
        self.log(f"{self.today} OPEN {tag} x{units} premium={pos.premium:,.0f}")
        return pos

    def close_position(self, pos: Position, reason: str) -> None:
        closing = []
        for l in pos.legs:
            qty = -l.qty
            have = C.held(self, l.contract)
            if have is not None:
                # never trade through zero: the engine may already have closed or
                # settled this leg, and other positions may share the contract
                qty = max(qty, -have) if have > 0 else min(qty, -have) if have < 0 else 0
                if (qty > 0) != (-l.qty > 0):
                    qty = 0
            if qty and l.expiry >= self.today:
                closing.append((l.contract, int(qty)))
        if closing:
            ok, _ = self._send(closing, f"{pos.tag}:{reason}")
            if not ok:   # e.g. no quote today: keep it and retry tomorrow
                self.log(f"{self.today} close of {pos.tag} not filled; will retry")
                return
        self.book.remove(pos)
        self.log(f"{self.today} CLOSE {pos.tag} ({reason}) pnl={pos.pnl:,.0f}")

    def positions(self, tag: str | None = None) -> list[Position]:
        return [p for p in self.book if tag is None or p.tag == tag]

    def _send(self, legs: list[tuple[Any, int]], tag: str) -> tuple[bool, dict[str, float]]:
        """Send legs as one atomic combo order when the engine supports it.

        Returns (filled, {contract symbol: fill price}).
        """
        combo = getattr(self, "combo_market_order", None)
        if callable(combo) and C.HAVE_ENGINE:
            from quantdb import Leg as EngineLeg  # type: ignore
            order = combo([EngineLeg(sym, int(q)) for sym, q in legs], 1, tag=tag)
            status = str(getattr(getattr(order, "status", None), "value", getattr(order, "status", "")))
            if status.lower() != "filled":
                return False, {}
            return True, {C.c_symbol(f.symbol): float(f.price) for f in getattr(order, "fills", [])}
        for sym, q in legs:
            if _accepts_tag(self):
                self.market_order(sym, q, tag=tag)
            else:
                self.market_order(sym, q)
        return True, {}

    # --------------------------------------------------------------- internals
    def _can_enter(self) -> bool:
        if len(self.book) >= self.p.max_positions:
            return False
        if self.last_entry is None:
            return True
        return (self.today - self.last_entry).days >= self.p.entry_every_days

    def _mark_book(self, data) -> None:
        for pos in list(self.book):
            chain = C.get_chain(data, pos.underlying)
            S_ = C.chain_underlying(chain, data, pos.underlying) or 0.0
            d = v = 0.0
            missing = False
            for l in pos.legs:
                q = C.find_quote(chain, l.contract) if chain is not None else None
                if q is None:
                    if l.expiry <= self.today:
                        # expired/settled by the engine: mark at intrinsic
                        l.mark = max(0.0, (S_ - l.strike) if l.is_call else (l.strike - S_))
                    else:
                        missing = True
                    continue
                l.mark = C.c_mid(q)
                g = S.contract_greeks(q, S_, self.today) if S_ else {"delta": 0, "vega": 0}
                d += g["delta"] * l.qty * C.MULTIPLIER
                v += g["vega"] * l.qty * C.MULTIPLIER
            pos.delta, pos.vega = d, v
            if all(C.held(self, l.contract) == 0 for l in pos.legs):
                self.book.remove(pos)   # engine closed or settled every leg
                self.log(f"{self.today} GONE {pos.tag} (closed, settled or rejected by the engine) pnl≈{pos.pnl:,.0f}")
                continue
            if all(l.expiry < self.today or (l.expiry == self.today and C.find_quote(chain, l.contract) is None)
                   for l in pos.legs):
                self.book.remove(pos)
                self.log(f"{self.today} EXPIRED {pos.tag} pnl≈{pos.pnl:,.0f}")

    def _manage_exits(self, data) -> None:
        for pos in list(self.book):
            dte = (pos.min_expiry - self.today).days
            basis = abs(pos.premium)
            reason = self.should_exit(pos)
            if reason:
                pass
            elif dte <= self.p.exit_dte:
                reason = "dte"
            elif basis > 0 and pos.pnl >= self.p.profit_take * basis:
                reason = "profit"
            elif basis > 0 and pos.pnl <= -self.p.stop_loss * basis:
                reason = "stop"
            if reason:
                self.close_position(pos, reason)

    def _rehedge(self, data) -> None:
        for sym in self.underlyings():
            hedged = [p for p in self.book if p.hedged and p.underlying == sym] if self.p.allow_hedge else []
            target = -int(round(sum(p.delta for p in hedged)))
            have = C.held(self, sym)
            cur = int(have) if have is not None else self.hedge_shares.get(sym, 0)
            self.hedge_shares[sym] = cur
            diff = target - cur
            gross = sum(abs(l.qty) for p in hedged for l in p.legs) * C.MULTIPLIER * 0.5
            band = max(10.0, self.p.hedge_band * gross)
            if not self.p.allow_hedge:
                continue
            if not hedged and cur != 0:
                diff = -cur
            elif abs(diff) < band:
                continue
            if diff:
                ok, _ = self._send([(sym, int(diff))], f"hedge:{sym}")
                if ok:
                    self.hedge_shares[sym] = cur + diff


def _accepts_tag(algo) -> bool:
    import inspect
    try:
        return "tag" in inspect.signature(algo.market_order).parameters
    except (TypeError, ValueError):
        return False
