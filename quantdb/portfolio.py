"""Cash, positions, P&L attribution and a simple risk-based margin model."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from .greeks import Greeks
from .instruments import OptionContract, Symbol, multiplier_of
from .orders import Fill


@dataclass
class Position:
    symbol: Symbol
    quantity: int = 0
    avg_price: float = 0.0
    group: int = 0  # id of the order that opened it; multi-leg trades share a group
    opened: datetime | None = None

    @property
    def multiplier(self) -> int:
        return multiplier_of(self.symbol)


@dataclass
class Trade:
    """A closed round trip. Multi-leg orders are one trade (all legs share a group)."""
    group: int
    symbols: list[str]
    entry_time: datetime
    exit_time: datetime
    pnl: float  # net of fees
    fees: float
    tag: str = ""

    def to_dict(self) -> dict:
        return {"group": self.group, "symbols": self.symbols, "entry_time": self.entry_time.isoformat(),
                "exit_time": self.exit_time.isoformat(), "pnl": round(self.pnl, 2), "fees": round(self.fees, 2),
                "tag": self.tag}


@dataclass
class _Group:
    entry_time: datetime
    tag: str
    symbols: set = field(default_factory=set)
    pnl: float = 0.0
    fees: float = 0.0


class Portfolio:
    def __init__(self, cash: float = 100_000.0):
        self.cash = cash
        self.positions: dict[Symbol, Position] = {}
        self.marks: dict[Symbol, float] = {}
        self.greeks: dict[OptionContract, Greeks] = {}
        self.total_fees = 0.0
        self.realized_pnl = 0.0
        self.trades: list[Trade] = []
        self._groups: dict[int, _Group] = {}
        # margin: "cash" (no leverage, worst case at expiry) or "portfolio" (risk-based, +/- pm_move)
        self.margin_mode = "cash"
        self.pm_move = 0.15
        self.ivs: dict[OptionContract, float] = {}
        self.rate = 0.04
        self.as_of: datetime | None = None

    # ------------------------------------------------------------------ queries
    def __getitem__(self, symbol: Symbol) -> Position:
        return self.positions.get(symbol) or Position(symbol)

    @property
    def invested(self) -> bool:
        return any(p.quantity for p in self.positions.values())

    def holdings_value(self) -> float:
        return sum(p.quantity * self.marks.get(s, p.avg_price) * p.multiplier for s, p in self.positions.items())

    @property
    def total_value(self) -> float:
        return self.cash + self.holdings_value()

    def option_positions(self) -> list[Position]:
        return [p for p in self.positions.values() if isinstance(p.symbol, OptionContract)]

    def unrealized_pnl(self) -> float:
        return sum(p.quantity * (self.marks.get(s, p.avg_price) - p.avg_price) * p.multiplier
                   for s, p in self.positions.items())

    def portfolio_greeks(self) -> dict[str, float]:
        """Dollar-free position Greeks: delta in shares, gamma in shares per $1, theta/vega in $."""
        out = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
        for s, p in self.positions.items():
            if isinstance(s, OptionContract):
                g = self.greeks.get(s)
                if g:
                    m = p.quantity * s.multiplier
                    out["delta"] += g.delta * m
                    out["gamma"] += g.gamma * m
                    out["theta"] += g.theta * m
                    out["vega"] += g.vega * m
            else:
                out["delta"] += p.quantity
        return out

    # ------------------------------------------------------------------ margin
    def margin_requirement(self, extra: list[tuple[Symbol, int]] | None = None,
                           spot: dict[str, float] | None = None) -> float:
        if self.margin_mode == "portfolio":
            return self._portfolio_margin(extra, spot)
        return self._cash_requirement(extra, spot)

    def _portfolio_margin(self, extra, spot) -> float:
        """Approximate portfolio margin (TIMS-style): the largest loss when each underlying moves
        within +/- ``pm_move`` (default 15%, 11 points), options revalued with Black-Scholes at
        their last implied vol. GUESS: no vol shocks, no per-contract minimums, no
        concentration add-ons, so it is looser than a real broker's PM for small accounts."""
        from .greeks import bs_price

        qty: dict[Symbol, int] = {s: p.quantity for s, p in self.positions.items() if p.quantity}
        for s, q in extra or []:
            qty[s] = qty.get(s, 0) + q
        by_und: dict[str, list[tuple[Symbol, int]]] = {}
        for s, q in qty.items():
            if q:
                by_und.setdefault(s.underlying if isinstance(s, OptionContract) else s, []).append((s, q))
        today = self.as_of.date() if self.as_of else None
        total = 0.0
        for und, legs in by_und.items():
            px = (spot or {}).get(und) or self.marks.get(und)
            if not px:
                continue

            def value(S: float) -> float:
                v = 0.0
                for s, q in legs:
                    if isinstance(s, OptionContract):
                        t = max((s.expiry - today).days, 0) / 365 if today else 0.0
                        v += q * s.multiplier * bs_price(S, s.strike, t, self.rate, self.ivs.get(s, 0.25), s.is_call)
                    else:
                        v += q * S
                return v

            base = value(px)
            worst = max(base - value(px * (1 + self.pm_move * k / 5)) for k in range(-5, 6))
            total += max(worst, 0.0)
        return total

    def _cash_requirement(self, extra: list[tuple[Symbol, int]] | None = None,
                          spot: dict[str, float] | None = None) -> float:
        """Worst-case loss at expiry over an underlying price grid (0% .. 200% of spot).

        GUESS: a stand-in for broker margin (cash account, no leverage). Held stock counts as
        collateral, so covered calls need nothing extra; defined-risk spreads need their max
        loss; a cash-secured put needs strike*100; naked calls and short stock are charged
        their loss at a 2x move.
        """
        qty: dict[Symbol, int] = {s: p.quantity for s, p in self.positions.items() if p.quantity}
        for s, q in extra or []:
            qty[s] = qty.get(s, 0) + q
        by_und: dict[str, list[tuple[Symbol, int]]] = {}
        for s, q in qty.items():
            if q == 0:
                continue
            und = s.underlying if isinstance(s, OptionContract) else s
            by_und.setdefault(und, []).append((s, q))
        total = 0.0
        for und, legs in by_und.items():
            if not any(isinstance(s, OptionContract) for s, _ in legs):
                continue
            px = (spot or {}).get(und) or self.marks.get(und) or max(
                (s.strike for s, _ in legs if isinstance(s, OptionContract)), default=0)
            strikes = [s.strike for s, _ in legs if isinstance(s, OptionContract)]
            grid = {0.0, px * 2, *strikes, *(px * i / 20 for i in range(41))}
            worst = 0.0
            for S in grid:
                v = 0.0
                for s, q in legs:
                    if isinstance(s, OptionContract):
                        v += q * s.multiplier * s.intrinsic(S)
                    else:
                        v += q * S
                worst = min(worst, v)
            total += -worst
        return total

    def buying_power(self) -> float:
        if self.margin_mode == "portfolio":
            return self.total_value - self.margin_requirement()
        return self.cash - self.margin_requirement()

    # ------------------------------------------------------------------ updates
    def apply_fill(self, fill: Fill, group: int | None = None, tag: str = "") -> None:
        s, q, mult = fill.symbol, fill.quantity, multiplier_of(fill.symbol)
        self.cash -= q * fill.price * mult + fill.fee
        self.total_fees += fill.fee
        pos = self.positions.get(s)
        if pos is None or pos.quantity == 0:
            gid = group if group is not None else fill.order_id
            pos = Position(s, 0, 0.0, gid, fill.time)
            self.positions[s] = pos
        g = self._groups.get(pos.group)
        if g is None:
            g = self._groups[pos.group] = _Group(fill.time, tag or fill.tag)
        g.symbols.add(str(s))
        g.fees += fill.fee
        g.pnl -= fill.fee

        if pos.quantity == 0 or (pos.quantity > 0) == (q > 0):
            new_qty = pos.quantity + q
            pos.avg_price = (pos.avg_price * pos.quantity + fill.price * q) / new_qty
            pos.quantity = new_qty
        else:
            closing = min(abs(q), abs(pos.quantity)) * (1 if q > 0 else -1)
            pnl = -closing * (fill.price - pos.avg_price) * mult
            self.realized_pnl += pnl
            g.pnl += pnl
            pos.quantity += closing
            rest = q - closing
            if rest:
                # flipped through zero: the remainder opens a fresh position in the same group
                pos.quantity, pos.avg_price, pos.opened = rest, fill.price, fill.time
        if pos.quantity == 0:
            del self.positions[s]
            self._maybe_close_group(pos.group, fill.time)

    def _maybe_close_group(self, gid: int, when: datetime) -> None:
        if any(p.group == gid for p in self.positions.values()):
            return
        g = self._groups.pop(gid, None)
        if g:
            self.trades.append(Trade(gid, sorted(g.symbols), g.entry_time, when, g.pnl, g.fees, g.tag))
