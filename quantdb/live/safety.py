"""Pre-trade risk checks, an order-rate limiter and a file-based kill switch.

Rules:
* The kill switch blocks every new order except the closing orders sent by ``LiveTrader.flatten``.
  It's a file (default ~/.quantdb/KILL) so you can engage it from anywhere: `python -m quantdb live
  kill`, or just create the file. Remove it with `python -m quantdb live unkill`.
* The daily loss limit blocks opening orders; closing orders are always allowed.
* Closing orders may never exceed the position they close (no accidental flips).
"""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .config import RiskLimits
from .orders import LiveOrder, PositionEffect


class RiskViolation(Exception):
    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


@dataclass
class KillSwitch:
    path: Path

    @property
    def engaged(self) -> bool:
        return Path(self.path).exists()

    def engage(self, reason: str = "manual") -> None:
        p = Path(self.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"at": datetime.now().isoformat(timespec="seconds"), "reason": reason}))

    def release(self) -> None:
        Path(self.path).unlink(missing_ok=True)

    def reason(self) -> str | None:
        try:
            return json.loads(Path(self.path).read_text()).get("reason")
        except (OSError, ValueError):
            return "engaged" if self.engaged else None


@dataclass
class RiskContext:
    """What the risk manager needs to know about the account right now."""
    positions: dict = field(default_factory=dict)       # OptionContract -> signed contracts
    quotes: dict = field(default_factory=dict)          # OptionContract -> (bid, ask)
    daily_pnl: float = 0.0
    premium_at_risk: float = 0.0                        # $ paid for open long options
    est_fees: float = 0.0


class RiskManager:
    def __init__(self, limits: RiskLimits, kill_switch: KillSwitch, clock=time.time):
        self.limits, self.kill_switch, self.clock = limits, kill_switch, clock
        self._sent: deque[float] = deque()

    def check(self, order: LiveOrder, ctx: RiskContext, flatten: bool = False) -> list[str]:
        """Returns the list of reasons the order is refused (empty = OK)."""
        L, why = self.limits, []
        if self.kill_switch.engaged and not flatten:
            why.append(f"kill switch is engaged ({self.kill_switch.reason()})")
        if order.is_market and not L.allow_market_orders:
            why.append("market orders are disabled (allow_market_orders=false); give a limit price")
        if self._rate() >= L.max_orders_per_minute:
            why.append(f"order rate limit: {L.max_orders_per_minute}/minute")

        opening = [lg for lg in order.legs if lg.effect == PositionEffect.OPEN]
        closing = [lg for lg in order.legs if lg.effect == PositionEffect.CLOSE]
        for leg in closing:
            held = ctx.positions.get(leg.contract, 0)
            qty = leg.quantity * order.quantity
            if held == 0 or (held > 0) == (qty > 0) or abs(qty) > abs(held):
                why.append(f"closing {qty:+d} {leg.contract} doesn't match the position ({held:+d})")

        if opening:
            if ctx.daily_pnl <= -L.daily_loss_limit:
                why.append(f"daily loss limit hit (P&L {ctx.daily_pnl:,.2f} <= -{L.daily_loss_limit:,.2f})")
            n = order.total_contracts()
            if n > L.max_contracts_per_order:
                why.append(f"{n} contracts > max_contracts_per_order {L.max_contracts_per_order}")
            for und in order.underlyings():
                held = sum(abs(q) for c, q in ctx.positions.items() if c.underlying == und)
                new = sum(abs(lg.quantity) * order.quantity for lg in opening if lg.contract.underlying == und)
                if held + new > L.max_contracts_per_underlying:
                    why.append(f"{und}: {held}+{new} contracts > max_contracts_per_underlying {L.max_contracts_per_underlying}")
            new_symbols = {lg.contract for lg in opening} - set(ctx.positions)
            if len(ctx.positions) + len(new_symbols) > L.max_open_positions:
                why.append(f"would hold {len(ctx.positions) + len(new_symbols)} positions > max_open_positions {L.max_open_positions}")
            if not L.allow_naked_short:
                why += self._naked(order, ctx)
            if order.limit_price is not None and order.limit_price > 0:
                cost = order.limit_price * 100 * order.quantity + ctx.est_fees
                if cost > L.max_order_cost:
                    why.append(f"order cost ${cost:,.2f} > max_order_cost ${L.max_order_cost:,.2f}")
                if ctx.premium_at_risk + cost > L.max_total_premium_at_risk:
                    why.append(f"premium at risk ${ctx.premium_at_risk + cost:,.2f} > max_total_premium_at_risk "
                               f"${L.max_total_premium_at_risk:,.2f}")
            for lg in opening:
                q = ctx.quotes.get(lg.contract)
                if q and q[0] and q[1] and q[1] > q[0]:
                    mid = (q[0] + q[1]) / 2
                    if (q[1] - q[0]) / mid > L.max_spread_pct:
                        why.append(f"{lg.contract} bid/ask {q[0]:.2f}/{q[1]:.2f} wider than {L.max_spread_pct:.0%} of mid")
        return why

    def _naked(self, order: LiveOrder, ctx: RiskContext) -> list[str]:
        """Short legs must be covered by long options of the same underlying and right (in this order
        or already held). GUESS: coverage by strike/expiry isn't checked; the broker's own approval
        level is the backstop."""
        why = []
        for leg in order.legs:
            if leg.effect != PositionEffect.OPEN or leg.quantity > 0:
                continue
            key = (leg.contract.underlying, leg.contract.right)
            longs = sum(lg.quantity for lg in order.legs if lg.quantity > 0 and (lg.contract.underlying, lg.contract.right) == key)
            longs = longs * order.quantity + sum(q for c, q in ctx.positions.items() if q > 0 and (c.underlying, c.right) == key)
            shorts = -sum(lg.quantity for lg in order.legs if lg.quantity < 0 and lg.effect == PositionEffect.OPEN
                          and (lg.contract.underlying, lg.contract.right) == key) * order.quantity
            if shorts > longs:
                why.append(f"selling to open {leg.contract} would be uncovered (allow_naked_short=false)")
        return sorted(set(why))

    def record_sent(self) -> None:
        self._sent.append(self.clock())

    def _rate(self) -> int:
        now = self.clock()
        while self._sent and now - self._sent[0] > 60:
            self._sent.popleft()
        return len(self._sent)
