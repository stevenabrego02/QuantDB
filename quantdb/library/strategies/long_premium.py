"""Long-premium strategies: buy options, sell to close, risk limited to the debit.

Built for small accounts that buy to open and never sell naked or exercise.
Defaults are sized for about $5K: up to ~10% of equity per trade, and one
contract allowed up to 35% of equity when nothing smaller fits.

Public basis: long vol pays when implied is cheap relative to what realizes
(the flip side of the variance risk premium, rarer and lumpier); IV tends to
rise into scheduled earnings and fall after (Patell & Wolfson 1979; Dubinsky,
Johannes et al. 2019), so buying a few days before and selling before the
announcement trades the run-up without holding the event.
"""
from __future__ import annotations

import datetime as dt

from .. import compat as C
from .. import signals as S
from ..base import LibraryStrategy, Position
from ..params import Param
from .cross_asset import parse_event_dates
from .vol_premium import VOL_PARAMS, VolSignalMixin

SMALL_ACCOUNT = {
    "premium_mode": Param("long_only", kind="choice", choices=["any", "debit_only", "long_only"], tunable=False,
                          description="Guard rail: only bought options"),
    "risk_per_trade": Param(0.10, 0.02, 0.40, log_scale=True, description="Fraction of equity paid as debit per trade"),
    "min_one_max_pct": Param(0.35, 0.0, 0.6, tunable=False,
                             description="Take 1 contract if its debit is at most this fraction of equity"),
    "max_positions": Param(2, 1, 5, kind="int", step=1, description="Concurrent open positions"),
    "stop_loss": Param(0.5, 0.2, 1.0, description="Sell when the position has lost this fraction of the debit"),
    "profit_take": Param(0.5, 0.1, 3.0, description="Sell when profit reaches this fraction of the debit"),
}


class LongStraddle(VolSignalMixin, LibraryStrategy):
    NAME = "long_straddle"
    STYLE = "long vol"
    PREMIUM = "long"
    DESCRIPTION = ("Buy an ATM straddle (or a cheaper strangle) when implied vol is cheap versus a "
                   "realized-vol forecast and low in its 1-year range; sell on profit, stop or time.")
    FEASIBILITY = ("Feasible on EOD data. Without delta hedging the P&L is a bet on a large move; "
                   "the edge comes only from buying when vol is cheap, which is uncommon on indexes.")
    PARAMS = {
        **VOL_PARAMS, **SMALL_ACCOUNT,
        "structure": Param("straddle", kind="choice", choices=["straddle", "strangle"],
                           description="ATM straddle, or a strangle at +/- leg_delta (cheaper)"),
        "leg_delta": Param(0.30, 0.10, 0.45, description="Strangle leg delta"),
        "max_vrp": Param(0.0, -0.10, 0.05, description="Buy only if IV30 minus forecast RV is at most this"),
        "max_iv_rank": Param(0.35, 0.05, 1.0, description="Buy only if IV rank (252d) is at most this"),
        "target_dte": Param(45, 14, 120, kind="int", step=1, description="Target days to expiry"),
        "exit_dte": Param(14, 3, 45, kind="int", step=1, description="Sell when this close to expiry (avoid theta cliff)"),
        "delta_hedge": Param(False, kind="bool", description="Delta-hedge with shares (needs capital)"),
        "min_vrp": Param(-1.0, -1.0, 0.1, tunable=False, description="Unused here"),
    }

    def maybe_enter(self, data) -> bool:
        vrp, rank = self.sig.get("vrp"), self.sig.get("iv_rank")
        if vrp is None or vrp > self.p.max_vrp or rank is None or rank > self.p.max_iv_rank:
            return False
        ch = self.chain()
        exp = self.pick_expiry(ch, self.p.target_dte, lo=self.p.exit_dte + 7)
        if exp is None:
            return False
        if self.p.structure == "straddle":
            c, p = self.atm(ch, exp, True), self.atm(ch, exp, False)
        else:
            c, p = self.by_delta(ch, exp, self.p.leg_delta), self.by_delta(ch, exp, -self.p.leg_delta)
        if c is None or p is None:
            return False
        debit = (C.c_ask(c) + C.c_ask(p)) * C.MULTIPLIER
        return self.open_position(self.NAME, [(c, 1), (p, 1)], self.contracts_for(debit),
                                  hedged=self.p.delta_hedge, max_loss_per_unit=debit,
                                  meta={"vrp": vrp, "iv_rank": rank}) is not None


class DebitSpread(VolSignalMixin, LibraryStrategy):
    NAME = "debit_spread"
    STYLE = "directional, defined risk"
    PREMIUM = "long"
    DESCRIPTION = ("Bull call or bear put vertical in the direction of a moving-average trend "
                   "(or breakout), preferring entries when IV is not expensive. Risk is the debit.")
    FEASIBILITY = ("Fully feasible on EOD data. The edge is the directional signal; the trend rule "
                   "here is a simple, public one to be tuned, not a proven alpha.")
    PARAMS = {
        **VOL_PARAMS, **SMALL_ACCOUNT,
        "premium_mode": Param("debit_only", kind="choice", choices=["any", "debit_only", "long_only"], tunable=False,
                              description="Guard rail: net-debit, covered structures only"),
        "signal": Param("trend", kind="choice", choices=["trend", "breakout"],
                        description="trend: fast MA vs slow MA. breakout: close beyond the N-day high/low"),
        "fast": Param(20, 5, 60, kind="int", step=1, description="Fast moving average / breakout lookback (days)"),
        "slow": Param(100, 30, 250, kind="int", step=5, description="Slow moving average (days)"),
        "direction": Param("both", kind="choice", choices=["both", "long", "short"],
                           description="Trade bullish, bearish or both signals"),
        "long_delta": Param(0.55, 0.30, 0.80, description="Absolute delta of the bought leg"),
        "width_pct": Param(0.03, 0.005, 0.10, description="Spread width as a fraction of spot"),
        "max_iv_rank": Param(0.7, 0.1, 1.0, description="Skip entries when IV rank is above this"),
        "target_dte": Param(45, 14, 120, kind="int", step=1, description="Target days to expiry"),
        "exit_dte": Param(10, 0, 30, kind="int", step=1, description="Sell when this close to expiry"),
        "profit_take": Param(0.8, 0.2, 3.0, description="Sell when profit reaches this fraction of the debit"),
        "min_vrp": Param(-1.0, -1.0, 0.1, tunable=False, description="Unused here"),
    }

    def _direction(self) -> int:
        h = self.hist[self.underlyings()[0]]
        c = list(h.c)
        if self.p.signal == "trend":
            if len(c) < self.p.slow:
                return 0
            fast = sum(c[-self.p.fast:]) / self.p.fast
            slow = sum(c[-self.p.slow:]) / self.p.slow
            return 1 if fast > slow else -1
        n = int(self.p.fast)
        if len(c) < n + 1:
            return 0
        window = c[-n - 1:-1]
        return 1 if c[-1] > max(window) else -1 if c[-1] < min(window) else 0

    def maybe_enter(self, data) -> bool:
        d = self._direction()
        if d == 0 or (self.p.direction == "long" and d < 0) or (self.p.direction == "short" and d > 0):
            return False
        if self.sig.get("iv_rank") is not None and self.sig["iv_rank"] > self.p.max_iv_rank:
            return False
        if any(p.meta.get("dir") == d for p in self.book):
            return False   # one spread per direction at a time
        ch, spot = self.chain(), self.spot()
        exp = self.pick_expiry(ch, self.p.target_dte, lo=self.p.exit_dte + 7)
        if exp is None:
            return False
        call = d > 0
        buy = self.by_delta(ch, exp, self.p.long_delta if call else -self.p.long_delta)
        if buy is None:
            return False
        k = C.c_strike(buy) + (spot * self.p.width_pct if call else -spot * self.p.width_pct)
        sell = self.by_strike(ch, exp, k, call)
        if sell is None or C.c_strike(sell) == C.c_strike(buy):
            return False
        debit = (C.c_ask(buy) - C.c_bid(sell)) * C.MULTIPLIER
        if debit <= 0:
            return False
        return self.open_position(self.NAME, [(buy, 1), (sell, -1)], self.contracts_for(debit),
                                  max_loss_per_unit=debit, meta={"dir": d}) is not None

    def should_exit(self, pos: Position) -> str | None:
        return "signal_flip" if self._direction() == -pos.meta.get("dir", 0) else None


class PreEarningsRunup(LibraryStrategy):
    NAME = "pre_earnings_runup"
    STYLE = "event vol, long"
    IN_SCOPE = False   # needs single stocks; the project universe is SPY and QQQ for now
    PREMIUM = "long"
    DESCRIPTION = ("Buy a straddle some days before earnings, while implied vol is still rising "
                   "into the event, and sell it before the announcement so the IV crush is never held.")
    FEASIBILITY = ("Feasible on EOD data; it only needs the earnings dates (pass them, or a CSV). "
                   "Entry and exit at closes; theta drag versus the IV run-up decides the result. "
                   "The run-up size is an empirical question to test per name (GUESS that it is "
                   "large enough after spreads).")
    PARAMS = {
        **SMALL_ACCOUNT,
        "symbol": Param("AAPL", kind="str", tunable=False, description="Tickers (comma separated)"),
        "event_dates": Param("", kind="str", tunable=False,
                             description="'SYM:YYYY-MM-DD,...;SYM2:...' or a CSV path (symbol,date)"),
        "timing": Param("amc", kind="choice", choices=["amc", "bmo"], tunable=False,
                        description="After close (exit at the event-day close at the latest) or before open (exit the day before)"),
        "entry_days_before": Param(10, 3, 30, kind="int", step=1, description="Calendar days before the event to buy"),
        "exit_days_before": Param(1, 0, 5, kind="int", step=1, description="Calendar days before the event to sell (0 = event-day close for AMC)"),
        "min_dte_after_event": Param(5, 1, 30, kind="int", step=1, description="Pick an expiry at least this many days after the event"),
        "max_entry_iv_premium": Param(0.25, 0.0, 1.0,
                                      description="Skip if the event expiry's IV already exceeds the next expiry's by this fraction (run-up already priced)"),
        "profit_take": Param(0.3, 0.05, 2.0, description="Sell early at this fraction of the debit"),
        "stop_loss": Param(0.35, 0.1, 1.0, description="Sell when this fraction of the debit is lost"),
        "exit_dte": Param(0, 0, 0, kind="int", tunable=False, description="Event-driven exit"),
        "entry_every_days": Param(0, 0, 5, kind="int", tunable=False, description="Allow back-to-back entries"),
    }

    def option_window(self):
        return (0, 120)

    def setup(self) -> None:
        self.events = parse_event_dates(self.p.event_dates)

    def _exit_day(self, ev: dt.date) -> dt.date:
        back = self.p.exit_days_before + (1 if self.p.timing == "bmo" and self.p.exit_days_before == 0 else 0)
        return ev - dt.timedelta(days=back)

    def maybe_enter(self, data) -> bool:
        opened = False
        for sym in self.underlyings():
            if any(p.underlying == sym for p in self.book) or len(self.book) >= self.p.max_positions:
                continue
            ev = next((d for d in self.events.get(sym, [])
                       if 0 < (d - self.today).days <= self.p.entry_days_before
                       and self._exit_day(d) > self.today), None)
            if ev is None:
                continue
            chain = C.get_chain(data, sym)
            spot = C.chain_underlying(chain, data, sym) if chain is not None else None
            if not spot:
                continue
            exps = [e for e in C.chain_expiries(chain) if (e - ev).days >= self.p.min_dte_after_event]
            if not exps:
                continue
            exp = exps[0]
            c, p = self.by_strike(chain, exp, spot, True), self.by_strike(chain, exp, spot, False)
            if c is None or p is None:
                continue
            later = [e for e in C.chain_expiries(chain) if (e - exp).days >= 20]
            if later:
                iv_e = S.atm_iv(self.quotes(chain, exp), spot, self.today)
                iv_l = S.atm_iv(self.quotes(chain, later[0]), spot, self.today)
                if iv_e and iv_l and iv_e > iv_l * (1 + self.p.max_entry_iv_premium):
                    continue
            debit = (C.c_ask(c) + C.c_ask(p)) * C.MULTIPLIER
            pos = self.open_position(self.NAME, [(c, 1), (p, 1)], self.contracts_for(debit),
                                     underlying=sym, max_loss_per_unit=debit, meta={"event": ev})
            opened = opened or pos is not None
        return opened

    def should_exit(self, pos: Position) -> str | None:
        ev = pos.meta.get("event")
        if ev is not None and self.today >= self._exit_day(ev):
            return "before_event"
        return None
